//! Head pose and per-frame gaze features (milestone M2).
//!
//! Head pose: a similarity fit (Umeyama) of rigid face landmarks to MediaPipe's canonical face
//! model (centimetres). The landmark model's own depth estimate makes this a 3D–3D fit, so no
//! camera intrinsics are needed; it is a weak-perspective pose, accurate enough to normalize head
//! motion out of the eye features and to feed the calibration regression as inputs.
//!
//! Eye features are measured in the head's frame: iris centre relative to the midpoint of the eye
//! corners, in units of eye width. Turning the head then moves the corners and the iris together
//! and cancels out; only eye-in-head rotation remains.

use nalgebra::{Matrix3, Rotation3, Vector3};

use crate::face::{Face, LEFT_EYE_CORNERS, LEFT_IRIS, RIGHT_EYE_CORNERS, RIGHT_IRIS};

const CANONICAL_OBJ: &str = include_str!("../models/canonical_face_model.obj");

/// Landmarks that move little with expression: forehead, nose, cheekbones, temples. Eyebrows,
/// eyelids, mouth and jaw are left out on purpose.
const RIGID: &[usize] = &[
    10, 151, 9, 109, 338, 67, 297, 103, 332, 54, 284, 21, 251, // forehead
    168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 48, 278, // nose
    234, 454, 127, 356, 93, 323, 116, 345, 111, 340, 117, 346, 118, 347, 119, 348, 100, 329, 47,
    277, 143, 372, 162, 389, // cheeks and temples
];

/// Upper and lower eyelid midpoints.
const RIGHT_LIDS: (usize, usize) = (159, 145);
const LEFT_LIDS: (usize, usize) = (386, 374);
/// Three points along the middle of each lid, averaged for the lid height feature.
const RIGHT_LID_POINTS: ([usize; 3], [usize; 3]) = ([158, 159, 160], [144, 145, 153]);
const LEFT_LID_POINTS: ([usize; 3], [usize; 3]) = ([385, 386, 387], [373, 374, 380]);

/// A blink is an openness below this fraction of the running "eye open" level.
const BLINK_RATIO: f32 = 0.55;
/// Frames still flagged after the lids reopen (the iris estimate lags the lids).
const BLINK_HOLD: u32 = 3;

#[derive(Clone, Copy, Debug, Default)]
pub struct HeadPose {
    /// Rotation from head (canonical, camera axes: x right, y down, z away) to camera.
    pub rotation: Rotation3<f32>,
    /// Pixels per centimetre: shrinks as the head moves away.
    pub scale: f32,
    /// Where the canonical origin lands in the image (pixels; z in landmark depth units).
    pub translation: Vector3<f32>,
    /// Degrees, as R = Ry(-yaw) · Rx(-pitch) · Rz(roll). Yaw > 0: face turned towards image
    /// right. Pitch > 0: face tilted up. Roll > 0: clockwise in the image.
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    /// RMS residual of the fit in centimetres: large values mean a bad track.
    pub fit_error: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EyeFeatures {
    /// Iris centre relative to the corners' midpoint, in eye widths, head frame.
    /// x > 0: towards image right. y > 0: down.
    pub iris: [f32; 2],
    /// Lid gap divided by eye width.
    pub openness: f32,
    /// Upper and lower eyelid heights relative to the corners' midpoint, in eye widths, head
    /// frame (y down). The upper lid follows vertical gaze closely, where the iris offset alone
    /// is weak.
    pub lids: [f32; 2],
}

/// Everything the calibration regression will consume, for one frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Features {
    pub pose: HeadPose,
    /// Subject's right eye (image left), then left eye.
    pub eyes: [EyeFeatures; 2],
    pub blink: bool,
}

impl Features {
    /// Average of both eyes' iris offsets: the main gaze signal.
    pub fn iris_mean(&self) -> [f32; 2] {
        let [r, l] = self.eyes;
        [(r.iris[0] + l.iris[0]) / 2.0, (r.iris[1] + l.iris[1]) / 2.0]
    }
}

pub struct FeatureExtractor {
    /// Canonical model in camera axes (x right, y down, z away), centimetres.
    canonical: Vec<Vector3<f32>>,
    canonical_rigid_centroid: Vector3<f32>,
    canonical_rigid_var: f32,
    open_level: Option<f32>,
    blink_hold: u32,
}

fn parse_canonical() -> Vec<Vector3<f32>> {
    CANONICAL_OBJ
        .lines()
        .filter_map(|l| l.strip_prefix("v "))
        .map(|l| {
            let v: Vec<f32> = l.split_whitespace().map(|t| t.parse().unwrap()).collect();
            // OBJ axes are x right, y up, z towards the viewer.
            Vector3::new(v[0], -v[1], -v[2])
        })
        .take(468)
        .collect()
}

impl Default for FeatureExtractor {
    fn default() -> Self {
        let canonical = parse_canonical();
        assert_eq!(
            canonical.len(),
            468,
            "canonical face model must have 468 vertices"
        );
        let centroid =
            RIGID.iter().map(|&i| canonical[i]).sum::<Vector3<f32>>() / RIGID.len() as f32;
        let var = RIGID
            .iter()
            .map(|&i| (canonical[i] - centroid).norm_squared())
            .sum::<f32>()
            / RIGID.len() as f32;
        FeatureExtractor {
            canonical,
            canonical_rigid_centroid: centroid,
            canonical_rigid_var: var,
            open_level: None,
            blink_hold: 0,
        }
    }
}

fn point(face: &Face, i: usize) -> Vector3<f32> {
    let p = face.points[i];
    Vector3::new(p[0], p[1], p[2])
}

impl FeatureExtractor {
    /// Umeyama similarity fit: image ≈ scale · R · canonical + t, over the rigid landmarks.
    fn head_pose(&self, face: &Face) -> HeadPose {
        let n = RIGID.len() as f32;
        let mu_q = RIGID.iter().map(|&i| point(face, i)).sum::<Vector3<f32>>() / n;
        let mu_p = self.canonical_rigid_centroid;
        let mut cov = Matrix3::zeros();
        for &i in RIGID {
            cov += (point(face, i) - mu_q) * (self.canonical[i] - mu_p).transpose();
        }
        cov /= n;
        let svd = cov.svd(true, true);
        let (u, v_t) = (svd.u.unwrap(), svd.v_t.unwrap());
        let mut s = Matrix3::identity();
        if (u * v_t).determinant() < 0.0 {
            s[(2, 2)] = -1.0;
        }
        let r = u * s * v_t;
        let scale =
            (svd.singular_values.component_mul(&s.diagonal())).sum() / self.canonical_rigid_var;
        let t = mu_q - scale * r * mu_p;
        let rotation = Rotation3::from_matrix_unchecked(r);

        let fit_error = (RIGID
            .iter()
            .map(|&i| ((point(face, i) - t) / scale - r * self.canonical[i]).norm_squared())
            .sum::<f32>()
            / n)
            .sqrt();

        // Euler angles for R = Ry(-yaw) · Rx(-pitch) · Rz(roll). The face looks along -z in its
        // own frame (towards the camera), so yaw and pitch come from the forward vector alone.
        let fwd = r * Vector3::new(0.0, 0.0, -1.0);
        HeadPose {
            rotation,
            scale,
            translation: t,
            yaw: fwd.x.atan2(-fwd.z).to_degrees(),
            pitch: (-fwd.y)
                .atan2((fwd.x * fwd.x + fwd.z * fwd.z).sqrt())
                .to_degrees(),
            roll: r[(1, 0)].atan2(r[(1, 1)]).to_degrees(),
            fit_error,
        }
    }

    /// Landmark i in the head's frame (centimetres, canonical axes).
    fn in_head(face: &Face, pose: &HeadPose, i: usize) -> Vector3<f32> {
        pose.rotation.inverse() * ((point(face, i) - pose.translation) / pose.scale)
    }

    fn eye(
        face: &Face,
        pose: &HeadPose,
        corners: (usize, usize),
        lids: (usize, usize),
        lid_points: ([usize; 3], [usize; 3]),
        iris: usize,
    ) -> EyeFeatures {
        let a = Self::in_head(face, pose, corners.0);
        let b = Self::in_head(face, pose, corners.1);
        let width = (b - a).xy().norm();
        let mid = (a + b) / 2.0;
        let c = Self::in_head(face, pose, iris);
        let up = Self::in_head(face, pose, lids.0);
        let down = Self::in_head(face, pose, lids.1);
        EyeFeatures {
            iris: [(c.x - mid.x) / width, (c.y - mid.y) / width],
            openness: (down - up).xy().norm() / width,
            lids: [lid_points.0, lid_points.1]
                .map(|pts| {
                    pts.iter()
                        .map(|&i| Self::in_head(face, pose, i).y)
                        .sum::<f32>()
                        / 3.0
                        - mid.y
                })
                .map(|y| y / width),
        }
    }

    pub fn extract(&mut self, face: &Face) -> Features {
        let pose = self.head_pose(face);
        let eyes = [
            Self::eye(
                face,
                &pose,
                RIGHT_EYE_CORNERS,
                RIGHT_LIDS,
                RIGHT_LID_POINTS,
                RIGHT_IRIS[0],
            ),
            Self::eye(
                face,
                &pose,
                LEFT_EYE_CORNERS,
                LEFT_LIDS,
                LEFT_LID_POINTS,
                LEFT_IRIS[0],
            ),
        ];

        // Blink: openness well below the running open-eye level. The level follows only frames
        // that look open, slowly, so a blink does not drag it down.
        let open = (eyes[0].openness + eyes[1].openness) / 2.0;
        let level = *self.open_level.get_or_insert(open);
        let closed = open < level * BLINK_RATIO;
        if !closed {
            self.open_level = Some(level + (open - level) * 0.02);
        }
        if closed {
            self.blink_hold = BLINK_HOLD;
        } else {
            self.blink_hold = self.blink_hold.saturating_sub(1);
        }
        let blink = closed || self.blink_hold > 0;

        Features { pose, eyes, blink }
    }

    /// Project a point given in head coordinates (cm) into the image, for drawing.
    pub fn project(pose: &HeadPose, p: Vector3<f32>) -> (f32, f32) {
        let q = pose.scale * (pose.rotation * p) + pose.translation;
        (q.x, q.y)
    }

    /// Canonical landmark `i` in head coordinates (cm).
    pub fn canonical_point(&self, i: usize) -> Vector3<f32> {
        self.canonical[i]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imgops::Roi;

    /// Build a face by transforming the canonical model with a known pose.
    fn synthetic_face(ex: &FeatureExtractor, yaw: f32, pitch: f32, roll: f32, scale: f32) -> Face {
        // HeadPose's convention: R = Ry(-yaw) · Rx(-pitch) · Rz(roll).
        let r = Rotation3::from_axis_angle(&Vector3::y_axis(), -yaw.to_radians())
            * Rotation3::from_axis_angle(&Vector3::x_axis(), -pitch.to_radians())
            * Rotation3::from_axis_angle(&Vector3::z_axis(), roll.to_radians());
        let t = Vector3::new(960.0, 540.0, 0.0);
        let mut points: Vec<[f32; 3]> = ex
            .canonical
            .iter()
            .map(|p| {
                let q = scale * (r * p) + t;
                [q.x, q.y, q.z]
            })
            .collect();
        // Irises at the eye centres.
        for (corners, iris) in [
            (RIGHT_EYE_CORNERS, RIGHT_IRIS[0]),
            (LEFT_EYE_CORNERS, LEFT_IRIS[0]),
        ] {
            let a = points[corners.0];
            let b = points[corners.1];
            points.resize(points.len().max(478), [0.0; 3]);
            points[iris] = [
                (a[0] + b[0]) / 2.0,
                (a[1] + b[1]) / 2.0,
                (a[2] + b[2]) / 2.0,
            ];
        }
        Face {
            points,
            roi: Roi {
                cx: 0.0,
                cy: 0.0,
                w: 1.0,
                h: 1.0,
                angle: 0.0,
            },
            detected: false,
        }
    }

    #[test]
    fn recovers_known_pose() {
        let mut ex = FeatureExtractor::default();
        for (yaw, pitch, roll) in [
            (0.0, 0.0, 0.0),
            (20.0, 0.0, 0.0),
            (0.0, 15.0, 0.0),
            (0.0, 0.0, 10.0),
            (-25.0, -10.0, 5.0),
        ] {
            let f = ex.extract(&synthetic_face(&ex, yaw, pitch, roll, 12.0));
            let p = f.pose;
            assert!((p.scale - 12.0).abs() < 1e-2, "scale {}", p.scale);
            assert!(p.fit_error < 1e-3, "fit error {}", p.fit_error);
            assert!((p.yaw - yaw).abs() < 0.5, "yaw {} vs {yaw}", p.yaw);
            assert!(
                (p.pitch - pitch).abs() < 0.5,
                "pitch {} vs {pitch}",
                p.pitch
            );
            assert!((p.roll - roll).abs() < 0.5, "roll {} vs {roll}", p.roll);
            // Irises at the corner midpoints: zero offset whatever the head pose.
            for e in f.eyes {
                assert!(
                    e.iris[0].abs() < 1e-3 && e.iris[1].abs() < 1e-3,
                    "iris {:?}",
                    e.iris
                );
            }
        }
    }
}
