//! Appearance-based gaze estimation with UniGaze-B (milestone M5).
//!
//! UniGaze (Qin, Zhang, Sugano, WACV 2026) is a ViT-B/16 pre-trained as a masked autoencoder on
//! large face datasets, then trained for gaze on several gaze datasets. It sees a *normalized*
//! face image (Zhang et al., ETRA 2018): a virtual camera at 600 mm, focal length 960 px, aimed
//! at the face centre and rolled with the head, 224×224. That removes most of the head pose and
//! distance variation before the network sees the face, which is what makes it robust to head
//! movement, unlike the iris-landmark features.
//!
//! Output: gaze pitch/yaw in the normalized camera. We turn it back into a ray in the real
//! camera: origin = face centre (mm), direction towards what is being looked at.
//!
//! Licence of the weights: ModelGo Attribution-NonCommercial-ResponsibleAI 2.0.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use nalgebra::{Matrix3, Vector3};
use objc2::AllocAnyThread;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};

use crate::face::Face;
use crate::features::HeadPose;
use crate::imgops::Bgra;

/// Compiled CoreML model made by scripts/export-unigaze.sh (float16 ML program).
pub const MODEL_DIR: &str = "unigaze_b16.mlmodelc";

const SIZE: usize = 224;
const FOCAL_NORM: f64 = 960.0;
const DISTANCE_NORM: f64 = 600.0;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The face centre used for normalization: both eyes' corners and both nose wings
/// (the same six points as ETH-XGaze's normalization).
const CENTRE_POINTS: [usize; 6] = [33, 133, 362, 263, 98, 327];

/// Pinhole camera model of the webcam, from its diagonal field of view.
#[derive(Clone, Copy, Debug)]
pub struct Intrinsics {
    pub f: f64,
    pub cx: f64,
    pub cy: f64,
}

impl Intrinsics {
    pub fn from_fov(width: usize, height: usize, fov_diag_deg: f64) -> Intrinsics {
        let (w, h) = (width as f64, height as f64);
        Intrinsics {
            f: w.hypot(h) / 2.0 / (fov_diag_deg.to_radians() / 2.0).tan(),
            cx: w / 2.0,
            cy: h / 2.0,
        }
    }
    fn matrix(&self) -> Matrix3<f64> {
        Matrix3::new(self.f, 0.0, self.cx, 0.0, self.f, self.cy, 0.0, 0.0, 1.0)
    }
}

/// One gaze estimate.
#[derive(Clone, Copy, Debug)]
pub struct Gaze {
    /// Network output in the normalized camera: pitch, yaw (radians).
    pub pitchyaw: [f64; 2],
    /// Face centre in camera coordinates (mm; x right, y down, z away from the camera).
    pub origin: Vector3<f64>,
    /// Rotation from camera to normalized camera.
    pub norm_rotation: Matrix3<f64>,
}

/// Unit vector from pitch/yaw, ETH-XGaze convention (points away from the gaze target).
pub fn pitchyaw_to_vector(p: [f64; 2]) -> Vector3<f64> {
    Vector3::new(p[0].cos() * p[1].sin(), p[0].sin(), p[0].cos() * p[1].cos())
}

pub fn vector_to_pitchyaw(v: Vector3<f64>) -> [f64; 2] {
    let v = v.normalize();
    [v.y.asin(), v.x.atan2(v.z)]
}

impl Gaze {
    /// Direction of gaze (towards the target) in camera coordinates for given normalized angles.
    pub fn direction(&self, pitchyaw: [f64; 2]) -> Vector3<f64> {
        -(self.norm_rotation.transpose() * pitchyaw_to_vector(pitchyaw))
    }

    /// The normalized angles that would point the gaze at `target` (camera coordinates, mm).
    pub fn pitchyaw_towards(&self, target: Vector3<f64>) -> [f64; 2] {
        vector_to_pitchyaw(-(self.norm_rotation * (target - self.origin)))
    }
}

pub struct GazeNet {
    model: Retained<MLModel>,
    /// Network input, [1, 3, 224, 224] float32, contiguous (CHW, ImageNet-normalized RGB).
    input: Retained<MLMultiArray>,
    input_name: Retained<NSString>,
    output_name: Retained<NSString>,
    /// Last normalized face, 0RGB, for display.
    pub crop: Vec<u32>,
    pub last_ms: f32,
}

fn ns_err(e: Retained<NSError>) -> anyhow::Error {
    anyhow!("{}", e.localizedDescription())
}

impl GazeNet {
    /// Loads the compiled CoreML model on all compute units: CoreML puts it on the Neural Engine.
    /// M3 Pro: 4.7 ms per frame, 2.6 s to load (GPU: 11 ms; ONNX Runtime + CoreML: 13.6 ms and
    /// 26 s to load, 5.8 GB of memory). On real face crops the Neural Engine's float16 output is
    /// within 0.08° (median, max 0.18°) of the CPU.
    pub fn new(models: &Path) -> Result<GazeNet> {
        let units = MLComputeUnits::All;
        let path = models.join(MODEL_DIR);
        if !path.exists() {
            bail!("{} missing: run scripts/export-unigaze.sh", path.display());
        }
        let t = Instant::now();
        // SAFETY: plain CoreML calls with valid, retained arguments.
        let (model, input) = unsafe {
            let config = MLModelConfiguration::new();
            config.setComputeUnits(units);
            let url = NSURL::fileURLWithPath(&NSString::from_str(&path.display().to_string()));
            let model = MLModel::modelWithContentsOfURL_configuration_error(&url, &config)
                .map_err(ns_err)?;
            let shape: Vec<Retained<NSNumber>> = [1usize, 3, SIZE, SIZE]
                .iter()
                .map(|&d| NSNumber::new_usize(d))
                .collect();
            let input = MLMultiArray::initWithShape_dataType_error(
                MLMultiArray::alloc(),
                &NSArray::from_retained_slice(&shape),
                MLMultiArrayDataType::Float32,
            )
            .map_err(ns_err)?;
            let strides: Vec<usize> = input.strides().iter().map(|n| n.as_usize()).collect();
            if strides != [3 * SIZE * SIZE, SIZE * SIZE, SIZE, 1] {
                bail!("unexpected input strides {strides:?}");
            }
            (model, input)
        };
        let net = GazeNet {
            model,
            input,
            input_name: NSString::from_str("image"),
            output_name: NSString::from_str("pitchyaw"),
            crop: vec![0; SIZE * SIZE],
            last_ms: 0.0,
        };
        eprintln!("gaze network loaded in {:.1} s", t.elapsed().as_secs_f32());
        Ok(net)
    }

    fn infer(&self) -> Result<[f32; 2]> {
        // SAFETY: plain CoreML calls with valid, retained arguments; the output array is read
        // while it is retained.
        unsafe {
            let value = MLFeatureValue::featureValueWithMultiArray(&self.input);
            let dict = NSDictionary::<NSString, AnyObject>::from_slices(
                &[&*self.input_name],
                &[value.as_ref()],
            );
            let provider = MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &dict,
            )
            .map_err(ns_err)?;
            let out = self
                .model
                .predictionFromFeatures_error(ProtocolObject::from_ref(&*provider))
                .map_err(ns_err)?;
            let arr = out
                .featureValueForName(&self.output_name)
                .and_then(|v| v.multiArrayValue())
                .context("model output missing")?;
            if arr.count() < 2 {
                bail!("model output has {} values", arr.count());
            }
            #[allow(deprecated)]
            let p = arr.dataPointer();
            let dt = arr.dataType();
            Ok(if dt == MLMultiArrayDataType::Float32 {
                let v = p.cast::<f32>().as_ptr();
                [*v, *v.add(1)]
            } else if dt == MLMultiArrayDataType::Float16 {
                let v = p.cast::<u16>().as_ptr();
                [f16_to_f32(*v), f16_to_f32(*v.add(1))]
            } else {
                bail!("unexpected output type {dt:?}");
            })
        }
    }

    pub const CROP_SIZE: usize = SIZE;

    pub fn estimate(
        &mut self,
        img: Bgra,
        face: &Face,
        pose: &HeadPose,
        cam: &Intrinsics,
    ) -> Result<Gaze> {
        // Face centre in camera coordinates. Depth from the head scale (pixels per cm).
        let z = cam.f / pose.scale as f64 * 10.0;
        let (mut u, mut v) = (0.0, 0.0);
        for &i in &CENTRE_POINTS {
            u += face.points[i][0] as f64 / CENTRE_POINTS.len() as f64;
            v += face.points[i][1] as f64 / CENTRE_POINTS.len() as f64;
        }
        let origin = Vector3::new((u - cam.cx) / cam.f * z, (v - cam.cy) / cam.f * z, z);

        // Normalized camera: looks at the face centre, its x axis follows the head's x axis.
        let head_x = (pose.rotation * Vector3::x()).cast::<f64>();
        let forward = origin.normalize();
        let down = forward.cross(&head_x).normalize();
        let right = down.cross(&forward).normalize();
        let r = Matrix3::from_rows(&[right.transpose(), down.transpose(), forward.transpose()]);
        let cam_norm = Matrix3::new(
            FOCAL_NORM,
            0.0,
            SIZE as f64 / 2.0,
            0.0,
            FOCAL_NORM,
            SIZE as f64 / 2.0,
            0.0,
            0.0,
            1.0,
        );
        let s = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, DISTANCE_NORM / origin.norm()));
        let w = cam_norm * s * r * cam.matrix().try_inverse().context("camera matrix")?;
        let inv = w.try_inverse().context("normalization warp")?;
        self.warp(img, &inv);

        let t = Instant::now();
        let py = self.infer()?;
        self.last_ms = t.elapsed().as_secs_f32() * 1e3;
        Ok(Gaze {
            pitchyaw: [py[0] as f64, py[1] as f64],
            origin,
            norm_rotation: r,
        })
    }

    /// Fill the network input (CHW, ImageNet-normalized RGB) and the display crop by sampling the
    /// frame through the inverse normalization homography (OpenCV warpPerspective convention:
    /// integer pixel coordinates are pixel centres).
    fn warp(&mut self, img: Bgra, inv: &Matrix3<f64>) {
        let (iw, ih) = (img.width as isize, img.height as isize);
        let stride = img.width * 4;
        let d = img.data;
        let px = |x: isize, y: isize| -> [f32; 3] {
            if x < 0 || y < 0 || x >= iw || y >= ih {
                return [0.0; 3];
            }
            let i = y as usize * stride + x as usize * 4;
            [d[i + 2] as f32, d[i + 1] as f32, d[i] as f32]
        };
        let plane = SIZE * SIZE;
        // SAFETY: a contiguous float32 array of 3·SIZE² elements (checked in `new`), owned by
        // `self`; nothing else reads or writes it while this `&mut self` borrow lasts.
        let input: &mut [f32] = unsafe {
            #[allow(deprecated)]
            let p = self.input.dataPointer().cast::<f32>();
            std::slice::from_raw_parts_mut(p.as_ptr(), 3 * SIZE * SIZE)
        };
        let crop = &mut self.crop;
        for y in 0..SIZE {
            for x in 0..SIZE {
                let p = inv * Vector3::new(x as f64, y as f64, 1.0);
                let (sx, sy) = ((p.x / p.z) as f32, (p.y / p.z) as f32);
                let (ix, iy) = (sx.floor() as isize, sy.floor() as isize);
                let (ax, ay) = (sx - ix as f32, sy - iy as f32);
                let (p00, p10, p01, p11) = (
                    px(ix, iy),
                    px(ix + 1, iy),
                    px(ix, iy + 1),
                    px(ix + 1, iy + 1),
                );
                let mut rgb = [0u32; 3];
                for c in 0..3 {
                    let top = p00[c] + (p10[c] - p00[c]) * ax;
                    let bot = p01[c] + (p11[c] - p01[c]) * ax;
                    let val = top + (bot - top) * ay;
                    input[c * plane + y * SIZE + x] = (val / 255.0 - MEAN[c]) / STD[c];
                    rgb[c] = val.round().clamp(0.0, 255.0) as u32;
                }
                crop[y * SIZE + x] = (rgb[0] << 16) | (rgb[1] << 8) | rgb[2];
            }
        }
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, frac) = (
        (h >> 15) as u32,
        ((h >> 10) & 0x1f) as u32,
        (h & 0x3ff) as u32,
    );
    let bits = match exp {
        0 if frac == 0 => sign << 31,
        0 => {
            // Subnormal: renormalize.
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            (sign << 31) | (e << 23) | ((f & 0x3ff) << 13)
        }
        31 => (sign << 31) | (0xff << 23) | (frac << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        for (h, f) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x3555, 0.33325195),
            (0x0001, 5.9604645e-8),
            (0, 0.0),
        ] {
            assert_eq!(f16_to_f32(h), f, "{h:#x}");
        }
    }

    #[test]
    fn pitchyaw_round_trip() {
        for p in [[0.1, -0.3], [-0.4, 0.2], [0.0, 0.0]] {
            let q = vector_to_pitchyaw(pitchyaw_to_vector(p));
            assert!((p[0] - q[0]).abs() < 1e-9 && (p[1] - q[1]).abs() < 1e-9);
        }
    }

    #[test]
    fn towards_and_direction_agree() {
        let g = Gaze {
            pitchyaw: [0.0, 0.0],
            origin: Vector3::new(30.0, 120.0, 600.0),
            norm_rotation: nalgebra::Rotation3::from_euler_angles(0.1, -0.2, 0.05).into_inner(),
        };
        let target = Vector3::new(-150.0, -40.0, 0.0);
        let dir = g.direction(g.pitchyaw_towards(target));
        let want = (target - g.origin).normalize();
        assert!((dir - want).norm() < 1e-9, "{dir:?} vs {want:?}");
    }
}
