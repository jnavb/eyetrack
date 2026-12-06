//! Image helpers: rotated crops (the "ROI warp" every model input goes through) and downscaling.

/// A borrowed BGRA image.
#[derive(Clone, Copy)]
pub struct Bgra<'a> {
    pub width: usize,
    pub height: usize,
    pub data: &'a [u8],
}

/// A rotated rectangle in image pixels: centre, size, and rotation (radians, image coordinates,
/// y down). Local x runs along `angle`, local y perpendicular to it.
#[derive(Clone, Copy, Debug)]
pub struct Roi {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub angle: f32,
}

impl Roi {
    /// Map normalized ROI coordinates (0..1, 0..1) to image pixels.
    #[inline]
    pub fn image_point(&self, u: f32, v: f32) -> (f32, f32) {
        let (s, c) = self.angle.sin_cos();
        let lx = (u - 0.5) * self.w;
        let ly = (v - 0.5) * self.h;
        (self.cx + lx * c - ly * s, self.cy + lx * s + ly * c)
    }

    /// Map image pixels to normalized ROI coordinates.
    #[inline]
    pub fn roi_point(&self, x: f32, y: f32) -> (f32, f32) {
        let (s, c) = self.angle.sin_cos();
        let dx = x - self.cx;
        let dy = y - self.cy;
        (
            (dx * c + dy * s) / self.w + 0.5,
            (-dx * s + dy * c) / self.h + 0.5,
        )
    }
}

/// Value range a model wants its RGB input in.
#[derive(Clone, Copy)]
pub enum Norm {
    /// 0..1
    Unit,
    /// -1..1
    Signed,
}

/// Bilinearly sample `roi` from `img` into an `ow`×`oh` RGB float tensor (HWC). Pixels outside
/// the image are black.
pub fn warp_rgb_f32(img: Bgra, roi: &Roi, ow: usize, oh: usize, norm: Norm, out: &mut Vec<f32>) {
    out.clear();
    out.resize(ow * oh * 3, 0.0);
    let (scale, bias) = match norm {
        Norm::Unit => (1.0 / 255.0, 0.0),
        Norm::Signed => (2.0 / 255.0, -1.0),
    };
    let (s, c) = roi.angle.sin_cos();
    // Per-output-pixel step vectors in image space.
    let (dxu, dyu) = (c * roi.w / ow as f32, s * roi.w / ow as f32);
    let (dxv, dyv) = (-s * roi.h / oh as f32, c * roi.h / oh as f32);
    let (x0, y0) = roi.image_point(0.5 / ow as f32, 0.5 / oh as f32);
    let (w, h) = (img.width as isize, img.height as isize);
    let stride = img.width * 4;
    let d = img.data;
    let px = |x: isize, y: isize| -> [f32; 3] {
        if x < 0 || y < 0 || x >= w || y >= h {
            return [0.0; 3];
        }
        let i = y as usize * stride + x as usize * 4;
        [d[i + 2] as f32, d[i + 1] as f32, d[i] as f32]
    };
    for v in 0..oh {
        let mut x = x0 + dxv * v as f32;
        let mut y = y0 + dyv * v as f32;
        let row = &mut out[v * ow * 3..(v + 1) * ow * 3];
        for o in row.chunks_exact_mut(3) {
            let (fx, fy) = (x - 0.5, y - 0.5);
            let (ix, iy) = (fx.floor() as isize, fy.floor() as isize);
            let (ax, ay) = (fx - ix as f32, fy - iy as f32);
            let (p00, p10, p01, p11) = (
                px(ix, iy),
                px(ix + 1, iy),
                px(ix, iy + 1),
                px(ix + 1, iy + 1),
            );
            for k in 0..3 {
                let top = p00[k] + (p10[k] - p00[k]) * ax;
                let bot = p01[k] + (p11[k] - p01[k]) * ax;
                o[k] = (top + (bot - top) * ay) * scale + bias;
            }
            x += dxu;
            y += dyu;
        }
    }
}

/// Same as `warp_rgb_f32` but produces 0RGB pixels for display.
pub fn warp_u32(img: Bgra, roi: &Roi, ow: usize, oh: usize, out: &mut [u32], out_stride: usize) {
    let mut tmp = Vec::new();
    warp_rgb_f32(img, roi, ow, oh, Norm::Unit, &mut tmp);
    for v in 0..oh {
        for u in 0..ow {
            let p = &tmp[(v * ow + u) * 3..];
            let q = |f: f32| (f * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
            out[v * out_stride + u] = (q(p[0]) << 16) | (q(p[1]) << 8) | q(p[2]);
        }
    }
}

/// Box-filter downscale by an integer factor, BGRA → BGRA.
pub fn downscale_bgra(img: Bgra, k: usize, out: &mut Vec<u8>) -> (usize, usize) {
    let (ow, oh) = (img.width / k, img.height / k);
    out.clear();
    out.resize(ow * oh * 4, 255);
    let stride = img.width * 4;
    let n = (k * k) as u32;
    let mut acc = vec![[0u32; 3]; ow];
    for oy in 0..oh {
        acc.iter_mut().for_each(|a| *a = [0; 3]);
        for dy in 0..k {
            let row = &img.data[(oy * k + dy) * stride..][..ow * k * 4];
            for (ox, a) in acc.iter_mut().enumerate() {
                for p in row[ox * k * 4..(ox + 1) * k * 4].chunks_exact(4) {
                    a[0] += p[0] as u32;
                    a[1] += p[1] as u32;
                    a[2] += p[2] as u32;
                }
            }
        }
        let orow = &mut out[oy * ow * 4..(oy + 1) * ow * 4];
        for (o, a) in orow.chunks_exact_mut(4).zip(&acc) {
            o[0] = (a[0] / n) as u8;
            o[1] = (a[1] / n) as u8;
            o[2] = (a[2] / n) as u8;
        }
    }
    (ow, oh)
}

/// Box-filter downscale by an integer factor, BGRA → 0RGB u32 (minifb's pixel format).
pub fn downscale_to_u32(img: Bgra, k: usize, out: &mut [u32]) {
    let (ow, oh) = (img.width / k, img.height / k);
    let stride = img.width * 4;
    let n = (k * k) as u32;
    for oy in 0..oh {
        for ox in 0..ow {
            let mut a = [0u32; 3];
            for dy in 0..k {
                let row = &img.data[(oy * k + dy) * stride + ox * k * 4..][..k * 4];
                for p in row.chunks_exact(4) {
                    a[0] += p[0] as u32;
                    a[1] += p[1] as u32;
                    a[2] += p[2] as u32;
                }
            }
            out[oy * ow + ox] = ((a[2] / n) << 16) | ((a[1] / n) << 8) | (a[0] / n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roi_round_trip() {
        let r = Roi {
            cx: 100.0,
            cy: 50.0,
            w: 40.0,
            h: 20.0,
            angle: 0.3,
        };
        let (x, y) = r.image_point(0.2, 0.9);
        let (u, v) = r.roi_point(x, y);
        assert!((u - 0.2).abs() < 1e-5 && (v - 0.9).abs() < 1e-5);
    }

    #[test]
    fn warp_identity_copies_pixels() {
        // 4x2 image with distinct red values; an axis-aligned ROI covering it exactly.
        let mut data = vec![0u8; 4 * 2 * 4];
        for i in 0..8 {
            data[i * 4 + 2] = (i * 10) as u8;
        }
        let img = Bgra {
            width: 4,
            height: 2,
            data: &data,
        };
        let roi = Roi {
            cx: 2.0,
            cy: 1.0,
            w: 4.0,
            h: 2.0,
            angle: 0.0,
        };
        let mut out = Vec::new();
        warp_rgb_f32(img, &roi, 4, 2, Norm::Unit, &mut out);
        for i in 0..8 {
            assert!(
                (out[i * 3] * 255.0 - (i * 10) as f32).abs() < 1e-3,
                "pixel {i}"
            );
        }
    }
}
