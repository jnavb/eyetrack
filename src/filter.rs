//! Gaze smoothing: a One Euro filter (Casiez, Roussel, Vogel, CHI 2012) on the 2-D gaze point.
//!
//! A first-order low-pass filter whose cutoff rises with speed: while the eye fixates, the cutoff
//! stays near `min_cutoff` and frame-to-frame noise is averaged away; during a saccade the speed
//! (itself low-passed at `d_cutoff`) raises the cutoff so the point follows the jump with little
//! lag. Works in degrees of visual angle, so the parameters hold at any viewing distance.

#[derive(Clone, Copy, Debug)]
pub struct OneEuro {
    /// Cutoff while still (Hz).
    pub min_cutoff: f64,
    /// Cutoff increase per °/s of speed (Hz per °/s).
    pub beta: f64,
    /// Cutoff of the speed estimate (Hz).
    pub d_cutoff: f64,
    state: Option<State>,
}

#[derive(Clone, Copy, Debug)]
struct State {
    t: f64,
    x: [f64; 2],
    dx: [f64; 2],
}

/// Smoothing factor of a first-order low-pass at `cutoff` Hz for a step of `dt` seconds.
fn alpha(cutoff: f64, dt: f64) -> f64 {
    let tau = 1.0 / (std::f64::consts::TAU * cutoff);
    1.0 / (1.0 + tau / dt)
}

impl Default for OneEuro {
    /// Tuned by a sweep for this tracker (≈1.5° frame-to-frame noise): at 20 fps fixation noise
    /// drops 2.25× and a 10° saccade is 90% followed within ≈110 ms (more and faster at higher
    /// frame rates). Lower min_cutoff/beta smooth more but lag saccades past 170 ms.
    fn default() -> OneEuro {
        OneEuro {
            min_cutoff: 0.4,
            beta: 0.06,
            d_cutoff: 1.0,
            state: None,
        }
    }
}

impl OneEuro {
    /// Filter one sample: `t` in seconds, `p` in degrees. Gaps over half a second restart it.
    pub fn filter(&mut self, t: f64, p: [f64; 2]) -> [f64; 2] {
        let Some(s) = self.state.filter(|s| t > s.t && t - s.t < 0.5) else {
            self.state = Some(State {
                t,
                x: p,
                dx: [0.0; 2],
            });
            return p;
        };
        let dt = t - s.t;
        let ad = alpha(self.d_cutoff, dt);
        let dx = [0, 1].map(|k| s.dx[k] + ad * ((p[k] - s.x[k]) / dt - s.dx[k]));
        let speed = dx[0].hypot(dx[1]);
        let a = alpha(self.min_cutoff + self.beta * speed, dt);
        let x = [0, 1].map(|k| s.x[k] + a * (p[k] - s.x[k]));
        self.state = Some(State { t, x, dx });
        x
    }

    pub fn reset(&mut self) {
        self.state = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u64) -> f64 {
        // Sum of uniforms ≈ Gaussian, unit standard deviation.
        (0..12)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (*seed >> 11) as f64 / (1u64 << 53) as f64
            })
            .sum::<f64>()
            - 6.0
    }

    #[test]
    fn reduces_fixation_noise() {
        for fps in [20.0, 30.0, 60.0] {
            let mut f = OneEuro::default();
            let mut seed = 3;
            let (mut raw, mut out) = (0.0, 0.0);
            let n = 2000;
            for i in 0..n {
                let p = [1.5 * noise(&mut seed), 1.5 * noise(&mut seed)];
                let q = f.filter(i as f64 / fps, p);
                if i > 50 {
                    raw += p[0] * p[0] + p[1] * p[1];
                    out += q[0] * q[0] + q[1] * q[1];
                }
            }
            let gain = (raw / out).sqrt();
            assert!(gain > 2.1, "{fps} fps: noise reduced only {gain:.2}×");
        }
    }

    #[test]
    fn follows_saccades() {
        for fps in [20.0, 30.0, 60.0] {
            let mut f = OneEuro::default();
            let mut seed = 5;
            let mut reached = None;
            for i in 0..(fps as usize) {
                let target = if i < 10 { 0.0 } else { 10.0 };
                let q = f.filter(i as f64 / fps, [target + 1.5 * noise(&mut seed), 0.0]);
                if i >= 10 && reached.is_none() && q[0] > 9.0 {
                    reached = Some((i - 10) as f64 / fps);
                }
            }
            let ms = reached.expect("never reached 90%") * 1e3;
            assert!(
                ms <= 150.0,
                "{fps} fps: 90% of a 10° saccade after {ms:.0} ms"
            );
        }
    }
}
