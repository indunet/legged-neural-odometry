//! Robust sensor-only zero-velocity evidence, matching Python v2.
use crate::stats::quantile;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct StandstillConfig {
    pub window: usize,
    pub dq_max: f64,
    pub gyro_max: f64,
    pub accel_std_max: f64,
    pub tau: f64,
    pub dwell_s: f64,
    pub q_span_max: f64,
    pub q_step_max: f64,
}
impl Default for StandstillConfig {
    fn default() -> Self {
        Self {
            window: 25,
            dq_max: 0.12,
            gyro_max: 0.06,
            accel_std_max: 0.18,
            tau: 0.15,
            dwell_s: 0.3,
            q_span_max: 0.008,
            q_step_max: 0.003,
        }
    }
}
impl StandstillConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.window < 2
            || ![
                self.dq_max,
                self.gyro_max,
                self.accel_std_max,
                self.tau,
                self.q_span_max,
                self.q_step_max,
            ]
            .iter()
            .all(|x| x.is_finite() && *x > 0.0)
            || !self.dwell_s.is_finite()
            || self.dwell_s < 0.0
        {
            return Err("invalid stationary thresholds/window/dwell".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct StationaryDiagnostics {
    pub reason: &'static str,
    pub q_step: f64,
    pub q_span: Option<f64>,
    pub dq_p90: Option<f64>,
    pub gyro_p90: Option<f64>,
    pub accel_mad_std: Option<f64>,
}
pub struct StandstillDetector {
    config: StandstillConfig,
    history: Vec<[f64; 25]>,
    pub value: f64,
    quiet_seconds: f64,
    active: bool,
    pub diagnostics: StationaryDiagnostics,
}
impl StandstillDetector {
    pub fn new(config: StandstillConfig) -> Self {
        Self {
            config,
            history: Vec::new(),
            value: 0.0,
            quiet_seconds: 0.0,
            active: false,
            diagnostics: StationaryDiagnostics {
                reason: "warming_up",
                q_step: 0.0,
                q_span: None,
                dq_p90: None,
                gyro_p90: None,
                accel_mad_std: None,
            },
        }
    }
    pub fn update(&mut self, frame: &[f32; 25]) -> f64 {
        let frame = frame.map(f64::from);
        let mut step = 0.0_f64;
        let mut coherent = false;
        if let Some(previous) = self.history.last() {
            for i in 9..17 {
                let delta = (frame[i] - previous[i]).abs();
                step = step.max(delta);
                coherent |=
                    delta > self.config.q_step_max && frame[i + 8].abs() > self.config.dq_max;
            }
        }
        let norm = |row: &[f64; 25], start: usize| {
            (row[start].powi(2) + row[start + 1].powi(2) + row[start + 2].powi(2)).sqrt()
        };
        let moving = step > 2.0 * self.config.q_step_max || coherent || norm(&frame, 0) > 0.16;
        self.history.push(frame);
        if self.history.len() > self.config.window {
            self.history.remove(0);
        }
        if self.history.len() < self.config.window {
            self.diagnostics.q_step = step;
            return self.value;
        }
        let q_span = (9..17)
            .map(|i| {
                let values: Vec<_> = self.history.iter().map(|r| r[i]).collect();
                quantile(values.clone(), 0.95) - quantile(values, 0.05)
            })
            .fold(0.0_f64, f64::max);
        let dq = quantile(
            self.history
                .iter()
                .flat_map(|r| r[17..25].iter().map(|v| v.abs()))
                .collect(),
            0.9,
        );
        let gyro = quantile(self.history.iter().map(|r| norm(r, 0)).collect(), 0.9);
        let norms: Vec<_> = self.history.iter().map(|r| norm(r, 3)).collect();
        let median = quantile(norms.clone(), 0.5);
        let accel = 1.4826 * quantile(norms.iter().map(|v| (v - median).abs()).collect(), 0.5);
        let factor = if self.active { 1.5 } else { 1.0 };
        let quiet = !moving
            && q_span < factor * self.config.q_span_max
            && dq < factor * self.config.dq_max
            && gyro < factor * self.config.gyro_max
            && accel < factor * self.config.accel_std_max;
        if quiet {
            self.quiet_seconds += 0.02;
            if self.quiet_seconds >= self.config.dwell_s {
                self.active = true;
                self.value += -(-0.02 / self.config.tau).exp_m1() * (1.0 - self.value);
            }
        } else {
            self.quiet_seconds = 0.0;
            self.value = 0.0;
            self.active = false;
        }
        self.diagnostics = StationaryDiagnostics {
            reason: if self.active {
                "stationary"
            } else if quiet {
                "qualifying"
            } else {
                "motion"
            },
            q_step: step,
            q_span: Some(q_span),
            dq_p90: Some(dq),
            gyro_p90: Some(gyro),
            accel_mad_std: Some(accel),
        };
        self.value
    }
}
pub fn keep_factor(_velocity: [f64; 2], degree: f64) -> f64 {
    1.0 - degree.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn noisy_encoder_dq_does_not_prevent_stillness_and_motion_releases_it() {
        let mut detector = StandstillDetector::new(StandstillConfig::default());
        let mut frame = [0.0; 25];
        frame[5] = 9.81;
        for i in 0..160 {
            frame[17] = if i % 7 == 0 { 0.4 } else { 0.0 };
            detector.update(&frame);
        }
        assert!(detector.value > 0.999);
        assert!(keep_factor([0.4, -0.2], detector.value) < 0.001);
        frame[9] = 0.01;
        frame[17] = 0.5;
        assert_eq!(detector.update(&frame), 0.0);
        assert_eq!(detector.diagnostics.reason, "motion");
    }
}
