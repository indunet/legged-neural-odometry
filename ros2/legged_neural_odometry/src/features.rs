//! Time-weighted IMU and interpolated sensors on a fixed 20 ms device-time grid.
use crate::attitude::Attitude;
use crate::sample::{SampleFault, SensorSample};
pub const FRAME_DT: f64 = 0.02;
pub struct FeatureFrame {
    pub t: f64,
    pub features: [f32; 25],
    pub imu_yaw: f64,
    pub ready: bool,
}
pub struct FeatureBuilder {
    pub attitude: Attitude,
    previous: Option<(SensorSample, [f64; 3], bool)>,
    frame_origin: f64,
    frame_index: u64,
    integral: [f64; 6],
}
impl FeatureBuilder {
    pub fn new() -> Self {
        Self {
            attitude: Attitude::new(),
            previous: None,
            frame_origin: 0.0,
            frame_index: 1,
            integral: [0.0; 6],
        }
    }
    pub fn push_frames(&mut self, sample: &SensorSample) -> Result<Vec<FeatureFrame>, SampleFault> {
        let gravity = self.attitude.update(sample)?;
        let Some((previous, previous_gravity, previous_ready)) = &self.previous else {
            self.previous = Some((sample.clone(), gravity, self.attitude.ready));
            self.frame_origin = sample.t;
            return Ok(Vec::new());
        };
        let mut start = previous.t;
        let span = sample.t - previous.t;
        let mut raw0 = [0.0; 6];
        let mut raw1 = [0.0; 6];
        raw0[..3].copy_from_slice(&previous.gyro);
        raw0[3..].copy_from_slice(&previous.accel);
        raw1[..3].copy_from_slice(&sample.gyro);
        raw1[3..].copy_from_slice(&sample.accel);
        let mut frames = Vec::new();
        while start < sample.t - 1e-12 {
            let boundary = self.frame_origin + self.frame_index as f64 * FRAME_DT;
            let stop = sample.t.min(boundary);
            let a = (start - previous.t) / span;
            let b = (stop - previous.t) / span;
            for i in 0..6 {
                let delta = raw1[i] - raw0[i];
                self.integral[i] +=
                    0.5 * ((raw0[i] + a * delta) + (raw0[i] + b * delta)) * (stop - start);
            }
            if stop >= boundary - 1e-10 {
                let mut g = [0.0; 3];
                for i in 0..3 {
                    g[i] = previous_gravity[i] + b * (gravity[i] - previous_gravity[i]);
                }
                let length = g.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
                let mut features = [0.0_f32; 25];
                for i in 0..6 {
                    features[i] = (self.integral[i] / FRAME_DT) as f32;
                }
                for i in 0..3 {
                    features[6 + i] = (g[i] / length) as f32;
                }
                for i in 0..8 {
                    features[9 + i] = (previous.q[i] + b * (sample.q[i] - previous.q[i])) as f32;
                    features[17 + i] =
                        (previous.dq[i] + b * (sample.dq[i] - previous.dq[i])) as f32;
                }
                let delta = sample.imu_yaw - previous.imu_yaw;
                let yaw = previous.imu_yaw + b * delta.sin().atan2(delta.cos());
                frames.push(FeatureFrame {
                    t: boundary,
                    features,
                    imu_yaw: yaw,
                    ready: if b >= 1.0 - 1e-9 {
                        self.attitude.ready
                    } else {
                        *previous_ready
                    },
                });
                self.integral = [0.0; 6];
                self.frame_index += 1;
            }
            start = stop;
        }
        self.previous = Some((sample.clone(), gravity, self.attitude.ready));
        Ok(frames)
    }
}
