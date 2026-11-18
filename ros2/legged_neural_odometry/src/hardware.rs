//! Explicit rigid pelvis-IMU contract. Inputs are absolute rad/rad/s in SDK joint order.
use crate::rotation::Mat3;
use crate::sample::{SampleFault, SensorSample};
pub const PELVIS_IMU_POSITION: [f64; 3] = [0.04525, 0.0, -0.08339];
#[derive(Clone, Debug)]
pub struct AdapterConfig {
    pub rotation_pelvis_sensor: [[f64; 3]; 3],
    pub imu_position: [f64; 3],
    pub target_position: [f64; 3],
    pub joint_zero: [f64; 8],
    pub joint_scale: [f64; 8],
    pub joint_sign: [f64; 8],
    pub max_skew_s: f64,
}
impl Default for AdapterConfig {
    fn default() -> Self {
        Self {
            rotation_pelvis_sensor: Mat3::identity().0,
            imu_position: PELVIS_IMU_POSITION,
            target_position: PELVIS_IMU_POSITION,
            joint_zero: [0.0; 8],
            joint_scale: [1.0; 8],
            joint_sign: [1.0; 8],
            max_skew_s: 0.004,
        }
    }
}
pub struct SensorAdapter {
    config: AdapterConfig,
    last: Option<(f64, [f64; 3])>,
}
impl SensorAdapter {
    pub fn new(config: AdapterConfig) -> Result<Self, String> {
        let r = config.rotation_pelvis_sensor;
        if !r
            .iter()
            .flatten()
            .chain(config.imu_position.iter())
            .chain(config.target_position.iter())
            .chain(config.joint_zero.iter())
            .chain(config.joint_scale.iter())
            .chain(config.joint_sign.iter())
            .all(|v| v.is_finite())
            || !config.joint_scale.iter().all(|v| *v > 0.0)
            || !config.joint_sign.iter().all(|v| v.abs() == 1.0)
            || !config.max_skew_s.is_finite()
            || config.max_skew_s < 0.0
        {
            return Err("invalid sensor calibration".into());
        }
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        for i in 0..3 {
            for j in 0..3 {
                let dot = (0..3).map(|k| r[k][i] * r[k][j]).sum::<f64>();
                if (dot - if i == j { 1.0 } else { 0.0 }).abs() > 1e-6 || det < 0.999 {
                    return Err("rotation_pelvis_sensor must be a proper rotation".into());
                }
            }
        }
        Ok(Self { config, last: None })
    }
    pub fn reset(&mut self) {
        self.last = None;
    }
    pub fn sample(
        &mut self,
        t: f64,
        gyro: [f64; 3],
        accel: [f64; 3],
        q: [f64; 8],
        dq: [f64; 8],
        quaternion: [f64; 4],
        imu_t: f64,
        joint_t: f64,
    ) -> Result<SensorSample, SampleFault> {
        if ![t, imu_t, joint_t].iter().all(|v| v.is_finite())
            || imu_t > t + 1e-9
            || joint_t > t + 1e-9
            || t - imu_t > self.config.max_skew_s
            || t - joint_t > self.config.max_skew_s
        {
            return Err(SampleFault::Alignment);
        }
        if let Some((last, _)) = self.last {
            if t <= last {
                return Err(SampleFault::Timestamp);
            }
        }
        if !gyro
            .iter()
            .chain(accel.iter())
            .chain(q.iter())
            .chain(dq.iter())
            .chain(quaternion.iter())
            .all(|v| v.is_finite())
        {
            return Err(SampleFault::NonFinite);
        }
        let length = quaternion.iter().map(|v| v * v).sum::<f64>().sqrt();
        if length < 1e-8 {
            return Err(SampleFault::Quaternion);
        }
        let [w, x, y, z] = quaternion.map(|v| v / length);
        let world_sensor = Mat3([
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]);
        let r = Mat3(self.config.rotation_pelvis_sensor);
        let rotate = |v: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|i| (0..3).map(|j| r.0[i][j] * v[j]).sum())
        };
        let omega = rotate(gyro);
        let mut force = rotate(accel);
        let alpha = match self.last {
            None => [0.0; 3],
            Some((last, previous)) => {
                std::array::from_fn(|i| (omega[i] - previous[i]) / (t - last))
            }
        };
        let offset =
            std::array::from_fn(|i| self.config.imu_position[i] - self.config.target_position[i]);
        let angular = cross(alpha, offset);
        let centripetal = cross(omega, cross(omega, offset));
        for i in 0..3 {
            force[i] -= angular[i] + centripetal[i];
        }
        let transpose = Mat3(std::array::from_fn(|i| std::array::from_fn(|j| r.0[j][i])));
        let world_pelvis = world_sensor.mul(transpose);
        let yaw = world_pelvis.0[1][0].atan2(world_pelvis.0[0][0]);
        let angles = std::array::from_fn(|i| {
            (q[i] * self.config.joint_sign[i] - self.config.joint_zero[i])
                * self.config.joint_scale[i]
        });
        let velocities =
            std::array::from_fn(|i| dq[i] * self.config.joint_sign[i] * self.config.joint_scale[i]);
        if angles.iter().any(|v| v.abs() > 4.0 * std::f64::consts::PI) {
            return Err(SampleFault::JointAngle);
        }
        if !force
            .iter()
            .chain(omega.iter())
            .chain(angles.iter())
            .chain(velocities.iter())
            .all(|v| v.is_finite())
        {
            return Err(SampleFault::NonFinite);
        }
        self.last = Some((t, omega));
        Ok(SensorSample {
            t,
            gyro: omega,
            accel: force,
            q: angles,
            dq: velocities,
            imu_yaw: yaw,
            imu_yaw_t: imu_t,
        })
    }
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lever_arm_and_quaternion_are_transformed_and_bad_samples_do_not_advance_history() {
        let config = AdapterConfig {
            imu_position: [0.1, 0.0, 0.0],
            target_position: [0.0; 3],
            ..AdapterConfig::default()
        };
        let mut adapter = SensorAdapter::new(config).unwrap();
        let args = |adapter: &mut SensorAdapter, t, imu_t| {
            adapter.sample(
                t,
                [0.0, 0.0, 2.0],
                [-0.4, 0.0, 9.81],
                [0.0; 8],
                [0.0; 8],
                [1.0, 0.0, 0.0, 0.0],
                imu_t,
                t,
            )
        };
        assert_eq!(
            args(&mut adapter, 0.0, -0.01).unwrap_err(),
            SampleFault::Alignment
        );
        let sample = args(&mut adapter, 0.0, 0.0).unwrap();
        assert!(sample.accel[0].abs() < 1e-12);
        assert_eq!(sample.imu_yaw, 0.0);
        assert_eq!(
            args(&mut adapter, 0.0, 0.0).unwrap_err(),
            SampleFault::Timestamp
        );
    }
}
