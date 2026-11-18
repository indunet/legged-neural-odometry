use legged_neural_odometry::{AdapterConfig, SensorAdapter};
use serde::Deserialize;
#[derive(Deserialize)]
struct Expected {
    gyro: [f64; 3],
    accel: [f64; 3],
    q: [f64; 8],
    dq: [f64; 8],
    yaw: f64,
}
#[derive(Deserialize)]
struct Row {
    t: f64,
    gyro: [f64; 3],
    accel: [f64; 3],
    q: [f64; 8],
    dq: [f64; 8],
    quaternion: [f64; 4],
    expected: Expected,
}
#[derive(Deserialize)]
struct Case {
    target: [f64; 3],
    rotation: [[f64; 3]; 3],
    zero: [f64; 8],
    scale: [f64; 8],
    rows: Vec<Row>,
}
#[test]
fn mounting_lever_arm_and_encoders_match_python() {
    let cases: Vec<Case> = serde_json::from_str(include_str!("adapter_golden.json")).unwrap();
    for case in cases {
        let mut adapter = SensorAdapter::new(AdapterConfig {
            rotation_pelvis_sensor: case.rotation,
            target_position: case.target,
            joint_zero: case.zero,
            joint_scale: case.scale,
            ..AdapterConfig::default()
        })
        .unwrap();
        for row in case.rows {
            let got = adapter
                .sample(
                    row.t,
                    row.gyro,
                    row.accel,
                    row.q,
                    row.dq,
                    row.quaternion,
                    row.t,
                    row.t,
                )
                .unwrap();
            for (a, b) in got
                .gyro
                .iter()
                .chain(got.accel.iter())
                .chain(got.q.iter())
                .chain(got.dq.iter())
                .zip(
                    row.expected
                        .gyro
                        .iter()
                        .chain(row.expected.accel.iter())
                        .chain(row.expected.q.iter())
                        .chain(row.expected.dq.iter()),
                )
            {
                assert!((a - b).abs() < 1e-10, "{} != {}", a, b);
            }
            assert!((got.imu_yaw - row.expected.yaw).abs() < 1e-12);
        }
    }
}
