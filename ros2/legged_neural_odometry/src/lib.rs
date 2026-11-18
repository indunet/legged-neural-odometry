//! Neural planar odometry for the Unitree G1.
//!
//! The numeric path matches `g1_odom.runtime.Odometry`: 500 Hz IMU and eight
//! hip/knee joints become 50 Hz features, the bundled `models/estimator.onnx` predicts
//! heading-frame velocity, and IMU yaw integrates that velocity.

mod attitude;
mod device_clock;
mod features;
mod hardware;
mod odometry;
mod rotation;
mod sample;
mod standstill;
mod stats;
mod trail;
mod uncertainty;
pub mod web;

pub use odometry::{onnxruntime_library, Odometry, OdometryError, OdometryResult, FEATURE_NAMES};
pub use sample::{SampleFault, SensorSample};
pub use trail::{Query, Trail};
pub use uncertainty::{ros_covariance, Quality};

pub use device_clock::{ClockError, DeviceClock};
pub use hardware::{AdapterConfig, SensorAdapter, PELVIS_IMU_POSITION};
pub use standstill::{StandstillConfig, StationaryDiagnostics};
