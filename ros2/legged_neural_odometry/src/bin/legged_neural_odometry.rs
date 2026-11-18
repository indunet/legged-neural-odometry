//! ROS 2 node: device-timed /lowstate input, v2 runtime, odometry and diagnostics output.
use futures::{executor::LocalPool, task::LocalSpawnExt, StreamExt};
use legged_neural_odometry::{
    onnxruntime_library, ros_covariance, web, AdapterConfig, ClockError, DeviceClock, Odometry,
    OdometryError, Quality, SampleFault, SensorAdapter, SensorSample, StandstillConfig, Trail,
    PELVIS_IMU_POSITION,
};
use r2r::std_srvs::srv::Empty;
use r2r::{builtin_interfaces, nav_msgs, QosProfile};
use std::sync::{Arc, Mutex};
use std::time::Duration;
const DEFAULT_MODEL: &str =
    "/opt/legged-neural-odometry/share/legged_neural_odometry/models/estimator.onnx";
const DEFAULT_JOINTS: [i64; 8] = [0, 1, 2, 3, 6, 7, 8, 9];
struct Config {
    lowstate_topic: String,
    odom_topic: String,
    diagnostics_topic: String,
    odom_frame: String,
    base_frame: String,
    joint_index: [usize; 8],
    model_path: String,
    yaw_drift_deg_min: Option<f64>,
    web_enable: bool,
    web_bind: String,
    web_port: u16,
    trail_length_m: f64,
    trail_duration_s: f64,
    adapter: AdapterConfig,
    stationary: StandstillConfig,
    timestamp_source: String,
    tick_period_s: f64,
}
struct RunState {
    odom: Odometry,
    adapter: SensorAdapter,
    clock: DeviceClock,
    arrival_origin: Option<f64>,
    last_quality: Option<Quality>,
    announced_ready: bool,
    wait_log_t: f64,
}
impl RunState {
    fn reset(&mut self) {
        self.odom.reset();
        self.adapter.reset();
        self.clock.reset();
        self.arrival_origin = None;
        self.last_quality = None;
        self.announced_ready = false;
        self.wait_log_t = f64::NEG_INFINITY;
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = r2r::Context::create()?;
    let mut node = r2r::Node::create(ctx, "legged_neural_odometry", "")?;
    let config = read_config(&node)?;
    let runtime = onnxruntime_library().ok_or("libonnxruntime.so not found; set ORT_DYLIB_PATH")?;
    let mut odom = Odometry::open(
        config.model_path.as_ref(),
        &runtime,
        config.yaw_drift_deg_min,
    )?;
    odom.configure_standstill(config.stationary.clone())?;
    let adapter = SensorAdapter::new(AdapterConfig {
        target_position: odom.imu_position_pelvis_m,
        ..config.adapter.clone()
    })?;
    eprintln!("legged_neural_odometry: model {} runtime {} preprocessing {} IMU target {:?} clock {} tick_period_s {}",
        config.model_path,runtime.display(),odom.preprocessing_version,odom.imu_position_pelvis_m,config.timestamp_source,config.tick_period_s);
    if config.timestamp_source == "arrival" {
        eprintln!("legged_neural_odometry: arrival-time fallback selected; transport jitter affects features");
    }
    let state = Arc::new(Mutex::new(RunState {
        odom,
        adapter,
        clock: DeviceClock::new(config.tick_period_s)?,
        arrival_origin: None,
        last_quality: None,
        announced_ready: false,
        wait_log_t: f64::NEG_INFINITY,
    }));
    let trail = Arc::new(Mutex::new(Trail::new(
        config.trail_length_m,
        config.trail_duration_s,
    )));
    if config.web_enable {
        // The odometry keeps running if the view cannot start (e.g. port in use).
        match web::spawn(&config.web_bind, config.web_port, Arc::clone(&trail)) {
            Ok(addr) => eprintln!("legged_neural_odometry: trajectory view on http://{addr}/"),
            Err(error) => eprintln!(
                "legged_neural_odometry: trajectory view disabled, cannot listen on {}:{}: {error}",
                config.web_bind, config.web_port
            ),
        }
    }
    let reset_name = format!("{}/reset", node.fully_qualified_name()?);
    let mut reset =
        node.create_service::<Empty::Service>(&reset_name, QosProfile::services_default())?;
    let reset_state = Arc::clone(&state);
    let reset_trail = Arc::clone(&trail);
    let mut pool = LocalPool::new();
    pool.spawner().spawn_local(async move {
        while let Some(request) = reset.next().await {
            if let Ok(mut state) = reset_state.lock() {
                state.reset();
            }
            reset_trail
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .clear();
            eprintln!("legged_neural_odometry: reset");
            let _ = request.respond(Empty::Response {});
        }
    })?;
    let mut sub = node.subscribe::<r2r::unitree_hg::msg::LowState>(
        &config.lowstate_topic,
        QosProfile::default(),
    )?;
    let mut odom_qos = QosProfile::sensor_data();
    odom_qos.depth = 10;
    let publisher =
        node.create_publisher::<nav_msgs::msg::Odometry>(&config.odom_topic, odom_qos.clone())?;
    let diagnostics =
        node.create_publisher::<r2r::std_msgs::msg::String>(&config.diagnostics_topic, odom_qos)?;
    let clock = node.get_ros_clock();
    let sub_trail = Arc::clone(&trail);
    pool.spawner().spawn_local(async move {
        while let Some(message)=sub.next().await {
            let arrival={
                let mut clock=clock.lock().unwrap_or_else(|p|p.into_inner());
                match clock.get_now(){Ok(now)=>now.as_secs_f64(),Err(error)=>{
                    eprintln!("legged_neural_odometry: clock error: {error}");continue;
                }}
            };
            let mut state=state.lock().unwrap_or_else(|p|p.into_inner());
            let t=if config.timestamp_source=="device_tick" {
                match state.clock.update(message.tick,arrival) {
                    Ok(t)=>t,
                    Err(ClockError::Duplicate)=>{
                        if arrival-state.wait_log_t>=2.0 {
                            eprintln!("legged_neural_odometry: ignoring duplicate tick (check driver/tick_period_s)");
                            state.wait_log_t=arrival;
                        }
                        continue;
                    },
                    Err(ClockError::Discontinuity)=>{
                        eprintln!("legged_neural_odometry: device tick discontinuity or gap >100 ms; resetting");
                        state.reset();
                        sub_trail.lock().unwrap_or_else(|poison| poison.into_inner()).clear();
                        continue;
                    }
                }
            } else {
                let origin=*state.arrival_origin.get_or_insert(arrival);arrival-origin
            };
            let sample=match sample_from_lowstate(&message,&config,t,&mut state.adapter) {
                Ok(sample)=>sample,
                Err(fault)=>{
                    eprintln!("legged_neural_odometry: {fault}; resetting");
                    state.reset();
                    sub_trail.lock().unwrap_or_else(|poison| poison.into_inner()).clear();
                    continue;
                }
            };
            match state.odom.update(&sample) {
                Ok(None)=>{
                    if !state.announced_ready && arrival-state.wait_log_t>=2.0 {
                        let norm=sample.accel[0].hypot(sample.accel[1]).hypot(sample.accel[2]);
                        eprintln!("legged_neural_odometry: waiting for 0.75 s of stillness and a 25-frame window; accel norm {norm:.3}");
                        state.wait_log_t=arrival;
                    }
                },
                Ok(Some(result))=>{
                    if !state.announced_ready {eprintln!("legged_neural_odometry: publishing {}",config.odom_topic);state.announced_ready=true;}
                    if state.last_quality!=Some(result.quality){
                        eprintln!("legged_neural_odometry: quality {}",result.quality.as_str());state.last_quality=Some(result.quality);
                    }
                    sub_trail
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner())
                        .push(
                            (result.t * 1000.0).round() as i64,
                            result.pose,
                            result.velocity,
                            result.quality,
                        );
                    let stamp_s=if config.timestamp_source=="device_tick" {state.clock.ros_time(result.t)}
                        else {state.arrival_origin.unwrap()+result.t};
                    let sec=stamp_s.floor();
                    let mut nanosec=((stamp_s-sec)*1e9).round() as u32;
                    let mut sec=sec as i32;
                    if nanosec>=1_000_000_000 {sec+=1;nanosec=0;}
                    let stamp=builtin_interfaces::msg::Time {sec,nanosec};
                    if let Err(error)=publisher.publish(&odometry_message(&config,&stamp,&result)) {
                        eprintln!("legged_neural_odometry: publish failed: {error}");
                    }
                    let data=serde_json::json!({"t":result.t,"stamp":stamp_s,"raw_velocity":result.raw_velocity,
                        "velocity":result.velocity,"stationary":result.stationary,"stationary_degree":result.stationary_degree,
                        "stationary_diagnostics":result.stationary_diagnostics,"quality":result.quality.as_str(),
                        "model_path":config.model_path,"timestamp_source":config.timestamp_source});
                    let _=diagnostics.publish(&r2r::std_msgs::msg::String {data:data.to_string()});
                },
                Err(OdometryError::Sample(fault))=>{
                    eprintln!("legged_neural_odometry: {fault}; resetting");
                    state.reset();
                    sub_trail.lock().unwrap_or_else(|poison| poison.into_inner()).clear();
                },
                Err(OdometryError::Model(message))=>{eprintln!("legged_neural_odometry: inference failed: {message}");}
            }
        }
    })?;
    loop {
        node.spin_once(Duration::from_millis(2));
        pool.run_until_stalled();
    }
}
fn array_parameter<const N: usize>(
    node: &r2r::Node,
    name: &str,
    default: [f64; N],
) -> Result<[f64; N], Box<dyn std::error::Error>> {
    let values = node
        .get_parameter::<Option<Vec<f64>>>(name)?
        .unwrap_or_else(|| default.to_vec());
    if values.len() != N || !values.iter().all(|v| v.is_finite()) {
        return Err(format!("{name} must contain {N} finite values").into());
    }
    Ok(values.try_into().unwrap())
}
fn read_config(node: &r2r::Node) -> Result<Config, Box<dyn std::error::Error>> {
    let indices = node
        .get_parameter::<Option<Vec<i64>>>("joint_index")?
        .unwrap_or_else(|| DEFAULT_JOINTS.to_vec());
    if indices.len() != 8 || indices.iter().any(|v| *v < 0 || *v >= 35) {
        return Err("joint_index must be eight motor indices in 0..35".into());
    }
    let mut sorted = indices.clone();
    sorted.sort();
    sorted.dedup();
    if sorted.len() != 8 {
        return Err("joint_index must not contain duplicates".into());
    }
    let joints = std::array::from_fn(|i| indices[i] as usize);
    let string = |name: &str, default: &str| -> Result<String, r2r::Error> {
        Ok(node
            .get_parameter::<Option<String>>(name)?
            .unwrap_or_else(|| default.into()))
    };
    let number = |name: &str, default: f64| -> Result<f64, r2r::Error> {
        Ok(node.get_parameter::<Option<f64>>(name)?.unwrap_or(default))
    };
    if string("joint_angle_convention", "absolute")? != "absolute" {
        return Err("supply absolute radian joint angles, not policy-relative angles".into());
    }
    if string("imu_frame", "pelvis")? != "pelvis" {
        return Err("torso IMU requires dynamic waist kinematics".into());
    }
    let web_port = node
        .get_parameter::<Option<i64>>("web_port")?
        .unwrap_or(18088);
    if !(0..=65535).contains(&web_port) {
        return Err("web_port must be in 0..65535".into());
    }
    let web_port = web_port as u16;
    let rotation = array_parameter(
        node,
        "rotation_pelvis_sensor",
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )?;
    let stationary = StandstillConfig {
        dq_max: number("stationary_dq_max", 0.12)?,
        gyro_max: number("stationary_gyro_max", 0.06)?,
        accel_std_max: number("stationary_accel_std_max", 0.18)?,
        tau: number("stationary_tau", 0.15)?,
        dwell_s: number("stationary_dwell_s", 0.3)?,
        q_span_max: number("stationary_q_span_max", 0.008)?,
        q_step_max: number("stationary_q_step_max", 0.003)?,
        ..StandstillConfig::default()
    };
    stationary.validate()?;
    let timestamp_source = string("timestamp_source", "device_tick")?;
    if !["device_tick", "arrival"].contains(&timestamp_source.as_str()) {
        return Err("timestamp_source must be device_tick or arrival".into());
    }
    let odom_topic = string("odom_topic", "/g1/odom")?;
    Ok(Config {
        lowstate_topic: string("lowstate_topic", "/lowstate")?,
        diagnostics_topic: string("diagnostics_topic", &format!("{odom_topic}/diagnostics"))?,
        odom_topic,
        odom_frame: string("odom_frame", "odom")?,
        base_frame: string("base_frame", "pelvis")?,
        joint_index: joints,
        model_path: string("model_path", DEFAULT_MODEL)?,
        yaw_drift_deg_min: node.get_parameter("yaw_drift_deg_min")?,
        web_enable: node
            .get_parameter::<Option<bool>>("web_enable")?
            .unwrap_or(true),
        web_bind: node
            .get_parameter::<Option<String>>("web_bind")?
            .unwrap_or_else(|| "0.0.0.0".into()),
        web_port,
        trail_length_m: number_param(node, "trail_length_m", 50.0)?,
        trail_duration_s: number_param(node, "trail_duration_s", 120.0)?,
        adapter: AdapterConfig {
            rotation_pelvis_sensor: std::array::from_fn(|i| {
                std::array::from_fn(|j| rotation[i * 3 + j])
            }),
            imu_position: array_parameter(node, "imu_position_pelvis_m", PELVIS_IMU_POSITION)?,
            joint_zero: array_parameter(node, "joint_zero", [0.0; 8])?,
            joint_scale: array_parameter(node, "joint_scale", [1.0; 8])?,
            joint_sign: array_parameter(node, "joint_sign", [1.0; 8])?,
            max_skew_s: number("max_sensor_skew_s", 0.004)?,
            ..AdapterConfig::default()
        },
        stationary,
        timestamp_source,
        tick_period_s: number("tick_period_s", 0.001)?,
    })
}

/// A float parameter that also accepts an integer (`-p trail_length_m:=50`).
fn number_param(
    node: &r2r::Node,
    name: &str,
    default: f64,
) -> Result<f64, Box<dyn std::error::Error>> {
    if let Ok(value) = node.get_parameter::<Option<f64>>(name) {
        return Ok(value.unwrap_or(default));
    }
    let value = node.get_parameter::<Option<i64>>(name)?;
    Ok(value.map_or(default, |v| v as f64))
}

fn sample_from_lowstate(
    message: &r2r::unitree_hg::msg::LowState,
    config: &Config,
    t: f64,
    adapter: &mut SensorAdapter,
) -> Result<SensorSample, SampleFault> {
    let gyro = three(&message.imu_state.gyroscope)?;
    let accel = three(&message.imu_state.accelerometer)?;
    let quaternion: Vec<_> = message
        .imu_state
        .quaternion
        .iter()
        .map(|v| *v as f64)
        .collect();
    if quaternion.len() != 4
        || message.motor_state.len() <= *config.joint_index.iter().max().unwrap()
    {
        return Err(SampleFault::NonFinite);
    }
    let q = std::array::from_fn(|i| message.motor_state[config.joint_index[i]].q as f64);
    let dq = std::array::from_fn(|i| message.motor_state[config.joint_index[i]].dq as f64);
    // LowState carries a single device tick. Independent sensor streams must be aligned by their driver first.
    adapter.sample(t, gyro, accel, q, dq, quaternion.try_into().unwrap(), t, t)
}
fn three(values: &[f32]) -> Result<[f64; 3], SampleFault> {
    if values.len() != 3 {
        return Err(SampleFault::NonFinite);
    }
    Ok([values[0] as f64, values[1] as f64, values[2] as f64])
}
fn odometry_message(
    config: &Config,
    stamp: &builtin_interfaces::msg::Time,
    result: &legged_neural_odometry::OdometryResult,
) -> nav_msgs::msg::Odometry {
    let (pose_cov, twist_cov) = ros_covariance(&result.pose_cov, &result.velocity_cov);
    let half = result.pose[2] * 0.5;
    nav_msgs::msg::Odometry {
        header: r2r::std_msgs::msg::Header {
            stamp: stamp.clone(),
            frame_id: config.odom_frame.clone(),
        },
        child_frame_id: config.base_frame.clone(),
        pose: r2r::geometry_msgs::msg::PoseWithCovariance {
            pose: r2r::geometry_msgs::msg::Pose {
                position: r2r::geometry_msgs::msg::Point {
                    x: result.pose[0],
                    y: result.pose[1],
                    z: 0.0,
                },
                orientation: r2r::geometry_msgs::msg::Quaternion {
                    x: 0.0,
                    y: 0.0,
                    z: half.sin(),
                    w: half.cos(),
                },
            },
            covariance: pose_cov.to_vec(),
        },
        twist: r2r::geometry_msgs::msg::TwistWithCovariance {
            twist: r2r::geometry_msgs::msg::Twist {
                linear: r2r::geometry_msgs::msg::Vector3 {
                    x: result.velocity[0],
                    y: result.velocity[1],
                    z: 0.0,
                },
                angular: r2r::geometry_msgs::msg::Vector3 {
                    x: 0.0,
                    y: 0.0,
                    z: result.gyro_z,
                },
            },
            covariance: twist_cov.to_vec(),
        },
    }
}
