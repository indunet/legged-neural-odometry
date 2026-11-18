//! Unwrap device ticks; anchor ROS header time once instead of feeding arrival jitter to features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockError {
    Duplicate,
    Discontinuity,
}
pub struct DeviceClock {
    period: f64,
    last: Option<u32>,
    elapsed: f64,
    ros_origin: f64,
}
impl DeviceClock {
    pub fn new(period: f64) -> Result<Self, String> {
        if !period.is_finite() || period <= 0.0 || period > 0.1 {
            return Err("tick_period_s must be positive and <= 0.1".into());
        }
        Ok(Self {
            period,
            last: None,
            elapsed: 0.0,
            ros_origin: 0.0,
        })
    }
    pub fn reset(&mut self) {
        self.last = None;
        self.elapsed = 0.0;
    }
    pub fn update(&mut self, tick: u32, arrival: f64) -> Result<f64, ClockError> {
        if !arrival.is_finite() {
            return Err(ClockError::Discontinuity);
        }
        match self.last {
            None => {
                self.ros_origin = arrival;
                self.elapsed = 0.0;
            }
            Some(previous) => {
                let delta = tick.wrapping_sub(previous);
                if delta == 0 {
                    return Err(ClockError::Duplicate);
                }
                let dt = delta as f64 * self.period;
                if dt > 0.1 {
                    return Err(ClockError::Discontinuity);
                }
                self.elapsed += dt;
            }
        }
        self.last = Some(tick);
        Ok(self.elapsed)
    }
    pub fn ros_time(&self, frame_t: f64) -> f64 {
        self.ros_origin + frame_t
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jitter_wrap_duplicate_and_gap() {
        let mut clock = DeviceClock::new(0.001).unwrap();
        assert_eq!(clock.update(u32::MAX - 1, 100.0), Ok(0.0));
        assert_eq!(clock.update(0, 100.1), Ok(0.002));
        assert_eq!(clock.update(0, 100.11), Err(ClockError::Duplicate));
        assert_eq!(clock.update(200, 100.12), Err(ClockError::Discontinuity));
        assert_eq!(clock.update(2, 100.13), Ok(0.004));
        assert!((clock.ros_time(0.004) - 100.004).abs() < 1e-10);
    }
}
