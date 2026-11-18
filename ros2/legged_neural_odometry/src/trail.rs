//! Rolling horizontal trail of the estimated pose, served to the web view.
//!
//! The trail keeps one run only: an estimator reset clears it and bumps `epoch`.
//! Points are thinned (a new one only after the robot moved or turned), trimmed
//! by path length and by age, and hard-capped so memory cannot grow without bound.
//! Heading-frame velocity is sampled separately at about 10 Hz, because a
//! stationary robot would otherwise leave the speed chart blank. Times are
//! integer milliseconds so a client can resume with `since=<cursor>` without
//! float round-trip trouble.

use std::collections::VecDeque;

use serde_json::{json, Value};

use crate::uncertainty::Quality;

const MIN_STEP_M: f64 = 0.02;
const MIN_STEP_YAW: f64 = 2.0 * std::f64::consts::PI / 180.0;
const MAX_POINTS: usize = 20_000;
const SPEED_DT_MS: i64 = 100;
const MAX_SPEEDS: usize = 20_000;

#[derive(Clone, Copy, Debug)]
struct Point {
    x: f64,
    y: f64,
    yaw: f64,
    t_ms: i64,
    quality: u8,
    /// Path length since the run started, in metres.
    s: f64,
}

#[derive(Clone, Copy, Debug)]
struct Speed {
    t_ms: i64,
    vx: f64,
    vy: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Query {
    pub since: Option<i64>,
    pub epoch: Option<u64>,
    pub length_m: Option<f64>,
    pub duration_s: Option<f64>,
}

impl Query {
    /// Parse `since=&epoch=&length_m=&duration_s=`; unknown or malformed keys are ignored.
    pub fn parse(query: &str) -> Self {
        let mut out = Self::default();
        for pair in query.split('&') {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            let number = || value.parse::<f64>().ok().filter(|v| v.is_finite());
            match key {
                "since" => out.since = value.parse().ok(),
                "epoch" => out.epoch = value.parse().ok(),
                "length_m" => out.length_m = number(),
                "duration_s" => out.duration_s = number(),
                _ => {}
            }
        }
        out
    }
}

pub struct Trail {
    length_m: f64,
    duration_s: f64,
    epoch: u64,
    points: VecDeque<Point>,
    speeds: VecDeque<Speed>,
    ready: bool,
    pose: [f64; 3],
    velocity: [f64; 2],
    quality: Quality,
    total: f64,
    last_xy: Option<[f64; 2]>,
}

impl Trail {
    /// `length_m` / `duration_s` of 0 (or less) mean "no limit on that axis".
    pub fn new(length_m: f64, duration_s: f64) -> Self {
        Self {
            length_m: length_m.max(0.0),
            duration_s: duration_s.max(0.0),
            epoch: 0,
            points: VecDeque::new(),
            speeds: VecDeque::new(),
            ready: false,
            pose: [0.0; 3],
            velocity: [0.0; 2],
            quality: Quality::Ok,
            total: 0.0,
            last_xy: None,
        }
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Forget the current run. The next query sees a new epoch and an empty trail.
    pub fn clear(&mut self) {
        self.points.clear();
        self.speeds.clear();
        self.ready = false;
        self.epoch += 1;
        self.pose = [0.0; 3];
        self.velocity = [0.0; 2];
        self.quality = Quality::Ok;
        self.total = 0.0;
        self.last_xy = None;
    }

    /// Drop the drawn path and speed history. The live pose and velocity stay,
    /// so this does not restart the estimator; distance walked starts over.
    pub fn reset_trail(&mut self) {
        self.points.clear();
        self.speeds.clear();
        self.epoch += 1;
        self.total = 0.0;
        self.last_xy = None;
    }

    pub fn push(&mut self, t_ms: i64, pose: [f64; 3], velocity: [f64; 2], quality: Quality) {
        if pose.iter().chain(velocity.iter()).any(|v| !v.is_finite()) {
            return;
        }
        if let Some(last) = self.last_xy {
            self.total += (pose[0] - last[0]).hypot(pose[1] - last[1]);
        }
        self.last_xy = Some([pose[0], pose[1]]);
        self.ready = true;
        self.pose = pose;
        self.velocity = velocity;
        self.quality = quality;

        let record = match self.points.back() {
            None => true,
            Some(last) => {
                t_ms > last.t_ms
                    && ((pose[0] - last.x).hypot(pose[1] - last.y) >= MIN_STEP_M
                        || wrap(pose[2] - last.yaw).abs() >= MIN_STEP_YAW)
            }
        };
        if record {
            self.points.push_back(Point {
                x: pose[0],
                y: pose[1],
                yaw: pose[2],
                t_ms,
                quality: quality_code(quality),
                s: self.total,
            });
            self.trim();
        }

        let record_speed = match self.speeds.back() {
            None => true,
            Some(last) => t_ms >= last.t_ms.saturating_add(SPEED_DT_MS),
        };
        if record_speed {
            self.speeds.push_back(Speed {
                t_ms,
                vx: velocity[0],
                vy: velocity[1],
            });
            self.trim_speeds();
        }
    }

    fn trim(&mut self) {
        let Some(last) = self.points.back().copied() else {
            return;
        };
        while self.points.len() > 1 {
            let first = self.points[0];
            if self.points.len() > MAX_POINTS
                || outside(first, last, self.length_m, self.duration_s)
            {
                self.points.pop_front();
            } else {
                break;
            }
        }
    }

    fn trim_speeds(&mut self) {
        let Some(last) = self.speeds.back().copied() else {
            return;
        };
        while self.speeds.len() > 1 {
            let first = self.speeds[0];
            if self.speeds.len() > MAX_SPEEDS || speed_outside(first, last, self.duration_s) {
                self.speeds.pop_front();
            } else {
                break;
            }
        }
    }

    /// A request may narrow the window but never widen it past what the node keeps.
    fn effective(node: f64, requested: Option<f64>) -> f64 {
        match requested {
            Some(r) if r > 0.0 => {
                if node > 0.0 {
                    r.min(node)
                } else {
                    r
                }
            }
            _ => node,
        }
    }

    pub fn query(&self, query: &Query) -> Value {
        let length_m = Self::effective(self.length_m, query.length_m);
        let duration_s = Self::effective(self.duration_s, query.duration_s);

        let mut start = self.points.len().saturating_sub(1);
        if let Some(last) = self.points.back() {
            while start > 0 && !outside(self.points[start - 1], *last, length_m, duration_s) {
                start -= 1;
            }
        }

        let incremental = query.epoch == Some(self.epoch);
        let since = if incremental { query.since } else { None };
        let points: Vec<Value> = self
            .points
            .iter()
            .skip(start)
            .filter(|p| since.map_or(true, |s| p.t_ms > s))
            .map(|p| json!([r4(p.x), r4(p.y), r4(p.yaw), p.t_ms, p.quality, r4(p.s)]))
            .collect();

        let mut speed_start = self.speeds.len().saturating_sub(1);
        if let Some(last) = self.speeds.back() {
            while speed_start > 0 && !speed_outside(self.speeds[speed_start - 1], *last, duration_s)
            {
                speed_start -= 1;
            }
        }
        let speeds: Vec<Value> = self
            .speeds
            .iter()
            .skip(speed_start)
            .filter(|sample| since.map_or(true, |s| sample.t_ms > s))
            .map(|sample| json!([sample.t_ms, r4(sample.vx), r4(sample.vy)]))
            .collect();
        let cursor = match (self.points.back(), self.speeds.back()) {
            (Some(point), Some(sample)) => point.t_ms.max(sample.t_ms),
            (Some(point), None) => point.t_ms,
            (None, Some(sample)) => sample.t_ms,
            (None, None) => 0,
        };

        json!({
            "ready": self.ready,
            "epoch": self.epoch,
            "full": since.is_none(),
            "cursor": cursor,
            "oldest_t": self.points.get(start).map(|p| p.t_ms),
            "oldest_speed_t": self.speeds.get(speed_start).map(|sample| sample.t_ms),
            "quality": self.quality.as_str(),
            "pose": [r4(self.pose[0]), r4(self.pose[1]), r4(self.pose[2])],
            "velocity": [r4(self.velocity[0]), r4(self.velocity[1])],
            "path_length": r4(self.total),
            "length_m": length_m,
            "duration_s": duration_s,
            "points": points,
            "speeds": speeds,
        })
    }
}

fn outside(older: Point, newest: Point, length_m: f64, duration_s: f64) -> bool {
    (length_m > 0.0 && newest.s - older.s > length_m)
        || (duration_s > 0.0 && (newest.t_ms - older.t_ms) as f64 > duration_s * 1000.0)
}

fn speed_outside(older: Speed, newest: Speed, duration_s: f64) -> bool {
    duration_s > 0.0 && (newest.t_ms - older.t_ms) as f64 > duration_s * 1000.0
}

fn quality_code(quality: Quality) -> u8 {
    match quality {
        Quality::Ok => 0,
        Quality::Warn => 1,
        Quality::Alarm => 2,
    }
}

fn wrap(angle: f64) -> f64 {
    let tau = 2.0 * std::f64::consts::PI;
    let a = angle.rem_euclid(tau);
    if a > std::f64::consts::PI {
        a - tau
    } else {
        a
    }
}

fn r4(value: f64) -> f64 {
    (value * 1e4).round() / 1e4
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walk(trail: &mut Trail, steps: usize, step_m: f64, dt_ms: i64) {
        let (mut t, mut x) = (
            trail.points.back().map_or(0, |p| p.t_ms),
            trail.pose[0],
        );
        for _ in 0..steps {
            t += dt_ms;
            x += step_m;
            trail.push(t, [x, 0.0, 0.0], [0.5, 0.0], Quality::Ok);
        }
    }

    fn ts(value: &Value) -> Vec<i64> {
        value["points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p[3].as_i64().unwrap())
            .collect()
    }

    #[test]
    fn records_only_when_moving_or_turning() {
        let mut trail = Trail::new(0.0, 0.0);
        for i in 0..50 {
            trail.push(i * 20, [0.0, 0.0, 0.0], [0.0, 0.0], Quality::Ok);
        }
        assert_eq!(trail.len(), 1);
        trail.push(2000, [0.01, 0.0, 0.0], [0.0; 2], Quality::Ok);
        assert_eq!(trail.len(), 1);
        trail.push(2020, [0.03, 0.0, 0.0], [0.0; 2], Quality::Ok);
        assert_eq!(trail.len(), 2);
        trail.push(2040, [0.03, 0.0, 0.1], [0.0; 2], Quality::Ok);
        assert_eq!(trail.len(), 3);
        // The current pose still follows samples that were not recorded.
        trail.push(2060, [0.031, 0.0, 0.1], [0.0; 2], Quality::Ok);
        assert_eq!(trail.len(), 3);
        assert_eq!(trail.query(&Query::default())["pose"][0], 0.031);
    }

    #[test]
    fn yaw_wraps_when_thinning() {
        let mut trail = Trail::new(0.0, 0.0);
        let pi = std::f64::consts::PI;
        trail.push(0, [0.0, 0.0, pi - 0.001], [0.0; 2], Quality::Ok);
        trail.push(20, [0.0, 0.0, -pi + 0.001], [0.0; 2], Quality::Ok);
        assert_eq!(trail.len(), 1);
    }

    #[test]
    fn trims_by_length() {
        let mut trail = Trail::new(2.0, 0.0);
        walk(&mut trail, 200, 0.05, 20); // 10 m
        let q = trail.query(&Query::default());
        let points = q["points"].as_array().unwrap();
        let first = points.first().unwrap()[5].as_f64().unwrap();
        let last = points.last().unwrap()[5].as_f64().unwrap();
        assert!(last - first <= 2.0 + 1e-9, "span {}", last - first);
        assert!(last - first > 1.8, "span {}", last - first);
        // Path length counts from the first sample, so 200 samples span 199 steps.
        let total = q["path_length"].as_f64().unwrap();
        assert!((total - 9.95).abs() < 1e-3, "total {total}");
    }

    #[test]
    fn trims_by_duration() {
        let mut trail = Trail::new(0.0, 1.0);
        walk(&mut trail, 200, 0.05, 20); // 4 s
        let t = ts(&trail.query(&Query::default()));
        assert!(t.last().unwrap() - t.first().unwrap() <= 1000);
        assert!(t.last().unwrap() - t.first().unwrap() >= 960);
    }

    #[test]
    fn duration_is_measured_from_the_newest_point_not_the_wall_clock() {
        let mut trail = Trail::new(0.0, 1.0);
        walk(&mut trail, 20, 0.05, 20);
        // Standing still for a long time must not erase the trail.
        trail.push(600_000, [1.0, 0.0, 0.0], [0.0; 2], Quality::Ok);
        assert!(trail.len() >= 2);
    }

    #[test]
    fn hard_cap_bounds_memory() {
        let mut trail = Trail::new(0.0, 0.0);
        walk(&mut trail, MAX_POINTS + 500, 0.03, 20);
        assert_eq!(trail.len(), MAX_POINTS);
    }

    #[test]
    fn since_returns_only_new_points() {
        let mut trail = Trail::new(0.0, 0.0);
        walk(&mut trail, 10, 0.05, 20);
        let full = trail.query(&Query::default());
        assert_eq!(full["full"], true);
        let cursor = full["cursor"].as_i64().unwrap();
        let epoch = full["epoch"].as_u64().unwrap();

        let again = trail.query(&Query {
            since: Some(cursor),
            epoch: Some(epoch),
            ..Query::default()
        });
        assert_eq!(again["full"], false);
        assert!(again["points"].as_array().unwrap().is_empty());
        assert_eq!(again["ready"], true);

        walk(&mut trail, 3, 0.05, 20);
        let next = trail.query(&Query {
            since: Some(cursor),
            epoch: Some(epoch),
            ..Query::default()
        });
        let t = ts(&next);
        assert_eq!(t.len(), 3);
        assert!(t.iter().all(|t| *t > cursor));
        assert!(next["oldest_t"].as_i64().unwrap() <= cursor);
    }

    #[test]
    fn since_with_a_stale_epoch_returns_everything() {
        let mut trail = Trail::new(0.0, 0.0);
        walk(&mut trail, 10, 0.05, 20);
        let n = trail.len();
        let q = trail.query(&Query {
            since: Some(i64::MAX),
            epoch: Some(trail.epoch() + 7),
            ..Query::default()
        });
        assert_eq!(q["full"], true);
        assert_eq!(q["points"].as_array().unwrap().len(), n);
    }

    #[test]
    fn query_can_narrow_but_not_widen_the_window() {
        let mut trail = Trail::new(2.0, 0.0);
        walk(&mut trail, 200, 0.05, 20);
        let kept = trail.query(&Query::default())["points"].as_array().unwrap().len();

        let narrow = trail.query(&Query {
            length_m: Some(0.5),
            ..Query::default()
        });
        assert_eq!(narrow["length_m"], 0.5);
        let n = narrow["points"].as_array().unwrap().len();
        assert!(n < kept && n > 5, "{n} of {kept}");

        let wide = trail.query(&Query {
            length_m: Some(100.0),
            ..Query::default()
        });
        assert_eq!(wide["length_m"], 2.0);
        assert_eq!(wide["points"].as_array().unwrap().len(), kept);

        // Non-positive request falls back to the node limit.
        let zero = trail.query(&Query {
            length_m: Some(0.0),
            ..Query::default()
        });
        assert_eq!(zero["length_m"], 2.0);
    }

    #[test]
    fn clear_starts_a_new_epoch() {
        let mut trail = Trail::new(0.0, 0.0);
        walk(&mut trail, 10, 0.05, 20);
        let old = trail.epoch();
        trail.clear();
        assert_eq!(trail.epoch(), old + 1);
        assert!(trail.is_empty());
        let q = trail.query(&Query::default());
        assert_eq!(q["ready"], false);
        assert_eq!(q["path_length"], 0.0);
        assert!(q["oldest_t"].is_null());
        assert!(q["speeds"].as_array().unwrap().is_empty());
        assert!(q["oldest_speed_t"].is_null());
        // Path length restarts instead of continuing from the old run.
        trail.push(5000, [3.0, 3.0, 0.0], [0.0; 2], Quality::Ok);
        assert_eq!(trail.query(&Query::default())["path_length"], 0.0);
    }

    #[test]
    fn speed_is_sampled_while_standing_still() {
        let mut trail = Trail::new(0.0, 0.0);
        for i in 0..50 {
            trail.push(i * 20, [0.0, 0.0, 0.0], [0.1, -0.2], Quality::Ok);
        }
        assert_eq!(trail.len(), 1);
        let full = trail.query(&Query::default());
        let speeds = full["speeds"].as_array().unwrap();
        let times: Vec<i64> = speeds.iter().map(|s| s[0].as_i64().unwrap()).collect();
        assert_eq!(times, (0..10).map(|i| i * 100).collect::<Vec<_>>());
        assert_eq!(speeds[3][1], 0.1);
        assert_eq!(speeds[3][2], -0.2);
    }

    #[test]
    fn speed_trims_by_duration_and_hard_cap() {
        let mut trail = Trail::new(0.0, 1.0);
        for i in 0..50 {
            trail.push(i * 100, [0.0, 0.0, 0.0], [i as f64, 0.0], Quality::Ok);
        }
        let full = trail.query(&Query::default());
        let speeds = full["speeds"].as_array().unwrap();
        let first = speeds.first().unwrap()[0].as_i64().unwrap();
        let last = speeds.last().unwrap()[0].as_i64().unwrap();
        assert!(last - first <= 1000, "span {}", last - first);
        assert!(last - first >= 900, "span {}", last - first);

        let mut open = Trail::new(0.0, 0.0);
        for i in 0..(MAX_SPEEDS + 50) {
            open.push(i as i64 * SPEED_DT_MS, [0.0, 0.0, 0.0], [1.0, 0.0], Quality::Ok);
        }
        assert_eq!(open.speeds.len(), MAX_SPEEDS);
        assert_eq!(open.len(), 1);
    }

    #[test]
    fn speed_follows_since_and_a_narrower_duration() {
        let mut trail = Trail::new(0.0, 30.0);
        for i in 0..20 {
            trail.push(i * 100, [0.0, 0.0, 0.0], [0.3, 0.0], Quality::Ok);
        }
        let full = trail.query(&Query::default());
        assert_eq!(full["speeds"].as_array().unwrap().len(), 20);
        let cursor = full["cursor"].as_i64().unwrap();
        let epoch = full["epoch"].as_u64().unwrap();
        trail.push(2000, [0.0, 0.0, 0.0], [0.8, 0.1], Quality::Ok);
        trail.push(2050, [0.0, 0.0, 0.0], [0.9, 0.1], Quality::Ok);
        let next = trail.query(&Query {
            since: Some(cursor),
            epoch: Some(epoch),
            ..Query::default()
        });
        assert_eq!(next["full"], false);
        assert_eq!(next["speeds"].as_array().unwrap().len(), 1);
        assert_eq!(next["speeds"][0][0], 2000);
        assert_eq!(next["speeds"][0][1], 0.8);

        let narrow = trail.query(&Query {
            duration_s: Some(0.5),
            ..Query::default()
        });
        let span = {
            let rows = narrow["speeds"].as_array().unwrap();
            rows.last().unwrap()[0].as_i64().unwrap() - rows.first().unwrap()[0].as_i64().unwrap()
        };
        assert!(span <= 500, "span {span}");
        assert!(narrow["speeds"].as_array().unwrap().len() < 20);
    }

    #[test]
    fn reset_trail_keeps_the_live_pose() {
        let mut trail = Trail::new(0.0, 0.0);
        walk(&mut trail, 10, 0.05, 20);
        let before = trail.query(&Query::default());
        let old = trail.epoch();
        trail.reset_trail();
        let q = trail.query(&Query::default());
        assert_eq!(trail.epoch(), old + 1);
        assert!(trail.is_empty());
        assert!(q["points"].as_array().unwrap().is_empty());
        assert!(q["speeds"].as_array().unwrap().is_empty());
        assert_eq!(q["ready"], true);
        assert_eq!(q["pose"], before["pose"]);
        assert_eq!(q["velocity"], before["velocity"]);
        assert_eq!(q["path_length"], 0.0);
        trail.push(5000, [3.0, 3.0, 0.4], [0.2, 0.0], Quality::Ok);
        let again = trail.query(&Query::default());
        assert_eq!(again["path_length"], 0.0);
        assert_eq!(again["points"][0][5], 0.0);
        assert_eq!(again["speeds"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn non_finite_samples_are_ignored() {
        let mut trail = Trail::new(0.0, 0.0);
        trail.push(0, [f64::NAN, 0.0, 0.0], [0.0; 2], Quality::Ok);
        assert!(trail.is_empty());
        assert_eq!(trail.query(&Query::default())["ready"], false);
    }

    #[test]
    fn query_parse() {
        let q = Query::parse("since=120&epoch=3&length_m=20.5&duration_s=abc&x=1");
        assert_eq!(q.since, Some(120));
        assert_eq!(q.epoch, Some(3));
        assert_eq!(q.length_m, Some(20.5));
        assert_eq!(q.duration_s, None);
        assert!(Query::parse("").since.is_none());
    }
}
