"""Sensor-only attitude, calibration and feature construction. No simulator import."""
from dataclasses import dataclass
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class SensorSample:
    t: float
    gyro: np.ndarray
    accel: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    # Hardware: Unitree IMU rpy[2], transformed to the pelvis frame, in radians.
    # This is a separate heading input; it is not a neural-network feature.
    imu_yaw: float | None = None
    imu_yaw_t: float | None = None


@dataclass
class FeatureFrame:
    t: float
    features: np.ndarray
    imu_yaw: float | None
    ready: bool

class Attitude:
    """Complementary attitude with stationary gyro calibration; no truth argument."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.R = np.eye(3)
        self.bias = None
        self.t = None
        self.calibration = deque()
        self.calibration_start = None
        self.last_calibration_t = None
        self.accel_lp = None
        self.ready = False
        self.yaw = 0.

    def update(self, sample):
        g, a = np.asarray(sample.gyro), np.asarray(sample.accel)
        if not np.isfinite(np.r_[g, a, sample.q, sample.dq, sample.t]).all():
            raise ValueError('non-finite sensor sample')
        dt = 0. if self.t is None else sample.t - self.t
        if dt < 0 or dt > .1:
            raise ValueError('sensor timestamps must increase with gaps <= 100 ms')
        if self.t is not None and dt == 0:
            raise ValueError('duplicate sensor timestamp')
        self.t = float(sample.t)
        if self.bias is None:
            quiet = np.linalg.norm(g) < .2 and abs(np.linalg.norm(a)-9.81) < 1.
            if not quiet:
                self.calibration.clear()
                self.calibration_start = None
                return np.array([0., 0., -1.])
            if self.calibration_start is None:
                self.calibration_start = sample.t
            self.calibration.append((sample.t, np.r_[g, a, sample.q]))
            while self.calibration and sample.t-self.calibration[0][0] > .9:
                self.calibration.popleft()
            if sample.t-self.calibration[0][0] >= .75 and len(self.calibration) >= 20:
                rows = np.array([r for _, r in self.calibration])
                spread = np.quantile(rows[:, 6:], .95, axis=0)-np.quantile(rows[:, 6:], .05, axis=0)
                if (np.max(rows[:, :3].std(0)) < .02 and np.max(rows[:, 3:6].std(0)) < .3
                        and np.max(spread) < .008 and np.linalg.norm(rows[:, :3].mean(0)) < .08):
                    self.bias = rows[:, :3].mean(0)
                    up = rows[:, 3:6].mean(0)
                    up /= np.linalg.norm(up)
                    # R maps measured body-up onto world-up, with arbitrary initial yaw.
                    self.R = Rotation.align_vectors([[0., 0., 1.]], [up])[0].as_matrix()
                    self.ready = True
            return self.R.T @ np.array([0., 0., -1.])
        omega = g - self.bias
        self.R = self.R @ Rotation.from_rotvec(omega * dt).as_matrix()
        self.accel_lp = a.copy() if self.accel_lp is None else self.accel_lp + dt/(.35+dt)*(a-self.accel_lp)
        # Downweight dynamic acceleration rather than interpreting it as tilt.
        confidence = np.clip(1.-abs(np.linalg.norm(self.accel_lp)-9.81)/1.5, 0., 1.)
        measured_up = self.accel_lp / max(np.linalg.norm(self.accel_lp), 1e-9)
        predicted_up = self.R.T @ np.array([0., 0., 1.])
        correction = .35 * confidence * np.cross(measured_up, predicted_up)
        self.R = self.R @ Rotation.from_rotvec(correction * dt).as_matrix()
        self.yaw = float(np.arctan2(self.R[1, 0], self.R[0, 0]))
        return self.R.T @ np.array([0., 0., -1.])

class FeatureBuilder:
    """Time-weighted IMU on a fixed 20 ms device-time grid.

    New consumers drain ``push_frames`` to preserve all frames across packet
    gaps. ``push`` returns the newest feature as a compatibility wrapper.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.attitude = Attitude()
        self.last_frame_t = None
        self.previous = None
        self.frame_origin = None
        self.frame_index = 1
        self.integral = np.zeros(6)

    def push(self, sample):
        frames = self.push_frames(sample)
        return frames[-1].features if frames else None

    def push_frames(self, sample):
        if np.shape(sample.q) != (8,) or np.shape(sample.dq) != (8,):
            raise ValueError('expected eight named hip/knee positions and velocities')
        if np.shape(sample.gyro) != (3,) or np.shape(sample.accel) != (3,):
            raise ValueError('expected three-axis gyro and specific force')
        gravity = self.attitude.update(sample)
        current = (sample, gravity.copy(), self.attitude.ready)
        if self.previous is None:
            self.previous = current
            self.frame_origin = float(sample.t)
            return []
        previous, previous_gravity, previous_ready = self.previous
        start = float(previous.t)
        span = float(sample.t-previous.t)
        raw0, raw1 = np.r_[previous.gyro, previous.accel], np.r_[sample.gyro, sample.accel]
        frames = []
        while start < sample.t-1e-12:
            boundary = self.frame_origin+self.frame_index*.02
            stop = min(float(sample.t), boundary)
            a, b = (start-previous.t)/span, (stop-previous.t)/span
            self.integral += .5*((raw0+a*(raw1-raw0))+(raw0+b*(raw1-raw0)))*(stop-start)
            if stop >= boundary-1e-10:
                g = previous_gravity+b*(gravity-previous_gravity)
                g /= max(np.linalg.norm(g), 1e-9)
                q = np.asarray(previous.q)+b*(np.asarray(sample.q)-previous.q)
                dq = np.asarray(previous.dq)+b*(np.asarray(sample.dq)-previous.dq)
                yaw = None
                if previous.imu_yaw is not None and sample.imu_yaw is not None:
                    diff = np.arctan2(np.sin(sample.imu_yaw-previous.imu_yaw), np.cos(sample.imu_yaw-previous.imu_yaw))
                    yaw = float(previous.imu_yaw+b*diff)
                features = np.r_[self.integral/.02, g, q, dq].astype(np.float32)
                frames.append(FeatureFrame(boundary, features, yaw,
                                           bool(self.attitude.ready if b >= 1.-1e-9 else previous_ready)))
                self.integral[:] = 0.
                self.last_frame_t = boundary
                self.frame_index += 1
            start = stop
        self.previous = current
        return frames
