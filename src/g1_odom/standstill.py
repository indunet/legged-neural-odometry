"""Sensor-only standstill evidence with robust windows and fast motion release."""
from collections import deque
import numpy as np

WINDOW = 25
FRAME_RATE = 50.


class StandstillDetector:
    """Combine encoder displacement with robust dq/IMU statistics.

    Entry requires a quiet window plus dwell. Exit uses looser window thresholds
    and releases immediately on encoder motion. Zero-velocity evidence does not
    depend on the predicted speed. Defaults need hardware-specific validation.
    """
    def __init__(self, window=WINDOW, dq_max=.12, gyro_max=.06, accel_std_max=.18,
                 tau=.15, dwell_s=.3, q_span_max=.008, q_step_max=.003):
        self.window, self.tau, self.dwell_s = window, tau, dwell_s
        self.dq_max, self.gyro_max, self.accel_std_max = dq_max, gyro_max, accel_std_max
        self.q_span_max, self.q_step_max = q_span_max, q_step_max
        self.reset()

    def reset(self):
        self._history = deque(maxlen=self.window)
        self.value = 0.
        self.quiet_seconds = 0.
        self.active = False
        self.diagnostics = {'reason': 'warming_up'}

    def update(self, frame):
        frame = np.asarray(frame, dtype=float)
        previous = self._history[-1] if self._history else None
        self._history.append(frame.copy())
        step = 0. if previous is None else float(np.max(np.abs(frame[9:17]-previous[9:17])))
        # A dq or accelerometer spike alone does not establish actual movement.
        coherent = (previous is not None and np.any(
            (np.abs(frame[9:17]-previous[9:17])>self.q_step_max) & (np.abs(frame[17:25])>self.dq_max)))
        moving = step > 2*self.q_step_max or coherent or np.linalg.norm(frame[:3]) > .16
        if len(self._history) < self.window:
            self.diagnostics = {'reason': 'warming_up', 'q_step': step}
            return self.value
        rows = np.asarray(self._history)
        q_span = float(np.max(np.quantile(rows[:, 9:17], .95, axis=0)-np.quantile(rows[:, 9:17], .05, axis=0)))
        dq = float(np.quantile(np.abs(rows[:, 17:25]), .9))
        gyro = float(np.quantile(np.linalg.norm(rows[:, :3], axis=1), .9))
        norms = np.linalg.norm(rows[:, 3:6], axis=1)
        accel = float(1.4826*np.median(np.abs(norms-np.median(norms))))
        factor = 1.5 if self.active else 1.
        quiet = (not moving and q_span < factor*self.q_span_max and dq < factor*self.dq_max
                 and gyro < factor*self.gyro_max and accel < factor*self.accel_std_max)
        if quiet:
            self.quiet_seconds += 1./FRAME_RATE
            if self.quiet_seconds >= self.dwell_s:
                self.active = True
                self.value += -np.expm1(-1./FRAME_RATE/self.tau)*(1.-self.value)
        else:
            self.quiet_seconds = 0.
            self.value = 0.
            self.active = False
        self.diagnostics = {'reason': 'stationary' if self.active else 'qualifying' if quiet else 'motion',
                            'q_span': q_span, 'q_step': step, 'dq_p90': dq,
                            'gyro_p90': gyro, 'accel_mad_std': accel}
        return self.value

    def gate(self, vx, vy, s=None):
        degree = self.value if s is None else np.asarray(s)
        keep = 1.-np.clip(degree, 0., 1.)
        return vx*keep, vy*keep

    def gate_velocity(self, velocity, s=None):
        velocity = np.asarray(velocity, dtype=float)
        if velocity.ndim < 1 or velocity.shape[-1] not in (2, 3):
            raise ValueError('expected (..., 2) or (..., 3) translational velocity')
        degree = self.value if s is None else np.asarray(s)
        return velocity*np.expand_dims(1.-np.clip(degree, 0., 1.), -1)

    def episode(self, features):
        self.reset()
        return np.array([self.update(f) for f in features])
