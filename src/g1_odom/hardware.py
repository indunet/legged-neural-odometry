"""Explicit G1 SDK sensor contract; no SDK or simulator dependency."""
import numpy as np
from scipy.spatial.transform import Rotation

from .sensors import SensorSample

G1_HIP_KNEE_IDS = (0, 1, 2, 3, 6, 7, 8, 9)
PELVIS_IMU_POSITION = (.04525, 0., -.08339)


class G1SensorAdapter:
    """Map absolute SDK angles and a rigid pelvis IMU to model coordinates.

    Device timestamps must share one monotonic clock. Asynchronous packets are
    rejected beyond ``max_skew_s``; rewriting arrival times is not alignment.
    R_pelvis_sensor rotates sensor vectors into pelvis axes. Moving torso IMUs
    require waist kinematics and are deliberately not accepted as rigid sensors.
    """
    def __init__(self, target_position=PELVIS_IMU_POSITION, imu_position=PELVIS_IMU_POSITION,
                 rotation_pelvis_sensor=None, joint_zero=None, joint_scale=None,
                 max_skew_s=.004, angle_convention='absolute', imu_frame='pelvis'):
        if angle_convention != 'absolute':
            raise ValueError('supply absolute joint angles in rad; do not subtract policy default positions')
        if imu_frame != 'pelvis':
            raise ValueError('torso IMU requires dynamic waist kinematics before the pelvis adapter')
        self.rotation=np.eye(3) if rotation_pelvis_sensor is None else np.asarray(rotation_pelvis_sensor,float)
        if self.rotation.shape!=(3,3) or not np.allclose(self.rotation.T@self.rotation,np.eye(3),atol=1e-6) or np.linalg.det(self.rotation)<.999:
            raise ValueError('rotation_pelvis_sensor must be a proper rotation')
        self.offset=np.asarray(imu_position,float)-np.asarray(target_position,float)
        self.zero=np.zeros(8) if joint_zero is None else np.asarray(joint_zero,float)
        self.scale=np.ones(8) if joint_scale is None else np.asarray(joint_scale,float)
        if self.offset.shape!=(3,) or self.zero.shape!=(8,) or self.scale.shape!=(8,):
            raise ValueError('expected 3-D IMU positions and eight joint calibration values')
        if not np.isfinite(np.r_[self.offset,self.zero,self.scale]).all() or np.any(self.scale<=0):
            raise ValueError('invalid sensor calibration')
        self.max_skew_s=float(max_skew_s)
        if not np.isfinite(self.max_skew_s) or self.max_skew_s<0:raise ValueError('max_skew_s must be finite and nonnegative')
        self.reset()

    def reset(self):
        self.last_t=None
        self.last_gyro=None

    def sample(self, t, gyro, accel, motor_q, motor_dq, orientation_wxyz, *, imu_t=None, joint_t=None):
        t=float(t);imu_t=t if imu_t is None else float(imu_t);joint_t=t if joint_t is None else float(joint_t)
        if (not np.isfinite([t,imu_t,joint_t]).all() or imu_t>t+1e-9 or joint_t>t+1e-9
                or t-imu_t>self.max_skew_s or t-joint_t>self.max_skew_s):
            raise ValueError('IMU/encoder device timestamps are not aligned')
        if self.last_t is not None and t<=self.last_t:
            raise ValueError('device timestamps must increase')
        q,dq=np.asarray(motor_q,float),np.asarray(motor_dq,float)
        quaternion=np.asarray(orientation_wxyz,float)
        gyro,accel=np.asarray(gyro,float),np.asarray(accel,float)
        if q.ndim!=1 or dq.shape!=q.shape or len(q)<10 or quaternion.shape!=(4,) or gyro.shape!=(3,) or accel.shape!=(3,):
            raise ValueError('invalid SDK sensor shapes')
        if not np.isfinite(np.r_[q,dq,quaternion,gyro,accel]).all() or np.linalg.norm(quaternion)<1e-8:
            raise ValueError('nonfinite sensor data or zero quaternion')
        omega=self.rotation@gyro
        force=self.rotation@accel
        # f_sensor = f_target + alpha x r + omega x (omega x r).
        alpha=np.zeros(3) if self.last_t is None else (omega-self.last_gyro)/(t-self.last_t)
        force-=np.cross(alpha,self.offset)+np.cross(omega,np.cross(omega,self.offset))
        sensor_world=Rotation.from_quat(quaternion[[1,2,3,0]]).as_matrix()
        pelvis_world=sensor_world@self.rotation.T
        yaw=float(np.arctan2(pelvis_world[1,0],pelvis_world[0,0]))
        ids=list(G1_HIP_KNEE_IDS)
        angles=(q[ids]-self.zero)*self.scale
        velocities=dq[ids]*self.scale
        if np.any(np.abs(angles)>4*np.pi):
            raise ValueError('joint angles must be radians in the absolute encoder convention')
        self.last_t=t;self.last_gyro=omega.copy()
        return SensorSample(t,omega,force,angles,velocities,yaw,imu_t)

    def from_low_state(self, state, t, **timestamps):
        imu=state.imu_state
        return self.sample(t,imu.gyroscope,imu.accelerometer,
                           [m.q for m in state.motor_state],[m.dq for m in state.motor_state],
                           imu.quaternion,**timestamps)
