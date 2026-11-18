"""Deterministic, episode-level residual sensor faults for sim-to-real training."""
from collections import deque
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation


def sensor_config(rng, nominal=False):
    if nominal:
        return {'mount_rpy_deg':[0.]*3,'gravity_rpy_deg':[0.]*3,'gyro_scale':[1.]*3,
                'accel_scale':[1.]*3,'joint_scale':[1.]*8,'joint_zero':[0.]*8,
                'imu_delay_steps':0,'joint_delay_steps':0,'vibration_std':0.,
                'vibration_tau_s':.02,'dropout_probability':0.,'spike_probability':0.}
    return {'mount_rpy_deg':rng.uniform(-2.,2.,3).tolist(),
            'gravity_rpy_deg':np.r_[rng.uniform(-.75,.75,2),0.].tolist(),
            'gyro_scale':rng.uniform(.98,1.02,3).tolist(),
            'accel_scale':rng.uniform(.98,1.02,3).tolist(),
            'joint_scale':rng.uniform(.99,1.01,8).tolist(),
            'joint_zero':rng.uniform(-.02,.02,8).tolist(),
            'imu_delay_steps':int(rng.integers(0,11)),
            'joint_delay_steps':int(rng.integers(0,11)),
            'vibration_std':float(rng.uniform(.02,.2)),
            'vibration_tau_s':float(rng.uniform(.008,.04)),
            'dropout_probability':float(rng.uniform(0.,.015)),
            'spike_probability':float(rng.uniform(0.,.001))}


class SensorRandomizer:
    """Residual faults after nominal extrinsic calibration, not plant feedback.

    Sensor delays are deliberately independent. The returned timestamp is the
    common acquisition clock while values can have residual uncompensated lag.
    Dropped packets return None; the fixed-rate builder bridges those gaps.
    """
    def __init__(self, config, seed):
        self.config=config
        self.rng=np.random.default_rng(seed)
        self.rotation=Rotation.from_euler('xyz',config['mount_rpy_deg'],degrees=True).as_matrix()
        self.gravity_rotation=Rotation.from_euler('xyz',config['gravity_rpy_deg'],degrees=True).as_matrix()
        self.imu=deque(maxlen=config['imu_delay_steps']+1)
        self.joints=deque(maxlen=config['joint_delay_steps']+1)
        self.vibration=np.zeros(3)
        self.last_t=None
        self.last_emitted=None

    def update(self,sample):
        c=self.config
        dt=.002 if self.last_t is None else sample.t-self.last_t
        self.last_t=sample.t
        decay=np.exp(-dt/c['vibration_tau_s'])
        self.vibration=decay*self.vibration+np.sqrt(1.-decay**2)*c['vibration_std']*self.rng.normal(size=3)
        gyro=(np.asarray(sample.gyro)@self.rotation)*c['gyro_scale']
        accel=(np.asarray(sample.accel)@self.rotation)*c['accel_scale']+self.vibration
        if sample.t>1. and self.rng.random()<c['spike_probability']:
            accel+=self.rng.normal(0.,3.,3)
        self.imu.append((gyro,accel))
        self.joints.append(((np.asarray(sample.q)+c['joint_zero'])*c['joint_scale'],
                            np.asarray(sample.dq)*c['joint_scale']))
        # Keep calibration continuous and cap missing intervals below 20 ms.
        if (sample.t>1. and self.last_emitted is not None and sample.t-self.last_emitted<.018
                and self.rng.random()<c['dropout_probability']):
            return None
        self.last_emitted=sample.t
        gyro,accel=self.imu[0];q,dq=self.joints[0]
        return replace(sample,gyro=gyro.copy(),accel=accel.copy(),q=q.copy(),dq=dq.copy())

    def transform_frame(self,features):
        features=features.copy()
        features[6:9]=features[6:9]@self.gravity_rotation
        return features
