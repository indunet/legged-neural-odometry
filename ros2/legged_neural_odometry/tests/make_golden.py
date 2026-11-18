"""Write a short SensorSample trace and the Python Odometry outputs."""
import json
import math
from pathlib import Path

import numpy as np

from scipy.spatial.transform import Rotation
from g1_odom.hardware import G1SensorAdapter
from g1_odom.runtime import Odometry
from g1_odom.sensors import SensorSample

HERE = Path(__file__).resolve().parent


def tilt():
    raw = np.array([0.35, -0.22, 9.7])
    return raw * (9.81 / np.linalg.norm(raw))


ACCEL_STILL = tilt()
PHASE = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7])


def make_sample(i):
    t = i * 0.002
    if t < 1.0:
        gyro = np.array([0.004, -0.003, 0.005])
        accel = ACCEL_STILL
        q = np.zeros(8)
        dq = np.zeros(8)
        yaw = 0.2
    else:
        gyro = np.array([0.02 * math.sin(2.0 * t), -0.015 * math.cos(1.7 * t), 0.12])
        accel = ACCEL_STILL + np.array([0.15 * math.sin(5.0 * t), 0.1 * math.cos(4.0 * t), 0.05 * math.sin(t)])
        q = 0.25 * np.sin(t * PHASE)
        dq = 0.5 * np.cos(t * PHASE)
        yaw = 0.2 + 0.12 * (t - 1.0)
    return SensorSample(t, gyro, accel, q, dq, imu_yaw=yaw, imu_yaw_t=t)


def dump(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_adapter_golden():
    cases=[]
    for target in ([0.,0.,0.],[.04525,0.,-.08339]):
        rotation=Rotation.from_euler('xyz',[.12,-.08,.2]).as_matrix()
        zero=np.linspace(-.01,.01,8);scale=np.linspace(.99,1.01,8)
        adapter=G1SensorAdapter(target_position=target,rotation_pelvis_sensor=rotation,joint_zero=zero,joint_scale=scale)
        rows=[]
        for i in range(80):
            t=i*.002
            gyro=np.array([.1*np.sin(t*2),.2*np.cos(t*2),.3+t*.1])
            accel=np.array([.2*np.sin(t*3),.1,9.81])
            q=np.linspace(-.1,.3,29)+t*.1;dq=np.linspace(-.2,.2,29)
            quat=Rotation.from_euler('xyz',[.03,-.02,3.12+t*.3]).as_quat()[[3,0,1,2]]
            sample=adapter.sample(t,gyro,accel,q,dq,quat)
            ids=[0,1,2,3,6,7,8,9]
            rows.append({'t':t,'gyro':gyro.tolist(),'accel':accel.tolist(),'q':q[ids].tolist(),
                         'dq':dq[ids].tolist(),'quaternion':quat.tolist(),
                         'expected':{'gyro':sample.gyro.tolist(),'accel':sample.accel.tolist(),'q':sample.q.tolist(),
                                     'dq':sample.dq.tolist(),'yaw':sample.imu_yaw}})
        cases.append({'target':target,'rotation':rotation.tolist(),'zero':zero.tolist(),'scale':scale.tolist(),'rows':rows})
    (HERE/'adapter_golden.json').write_text(json.dumps(cases)+'\n')


def main():
    write_adapter_golden()
    cases = []
    for mode in ('regular', 'jitter_dropout_noise_stop'):
        samples = []
        for i in range(3000):
            if mode != 'regular' and i % 97 in range(42, 59):
                continue
            sample = make_sample(i)
            if mode != 'regular':
                t = i*.002 + .0003*math.sin(i*.7)
                sample.t = t
                sample.imu_yaw_t = t
                if t < 2.0 or t > 4.2:
                    sample.q = .0004*np.sin(t*19+PHASE) + (0.06 if t > 4.2 else 0.)
                    sample.dq = np.array([.5 if (i+j)%23 == 0 else 0. for j in range(8)])
                    sample.gyro = np.array([.004, -.003, .005])
                    sample.accel = ACCEL_STILL + .07*np.sin(t*71+np.arange(3))
                sample.imu_yaw = 3.12 + (max(0., min(t,4.2)-2.)*.12)
                sample.imu_yaw = math.atan2(math.sin(sample.imu_yaw), math.cos(sample.imu_yaw))
            samples.append(sample)
        for model in ('models/estimator.onnx',):
            odom = Odometry(HERE.parent/model)
            results = []
            for sample in samples:
                result = odom.update(sample)
                if result is None:
                    results.append(None)
                else:
                    keys=('t','velocity','raw_velocity','pose','stationary','stationary_degree',
                          'stationary_diagnostics','velocity_cov','pose_cov','quality')
                    row={k:result[k] for k in keys}
                    row['epistemic_speed_std']=result['uncertainty']['epistemic_speed_std']
                    results.append(row)
            cases.append({'name':mode,'model':model,
                          'samples':[{k:dump(v) for k,v in vars(s).items()} for s in samples],
                          'results':results})
    path = HERE / 'golden.json'
    path.write_text(json.dumps({'cases':cases},allow_nan=False)+'\n')
    print(f'wrote {len(cases)} Python/Rust parity traces to {path}')


if __name__ == '__main__':
    main()
