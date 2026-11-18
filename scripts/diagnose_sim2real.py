"""Read-only model diagnosis: paired raw-sensor replay and feature sensitivity.

Run with the project's simulation environment. Writes only the requested JSON;
does not train, change release weights, or connect to robot hardware.
"""
import argparse
from collections import deque
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from g1_odom.common import DT, JOINTS, ROOT, sha256, write_json
from g1_odom.labels import lag_correction, world_lowpass_labels
from g1_odom.sensors import FeatureBuilder, SensorSample
from g1_odom.simulation import Simulation
from g1_odom.standstill import StandstillDetector
from g1_odom.uncertainty import QualityMonitor, epistemic_std


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def infer(sess, features):
    window = sess.get_inputs()[0].shape[1]
    windows = np.lib.stride_tricks.sliding_window_view(features, window, axis=0).transpose(0, 2, 1)
    outputs = [sess.run(None, {'features': np.ascontiguousarray(windows[i:i+512], dtype=np.float32)})
               for i in range(0, len(windows), 512)]
    return [np.concatenate([out[j] for out in outputs]) for j in range(len(outputs[0]))]


def integrate(velocity, heading, times, gain):
    angle = np.unwrap(heading) - heading[0]
    mid = .5*(angle[1:] + angle[:-1])
    v = .5*(velocity[1:] + velocity[:-1])
    increments = np.c_[np.cos(mid)*v[:, 0]-np.sin(mid)*v[:, 1],
                       np.sin(mid)*v[:, 0]+np.cos(mid)*v[:, 1]]*np.diff(times)[:, None]
    return np.vstack([np.zeros(2), np.cumsum(increments, axis=0)]) + lag_correction(velocity, angle, gain)


def score_trace(sess, rows, calibration):
    features = np.asarray(rows['features'])
    if len(features) < 75 or not any(rows['ready']):
        return {'ready': False, 'frames': len(features)}
    window = sess.get_inputs()[0].shape[1]
    outputs = infer(sess, features)
    ends = np.arange(window-1, len(features))
    # Shared start for all sensor variants; 1.5 seconds is after normal calibration.
    mask = (np.asarray(rows['time'])[ends] >= 1.5) & np.asarray(rows['ready'])[ends]
    ends = ends[mask]
    if not len(ends):
        return {'ready': False, 'frames': len(features)}
    raw, epistemic = outputs[0][mask], outputs[2][mask]
    detector = StandstillDetector()
    degree = detector.episode(features)[ends]
    velocity = detector.gate_velocity(raw, degree)
    times = np.asarray(rows['time'])[ends]
    poses = np.asarray(rows['pose'])
    yaw = np.asarray(rows['yaw'])[ends]
    estimate = integrate(velocity, yaw, times, .21)
    delta = poses[ends, :2]-poses[ends[0], :2]
    c, s = np.cos(poses[ends[0], 3]), np.sin(poses[ends[0], 3])
    truth = np.c_[c*delta[:, 0]+s*delta[:, 1], -s*delta[:, 0]+c*delta[:, 1]]
    error = np.linalg.norm(estimate-truth, axis=1)
    labels = world_lowpass_labels(poses, np.asarray(rows['time']))[ends, :2]
    residual = velocity-labels
    monitor = QualityMonitor(calibration)
    alarms = [monitor.update(float(x)) != 'ok' for x in epistemic_std(epistemic, calibration)]
    # Hold heading perfect, separately, to distinguish velocity error from yaw error.
    perfect_heading = integrate(velocity, poses[ends, 3], times, .21)
    return {'ready': True, 'frames': len(ends), 'seconds': float(times[-1]-times[0]),
            'path_m': float(np.linalg.norm(np.diff(truth, axis=0), axis=1).sum()),
            'endpoint_m': float(error[-1]), 'ate_m': float(np.sqrt(np.mean(error**2))),
            'endpoint_perfect_heading_m': float(np.linalg.norm(perfect_heading[-1]-truth[-1])),
            'velocity_rmse_mps': float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
            'velocity_bias_mps': residual.mean(0).tolist(),
            'warn_or_alarm_fraction': float(np.mean(alarms)),
            'stationary_fraction': float(np.mean(degree > .95))}


VARIANTS = ('baseline', 'original_pelvis_imu', 'mount_pitch_2deg', 'joint_delay_20ms',
            'joint_zero_plus_0.02rad', 'input_100hz', 'input_50hz', 'hardware_gravity',
            'q_minus_policy_default', 'yaw_drift_3deg_min')


def raw_replay(sess, seconds, seeds):
    cal = json.loads(sess.get_modelmeta().custom_metadata_map['calibration'])
    all_rows = []
    for seed in seeds:
        for scene in ('standing', 'forward', 'mixed_stop'):
            sim = Simulation(seed=seed, noise=True)
            builders = {v: FeatureBuilder() for v in VARIANTS}
            records = {v: {k: [] for k in ('features', 'time', 'pose', 'yaw', 'ready')} for v in VARIANTS}
            delayed = deque(maxlen=11)
            mount = Rotation.from_euler('y', 2., degrees=True).as_matrix()
            default = np.array([sim.policy.default[sim.policy.names.index(n)] for n in JOINTS])
            for step in range(round(seconds/DT)):
                t = sim.data.time
                if t < 2. or scene == 'standing':
                    command = (0., 0., 0.)
                elif scene == 'forward':
                    command = (.4, 0., 0.)
                elif t < 10.:
                    command = (.35, 0., .3)
                elif t < 16.:
                    command = (0., .2, 0.)
                elif t < 22.:
                    command = (-.25, 0., 0.)
                else:
                    command = (0., 0., 0.)
                sim.step(command)
                sample = sim.observe(imu_yaw=True)
                delayed.append(sample)
                _, pose = sim.truth()
                # Identical synthetic noise; only the accelerometer site differs.
                physical = sample.accel + (sim.data.sensor('imu_lin_acc').data -
                                           sim.data.sensor('odom_accel').data)
                for variant, builder in builders.items():
                    if variant == 'input_100hz' and step % 5:
                        continue
                    if variant == 'input_50hz' and step % 10:
                        continue
                    changed = sample
                    if variant == 'original_pelvis_imu':
                        changed = replace(sample, accel=physical)
                    elif variant == 'mount_pitch_2deg':
                        changed = replace(sample, gyro=mount.T@sample.gyro, accel=mount.T@sample.accel)
                    elif variant == 'joint_delay_20ms':
                        changed = replace(sample, q=delayed[0].q, dq=delayed[0].dq)
                    elif variant == 'joint_zero_plus_0.02rad':
                        changed = replace(sample, q=sample.q+.02)
                    elif variant == 'q_minus_policy_default':
                        changed = replace(sample, q=sample.q-default)
                    frame = builder.push(changed)
                    if frame is None:
                        continue
                    if variant == 'hardware_gravity':
                        frame[6:9] = sim.data.xmat[sim.base].reshape(3, 3).T@np.array([0., 0., -1.])
                    record = records[variant]
                    record['features'].append(frame)
                    record['time'].append(sample.t)
                    record['pose'].append(pose.copy())
                    record['yaw'].append(sample.imu_yaw + (np.deg2rad(3)*sample.t/60.
                                                         if variant == 'yaw_drift_3deg_min' else 0.))
                    record['ready'].append(builder.attitude.ready)
                if sim.fallen():
                    break
            scores = {v: score_trace(sess, r, cal) for v, r in records.items()}
            all_rows.append({'seed': seed, 'scene': scene, 'fell': sim.fallen(), 'variants': scores})
            print(json.dumps({'seed': seed, 'scene': scene, 'endpoint_m':
                              {v: s.get('endpoint_m') for v, s in scores.items()}}), flush=True)
    return all_rows


def feature_sensitivity(g1_session, r11_root, count):
    """Compare response to the same artificial feature change on own robot data.

    This is NOT a cross-robot accuracy leaderboard: data/labels differ. The
    change from each model's unperturbed prediction isolates local sensitivity.
    """
    paths = {'g1': ROOT/'releases/estimator.onnx',
             'r11_planar': r11_root/'learned_models/full_05_stop/vxvy_noankle_stopdata/estimator.onnx',
             'r11_spatial': r11_root/'learned_models/full_07_drift/vxvyvz_head/estimator.onnx'}
    result = {}
    for name, path in paths.items():
        if not path.exists():
            result[name] = {'missing': str(path)}
            continue
        sess = g1_session if name == 'g1' else session(path)
        names = sess.get_modelmeta().custom_metadata_map['feature_names'].split(',')
        root = ROOT/'data/g1_planar/test_iid' if name == 'g1' else r11_root/'learned_data/full_06_vz/test_iid'
        files = sorted(root.glob('ep_*.npz'))[:count]
        rows = []
        for file in files:
            with np.load(file) as f:
                if name == 'g1':
                    x = f['features'].copy()
                else:
                    # R11 recorded full frame: 9 IMU/gravity, 12 q, 12 dq, 6 FK.
                    source_joints = [f'{s}_{j}_joint' for s in ('left', 'right')
                                     for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee_pitch', 'ankle_pitch', 'ankle_roll')]
                    source_names = [f'{k}_{a}' for k in ('gyro', 'accel', 'gravity') for a in 'xyz']
                    source_names += [f'{k}_{j}' for k in ('q', 'dq') for j in source_joints]
                    x = f['features'][:, [source_names.index(n) for n in names]].copy()
                # Same start time (1.5 s) and unperturbed episode within each pair.
                start = max(0, int(np.searchsorted(f['time'], 1.5))-24)
                x = x[start:]
                base = infer(sess, x)[0][:, :2]
                changes = {}
                for change in ('mount_pitch_2deg', 'gravity_pitch_1deg', 'joint_delay_20ms', 'joint_zero_plus_0.02rad'):
                    changed = x.copy()
                    if change == 'mount_pitch_2deg':
                        rot = Rotation.from_euler('y', 2., degrees=True).as_matrix()
                        for a in (0, 3, 6):
                            changed[:, a:a+3] = changed[:, a:a+3]@rot
                    elif change == 'gravity_pitch_1deg':
                        changed[:, 6:9] = changed[:, 6:9]@Rotation.from_euler('y', 1., degrees=True).as_matrix()
                    elif change == 'joint_delay_20ms':
                        changed[1:, 9:] = x[:-1, 9:]
                    else:
                        changed[:, 9:17] += .02
                    delta = infer(sess, changed)[0][:, :2]-base
                    changes[change] = {'prediction_delta_rms_mps': float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
                                       'prediction_delta_bias_mps': delta.mean(0).tolist()}
                rows.append({'file': str(file), 'changes': changes})
        result[name] = {'path': str(path), 'sha256': sha256(path), 'episodes': len(rows),
                        'mean_prediction_delta_rms_mps': {v: float(np.mean([r['changes'][v]['prediction_delta_rms_mps'] for r in rows]))
                                                         for v in rows[0]['changes']} if rows else {},
                        'rows': rows}
    return result


def cadence_probe():
    results = []
    for hz, jitter in ((500, 0.), (200, 0.), (100, 0.), (60, 0.), (50, 0.), (500, .00005), (500, .0002)):
        builder = FeatureBuilder()
        rng = np.random.default_rng(0)
        times = []
        t = 0.
        for _ in range(hz*10):
            t += 1./hz + (rng.uniform(-jitter, jitter) if jitter else 0.)
            frame = builder.push(SensorSample(t, np.zeros(3), np.array([0., 0., 9.81]), np.zeros(8), np.zeros(8)))
            if frame is not None:
                times.append(t)
        results.append({'input_hz': hz, 'interarrival_jitter_uniform_us': jitter*1e6,
                        'output_hz': float((len(times)-1)/(times[-1]-times[0])),
                        'frame_dt_min_max_ms': (1000*np.array([np.min(np.diff(times)), np.max(np.diff(times))])).tolist()})
    return results


def static_probe(sess):
    """Synthetic stationary observation faults, based on recorded standing data.

    These are hypotheses about sensor error and unseen static joint posture,
    not measured hardware noise or a recommendation to force velocity to zero.
    """
    path = ROOT/'data/g1_planar/odometry/ep_00007.npz'
    with np.load(path) as f:
        base = np.tile(f['features'][-500:], (3, 1))
        info = json.loads(str(f['info']))
    results = {}
    for case in ('baseline', 'dq_noise_std_0.03', 'dq_noise_std_0.05',
                 'accel_z_noise_std_0.15', 'unseen_crouch_0.1rad', 'unseen_crouch_0.2rad',
                 'joint_zero_plus_0.1rad'):
        features = base.copy()
        rng = np.random.default_rng(0)
        if case.startswith('dq_noise'):
            std = .03 if case.endswith('0.03') else .05
            features[:, 17:] += rng.normal(0., std, features[:, 17:].shape)
        elif case == 'accel_z_noise_std_0.15':
            features[:, 5] += rng.normal(0., .15, len(features))
        elif case.startswith('unseen_crouch'):
            bend = .1 if case.endswith('0.1rad') else .2
            features[:, [9, 13]] -= bend/2
            features[:, [12, 16]] += bend
        elif case == 'joint_zero_plus_0.1rad':
            features[:, 9:17] += .1
        raw = infer(sess, features)[0]
        detector = StandstillDetector()
        degrees = detector.episode(features)[24:]
        velocity = detector.gate_velocity(raw, degrees)
        # Ignore the first second of synthetic data and detector warm-up.
        raw, velocity, degrees = raw[50:], velocity[50:], degrees[50:]
        results[case] = {'raw_speed_mean_mps': float(np.linalg.norm(raw, axis=1).mean()),
                         'gated_speed_mean_mps': float(np.linalg.norm(velocity, axis=1).mean()),
                         'stationary_fraction': float(np.mean(degrees > .95)),
                         'raw_speed_over_0.02_fraction': float(np.mean(np.linalg.norm(raw, axis=1) >= .02)),
                         'integrated_velocity_norm_m': float(np.linalg.norm(velocity.sum(0)*.02))}
    detector = StandstillDetector()
    results['gate_at_full_stationary'] = {str(v): detector.gate_velocity(np.array([v, 0.]), 1.).tolist()
                                          for v in (.005, .01, .015, .02, .03)}
    return {'source': str(path), 'source_sha256': sha256(path),
            'source_schedule': info['config']['schedule'],
            'protocol': 'same repeated recorded stationary frames; one synthetic feature change at a time; first second excluded',
            'cases': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'reports/sim2real_diagnosis.json')
    parser.add_argument('--seconds', type=float, default=30.)
    parser.add_argument('--seeds', type=int, nargs='+', default=[810001, 810002])
    parser.add_argument('--r11-root', type=Path, default=Path('/root/r11_odometry'))
    parser.add_argument('--sensitivity-episodes', type=int, default=12)
    args = parser.parse_args()
    sess = session(ROOT/'releases/estimator.onnx')
    raw = raw_replay(sess, args.seconds, args.seeds)
    summary = {v: {key: float(np.mean([r['variants'][v][key] for r in raw if r['variants'][v]['ready']]))
                   for key in ('endpoint_m', 'ate_m', 'velocity_rmse_mps', 'warn_or_alarm_fraction')}
               for v in VARIANTS}
    result = {'protocol': 'paired sensor-only replay on identical G1 physical traces; locked release; ideal yaw except named drift case',
              'limitations': ['Synthetic diagnosis, not real-robot validation.',
                              'R11 and G1 sensitivity use their respective data; absolute cross-robot accuracy is not compared.',
                              'Sparse sensor input drops intermediate raw samples without anti-alias filtering.',
                              'Pitch mounting case leaves the pelvis heading input correct to isolate velocity estimation.'],
              'model_sha256': sha256(ROOT/'releases/estimator.onnx'),
              'script_sha256': sha256(Path(__file__)),
              'seconds': args.seconds, 'seeds': args.seeds,
              'raw_summary': summary, 'raw_traces': raw,
              'feature_sensitivity': feature_sensitivity(sess, args.r11_root, args.sensitivity_episodes),
              'cadence_probe': cadence_probe(), 'static_probe': static_probe(sess)}
    write_json(args.out, result)
    print(json.dumps(summary, indent=2), flush=True)
    print('Written', args.out, flush=True)


if __name__ == '__main__':
    main()
