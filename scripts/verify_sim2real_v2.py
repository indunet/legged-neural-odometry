"""Paired public-runtime regression against a frozen pre-v2 implementation."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import importlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from g1_odom.common import ROOT,write_json,sha256
from g1_odom.hardware import G1SensorAdapter
from g1_odom.randomization import SensorRandomizer,sensor_config
from g1_odom.runtime import Odometry
from g1_odom.simulation import Simulation


def load_legacy(folder):
    name='_g1_odometry_pre_v2'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,folder/'__init__.py',submodule_search_locations=[str(folder)])
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return importlib.import_module(name+'.runtime').Odometry


def run_case(args):
    scene,seed,folder,candidate=args
    legacy=load_legacy(folder)
    old_path=ROOT/'releases/estimator.onnx'
    estimators={'legacy_raw_pelvis':legacy(old_path),'legacy_aligned':legacy(old_path),
                'v2_runtime_old_weights':Odometry(old_path),'v2_candidate':Odometry(candidate)}
    adapters={'legacy_aligned':G1SensorAdapter(target_position=[0,0,0]),
              'v2_runtime_old_weights':estimators['v2_runtime_old_weights'].sensor_adapter(),
              'v2_candidate':estimators['v2_candidate'].sensor_adapter()}
    sim=Simulation(seed=seed,noise=True,imu_site='imu_in_pelvis')
    faults=SensorRandomizer(sensor_config(np.random.default_rng(seed+31)),seed+71)
    rng=np.random.default_rng(seed+91);vibration=0.
    seconds=60. if scene.startswith('standing') else 30.
    rows={name:[] for name in estimators}
    for _ in range(round(seconds/.002)):
        t=sim.data.time
        command=(0.,0.,0.)
        if t>=2. and not scene.startswith('standing'):
            if scene=='slow_forward':command=(.15,0.,0.)
            elif scene=='arc':command=(.3,0.,.35)
            elif scene=='stop_go':command=(.4,0.,0.) if (t-2.)%14.<7. else (0.,0.,0.)
            else:command=(.4,0.,0.)
        sim.step(command);raw=sim.observe(imu_yaw=True)
        if scene=='forward_faults':raw=faults.update(raw)
        if raw is None:continue
        if t>2. and scene=='standing_noise':
            vibration=.94*vibration+np.sqrt(1.-.94**2)*.15*rng.normal()
            accel=raw.accel.copy();accel[2]+=vibration
            raw=replace(raw,accel=accel,dq=raw.dq+rng.normal(0.,.05,8))
        if t>2. and scene=='standing_bias':raw=replace(raw,q=raw.q+.06)
        q=np.zeros(29);dq=np.zeros(29)
        q[[0,1,2,3,6,7,8,9]]=raw.q;dq[[0,1,2,3,6,7,8,9]]=raw.dq
        orientation=Rotation.from_matrix(sim.data.xmat[sim.base].reshape(3,3)).as_quat()[[3,0,1,2]]
        truth=sim.truth()[1]
        for name,estimator in estimators.items():
            observation=raw if name not in adapters else adapters[name].sample(raw.t,raw.gyro,raw.accel,q,dq,orientation)
            result=estimator.update(observation)
            if result is not None:
                rows[name].append((result['t'],result['pose'],truth.copy(),result['stationary'],result['velocity']))
        if sim.fallen():break
    scored={}
    for name,values in rows.items():
        if not values:
            scored[name]={'ready':False};continue
        # Equal time origin; no apparent improvement from delaying readiness.
        common=max(r[0][0] for r in rows.values() if r)
        values=[r for r in values if r[0]>=max(2.,common)-1e-8]
        estimated=np.array([r[1] for r in values]);actual=np.array([r[2] for r in values])
        def relative(track,yaw_column):
            delta=track[:,:2]-track[0,:2];c,s=np.cos(track[0,yaw_column]),np.sin(track[0,yaw_column])
            return np.c_[c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1]]
        estimate=relative(estimated,2);truth_xy=relative(actual,3)
        error=np.linalg.norm(estimate-truth_xy,axis=1)
        distance=float(np.linalg.norm(np.diff(truth_xy,axis=0),axis=1).sum())
        scored[name]={'ready':True,'endpoint_m':float(error[-1]),'ate_m':float(np.sqrt(np.mean(error**2))),
                      'path_m':distance,'stationary_fraction':float(np.mean([r[3] for r in values])),
                      'speed_mean_mps':float(np.mean([np.linalg.norm(r[4]) for r in values])),
                      'seconds':values[-1][0]-values[0][0]}
    return {'scene':scene,'seed':seed,'fell':sim.fallen(),'results':scored}


def acceptance(result):
    summary=result['summary'];old='legacy_aligned';new='v2_candidate'
    gates={'all_runtime_traces_completed':all(not r['fell'] and all(v['ready'] for v in r['results'].values())
                                               for r in result['cases']),
           'standing_noise_at_least_50pct_less_drift':summary['standing_noise'][new]['endpoint_m']<=.5*summary['standing_noise'][old]['endpoint_m']}
    for scene in ('forward','slow_forward','arc','stop_go'):
        gates[scene+'_preserves_motion']=(summary[scene][new]['speed_mean_mps']>=.8*summary[scene][old]['speed_mean_mps']
                                         and summary[scene][new]['stationary_fraction']<=summary[scene][old]['stationary_fraction']+.1)
        limit=max(summary[scene][old]['endpoint_m']*1.1,summary[scene][old]['endpoint_m']+.01)
        gates[scene+'_no_material_regression']=summary[scene][new]['endpoint_m']<=limit
    return {'promotion_recommended':all(gates.values()),'gates':gates,
            'rule':'static noise drift at least halves; motion retained; nominal endpoint no worse than baseline + max(10%, 1cm)',
            'note':'Engineering regression gate only; passing does not certify hardware performance.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=ROOT/'ros2/legged_neural_odometry/models/estimator.onnx')
    parser.add_argument('--out',type=Path,default=ROOT/'reports/sim2real_v2/runtime_regression.json')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    folder=ROOT/'outputs/sim2real_v2/pre_v2_source';folder.mkdir(parents=True,exist_ok=True)
    for name in ('__init__.py','common.py','sensors.py','standstill.py','uncertainty.py','runtime.py'):
        content=subprocess.check_output(['git','show',f'47bc27c87788e9e77fb04568c1ba803d03b8d0a5:src/g1_odom/{name}'],cwd=ROOT)
        (folder/name).write_bytes(content)
    cases=[(scene,seed,folder,args.candidate) for seed in (820001,820002)
           for scene in ('standing','standing_noise','standing_bias','forward','slow_forward','arc','stop_go','forward_faults')]
    result={'protocol':'same physical traces and sensor faults; public runtimes; legacy aligned includes native-to-origin lever compensation',
            'limitations':['Simulation only; synthetic faults are not measured hardware error.',
                           'Standing bias is an injected 0.06 rad encoder fault outside training bounds.',
                           'Slow-forward and stop-go regressions check that zero-velocity gating preserves motion.'],
            'candidate_sha256':sha256(args.candidate),'baseline_sha256':sha256(ROOT/'releases/estimator.onnx'),
            'baseline_revision':'47bc27c87788e9e77fb04568c1ba803d03b8d0a5','cases':[]}
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(run_case,cases):
            result['cases'].append(row)
            print(row['scene'],row['seed'],{n:round(r.get('endpoint_m',float('inf')),4) for n,r in row['results'].items()},flush=True)
            write_json(args.out,result)
    scenes=sorted({r['scene'] for r in result['cases']})
    result['summary']={scene:{name:{key:float(np.mean([r['results'][name][key] for r in result['cases'] if r['scene']==scene]))
                                     for key in ('endpoint_m','ate_m','stationary_fraction','speed_mean_mps')}
                              for name in result['cases'][0]['results']} for scene in scenes}
    result['acceptance']=acceptance(result)
    write_json(args.out,result)
    write_json(args.out.parent/'acceptance.json',result['acceptance'])


if __name__=='__main__':main()
