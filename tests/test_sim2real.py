import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from g1_odom.hardware import G1SensorAdapter
from g1_odom.randomization import SensorRandomizer,sensor_config
from g1_odom.sensors import FeatureBuilder,SensorSample
from g1_odom.standstill import StandstillDetector
from g1_odom.trajectory import displacement,TrajectoryWindows
from g1_odom.uncertainty import gate_keep


def sample(t):
    return SensorSample(t,np.zeros(3),np.array([0.,0.,9.81]),np.zeros(8),np.zeros(8),0.,t)


@pytest.mark.parametrize('hz,jitter',[(500,0.),(500,.00005),(60,0.),(50,0.)])
def test_fixed_grid_even_with_jitter_and_noninteger_input_rate(hz,jitter):
    builder=FeatureBuilder();rng=np.random.default_rng(0);frames=[];t=0.
    for i in range(3*hz+1):
        t+=1/hz+rng.uniform(-jitter,jitter)
        frames.extend(builder.push_frames(sample(t)))
    np.testing.assert_allclose(np.diff([f.t for f in frames]),.02,atol=1e-12)
    assert abs(len(frames)-150)<=1


def test_startup_calibration_tolerates_dq_noise_but_rejects_moving_encoders():
    rng=np.random.default_rng(8);quiet=FeatureBuilder();moving=FeatureBuilder()
    for i in range(600):
        a=sample(i*.002);a.dq=rng.normal(0.,.05,8);a.q=rng.normal(0.,.0004,8)
        quiet.push_frames(a)
        b=sample(i*.002);b.q[:]=i*.0001;b.dq[:]=.05
        moving.push_frames(b)
    assert quiet.attitude.ready
    assert not moving.attitude.ready


def test_artifact_workspace_does_not_change_source_assets(monkeypatch,tmp_path):
    from g1_odom.common import artifact_root,ROOT
    monkeypatch.setenv('G1_ODOM_ARTIFACT_ROOT',str(tmp_path))
    assert artifact_root()==tmp_path
    assert (ROOT/'src/g1_odom/sensors.py').is_file()


def test_gap_emits_all_frames_with_time_weighted_features_and_wrapped_yaw():
    builder=FeatureBuilder();a=sample(0.);a.imu_yaw=np.deg2rad(179.)
    builder.push_frames(a)
    b=sample(.06);b.accel[0]=.6;b.q[:]=.06;b.imu_yaw=np.deg2rad(-179.)
    frames=builder.push_frames(b)
    assert len(frames)==3
    np.testing.assert_allclose([f.features[3] for f in frames],[.1,.3,.5],atol=1e-7)
    np.testing.assert_allclose([f.features[9] for f in frames],[.02,.04,.06],atol=1e-8)
    assert np.deg2rad(179.)<frames[0].imu_yaw<np.deg2rad(180.)


def test_static_noise_spikes_do_not_destroy_zupt_but_real_slow_joint_motion_does():
    rng=np.random.default_rng(4);detector=StandstillDetector()
    for i in range(250):
        f=np.zeros(25);f[5]=9.81+rng.normal(0.,.1);f[17:]=rng.normal(0.,.05,8)
        if i%40==0:f[17]=.3
        detector.update(f)
    assert detector.value>.99
    assert np.linalg.norm(detector.gate_velocity([.08,0.]))<1e-6
    for i in range(40):
        f=np.zeros(25);f[5]=9.81;f[9]=i*.0008;f[17]=.04
        detector.update(f)
    assert detector.value==0.
    np.testing.assert_allclose(detector.gate_velocity([.005,0.]),[.005,0.])


def test_covariance_and_velocity_use_identical_stationary_weight():
    velocity=np.array([[.03,0.],[.001,.001],[1.,0.]])
    degree=np.array([1.,.5,0.])
    np.testing.assert_allclose(StandstillDetector().gate_velocity(velocity,degree),
                               velocity*gate_keep(velocity,degree)[:,None])


def test_adapter_maps_absolute_angles_and_extrinsic_orientation():
    rotation=Rotation.from_euler('xyz',[.2,-.1,.4]).as_matrix()
    adapter=G1SensorAdapter(rotation_pelvis_sensor=rotation)
    world_pelvis=Rotation.from_euler('xyz',[.1,.2,.7]).as_matrix()
    world_sensor=world_pelvis@rotation
    quat=Rotation.from_matrix(world_sensor).as_quat()[[3,0,1,2]]
    s=adapter.sample(0.,rotation.T@np.array([1.,2.,3.]),rotation.T@np.array([0.,0.,9.81]),
                     np.arange(29)*.01,np.arange(29)*.1,quat)
    np.testing.assert_allclose(s.q,np.array([0,1,2,3,6,7,8,9])*.01)
    np.testing.assert_allclose(s.gyro,[1,2,3]);assert s.imu_yaw==pytest.approx(.7)
    with pytest.raises(ValueError,match='absolute'):G1SensorAdapter(angle_convention='relative')
    with pytest.raises(ValueError,match='torso'):G1SensorAdapter(imu_frame='torso')
    with pytest.raises(ValueError,match='aligned'):
        adapter.sample(.1,[0,0,0],[0,0,9.81],np.zeros(29),np.zeros(29),[1,0,0,0],joint_t=.08)


def test_adapter_compensates_rotating_imu_lever_arm():
    r=np.array([.1,0,0]);adapter=G1SensorAdapter(imu_position=r,target_position=[0,0,0])
    for t,w in [(0.,1.),(.01,1.1)]:
        omega=np.array([0.,0.,w]);alpha=np.array([0.,0.,0. if t==0 else 10.])
        force=np.array([0.,0.,9.81])+np.cross(alpha,r)+np.cross(omega,np.cross(omega,r))
        result=adapter.sample(t,omega,force,np.zeros(29),np.zeros(29),[1,0,0,0])
        np.testing.assert_allclose(result.accel,[0,0,9.81],atol=1e-10)


def test_fault_sequences_are_reproducible_and_affect_observations_only():
    c=sensor_config(np.random.default_rng(3));a=SensorRandomizer(c,9);b=SensorRandomizer(c,9)
    for i in range(800):
        raw=sample(i*.002);x,y=a.update(raw),b.update(raw)
        assert (x is None)==(y is None)
        if x is not None:
            np.testing.assert_array_equal(x.accel,y.accel)
            np.testing.assert_array_equal(x.q,y.q)
        np.testing.assert_array_equal(raw.q,np.zeros(8))


def test_displacement_loss_has_gradients_and_does_not_cancel_opposite_clips():
    velocity=torch.zeros(2,101,2,requires_grad=True)
    offset=torch.tensor([[[.01,0.]], [[-.01,0.]]])
    prediction=displacement(velocity+offset,torch.zeros(2,101))
    loss=(prediction**2).mean()
    assert loss.item()>0.
    loss.backward();assert velocity.grad.abs().sum()>0


def test_trajectory_windows_never_cross_episode_boundaries():
    rows=[]
    for value in [1.,100.]:
        pose=np.zeros((500,4));pose[:,0]=np.arange(500)*.02*value
        rows.append({'features':np.full((500,25),value,dtype=np.float32),'pose':pose,'time':np.arange(500)*.02})
    windows=TrajectoryWindows(rows,list(range(25)),25)
    x,yaw,target=windows.batch(np.random.default_rng(2),20,100)
    for clip,delta in zip(x,target):
        assert torch.unique(clip).numel()==1
        assert delta[0].item()==pytest.approx(2*clip[0,0,0].item(),rel=1e-5)
