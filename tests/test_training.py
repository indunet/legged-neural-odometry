import numpy as np
import pytest
import torch

from g1_odom import trainer


def test_epoch_resume_matches_uninterrupted_training(tmp_path,monkeypatch):
    rng=np.random.default_rng(43)
    rows=[{'features':rng.normal(size=(85,25)).astype(np.float32),
           'label':rng.normal(size=(85,2)).astype(np.float32)*.1,
           'label_names':np.array(['vx','vy'])} for _ in range(6)]
    monkeypatch.setattr(trainer,'load_dataset',lambda _:rows)
    kwargs=dict(datasets=[tmp_path/'data'],features='noankle',epochs=2,steps_per_epoch=3,
                batch=16,seed=2,device='cpu',outputs=('vx','vy'))
    trainer.train(out_dir=tmp_path/'full',**kwargs)
    def interrupted(epoch,*_):
        if epoch==1:raise RuntimeError('simulated interruption')
    with pytest.raises(RuntimeError,match='simulated interruption'):
        trainer.train(out_dir=tmp_path/'resumed',progress=interrupted,**kwargs)
    trainer.train(out_dir=tmp_path/'resumed',**kwargs)
    a=torch.load(tmp_path/'full/checkpoint.pt',weights_only=False)
    b=torch.load(tmp_path/'resumed/checkpoint.pt',weights_only=False)
    for key in a['state_dict']:
        torch.testing.assert_close(a['state_dict'][key],b['state_dict'][key],rtol=0,atol=0)


def test_stationary_gate_suppresses_biased_prediction_and_releases_on_restart():
    from g1_odom.standstill import StandstillDetector
    detector=StandstillDetector()
    frame=np.zeros(25);frame[5]=9.81
    for _ in range(100):detector.update(frame)
    assert np.linalg.norm(detector.gate_velocity([.005,0.]))<1e-5
    assert np.linalg.norm(detector.gate_velocity([.03,0.]))<1e-5
    frame[9]=.004;frame[17]=.2;detector.update(frame)
    np.testing.assert_array_equal(detector.gate_velocity([.005,0.]),[.005,0.])


def test_trajectory_recipe_resume_matches_uninterrupted_training(tmp_path,monkeypatch):
    rng=np.random.default_rng(51)
    rows=[]
    for _ in range(4):
        t=np.arange(500)*.02
        pose=np.zeros((500,4));pose[:,0]=t*.1
        rows.append({'features':rng.normal(size=(500,25)).astype(np.float32),
                     'label':np.tile(np.array([.1,0.],np.float32),(500,1)),
                     'label_names':np.array(['vx','vy']),'time':t,'pose':pose})
    monkeypatch.setattr(trainer,'load_dataset',lambda _:rows)
    kwargs=dict(datasets=[tmp_path/'data'],features='noankle',epochs=2,steps_per_epoch=2,
                batch=8,seed=3,device='cpu',outputs=('vx','vy'),trajectory_weight=.5,trajectory_batch=1)
    trainer.train(out_dir=tmp_path/'full',**kwargs)
    def interrupted(epoch,*_):
        if epoch==1:raise RuntimeError('interrupt trajectory training')
    with pytest.raises(RuntimeError,match='interrupt trajectory'):
        trainer.train(out_dir=tmp_path/'resumed',progress=interrupted,**kwargs)
    metrics=trainer.train(out_dir=tmp_path/'resumed',**kwargs)
    assert set(metrics['trajectory_validation'])=={'2s','4s','8s'}
    a=torch.load(tmp_path/'full/checkpoint.pt',weights_only=False)
    b=torch.load(tmp_path/'resumed/checkpoint.pt',weights_only=False)
    for key in a['state_dict']:
        torch.testing.assert_close(a['state_dict'][key],b['state_dict'][key],rtol=0,atol=0)
