"""Differentiable displacement supervision on continuous within-episode clips."""
import numpy as np
import torch


def displacement(velocity, heading, dt=.02, lag_gain=.21):
    """Trapezoidal heading-frame integral plus the world-low-pass correction.

    Inputs [batch,time,2] and [batch,time]; output [batch,2]. Positive and
    negative residuals are squared separately per trajectory, never pooled.
    """
    mid=.5*(heading[:,1:]+heading[:,:-1])
    average=.5*(velocity[:,1:]+velocity[:,:-1])
    c,s=torch.cos(mid),torch.sin(mid)
    world=torch.stack((c*average[:,:,0]-s*average[:,:,1],s*average[:,:,0]+c*average[:,:,1]),dim=-1)
    result=world.sum(dim=1)*dt
    def rotate(v,a):
        return torch.stack((torch.cos(a)*v[:,0]-torch.sin(a)*v[:,1],
                            torch.sin(a)*v[:,0]+torch.cos(a)*v[:,1]),dim=-1)
    return result+lag_gain*(rotate(velocity[:,-1],heading[:,-1])-rotate(velocity[:,0],heading[:,0]))


class TrajectoryWindows:
    def __init__(self,episodes,feature_index,window,seconds=(2.,4.,8.),device='cpu'):
        self.window=window
        self.horizons=tuple(round(s/.02) for s in seconds)
        self.offsets=torch.arange(-window+1,1,device=device)
        self.device=device
        self.rows=[]
        for episode in episodes:
            if 'pose' not in episode or len(episode['features']) < window+min(self.horizons):
                continue
            t=np.asarray(episode['time'])
            if not np.allclose(np.diff(t),.02,atol=2e-5):
                raise ValueError('trajectory loss requires fixed 50 Hz frame times')
            pose=np.asarray(episode['pose'],float)
            self.rows.append((torch.as_tensor(episode['features'][:,feature_index],device=device),
                              torch.as_tensor(np.unwrap(pose[:,3]),device=device,dtype=torch.float32),
                              torch.as_tensor(pose[:,:2],device=device,dtype=torch.float32)))
        if not self.rows:raise ValueError('no continuous pose-labelled trajectory clips')

    def batch(self,rng,count,horizon):
        eligible=[r for r in self.rows if len(r[0])>=self.window+horizon]
        if not eligible:raise ValueError(f'no episode spans {horizon*.02:g} s')
        x,yaw,target=[],[],[]
        for _ in range(count):
            features,heading,position=eligible[int(rng.integers(len(eligible)))]
            first=int(rng.integers(self.window-1,len(features)-horizon))
            indices=torch.arange(first,first+horizon+1,device=self.device)
            x.append(features[indices[:,None]+self.offsets])
            yaw.append(heading[indices])
            target.append(position[first+horizon]-position[first])
        return torch.stack(x),torch.stack(yaw),torch.stack(target)

    def loss(self,model,rng,count=2,horizon=None):
        horizon=int(rng.choice(self.horizons)) if horizon is None else horizon
        x,yaw,target=self.batch(rng,count,horizon)
        velocity=model(x.flatten(0,1)).reshape(count,horizon+1,2)
        error=displacement(velocity,yaw)-target
        # Mean squared velocity bias; normalizes the different time horizons.
        return ((error/(horizon*.02))**2).mean(),torch.linalg.vector_norm(error,dim=-1).mean()

    def evaluate(self,model,seed=913,count=8):
        rng=np.random.default_rng(seed)
        result={}
        with torch.no_grad():
            for horizon in self.horizons:
                loss,meters=self.loss(model,rng,count,horizon)
                result[f'{horizon*.02:g}s']={'bias_mse':float(loss),'displacement_mean_m':float(meters)}
        return result
