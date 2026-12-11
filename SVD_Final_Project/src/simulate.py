import numpy as np

def simulate_ratings(nu=100,ni=80,k=3,frac=.3,seed=0,noise=.1):
    """Iteration 2 rank-3 matrix, N(0,0.1^2) noise, observed at random."""
    rng=np.random.default_rng(seed)
    U=rng.normal(size=(nu,k));V=rng.normal(size=(ni,k))
    truth=U@V.T
    noisy=truth+rng.normal(0,noise,(nu,ni))
    mask=rng.random((nu,ni))<frac
    return np.where(mask,noisy,0.),truth,mask
