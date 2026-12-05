"""Independent random inputs; no downloaded data or hardware claims."""
import numpy as np
from .core import Model, manifold, nominal


def noise(rng, shape):
    return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)


def pilots(rng,n):
    return ((2*rng.integers(0,2,n)-1)+1j*(2*rng.integers(0,2,n)-1))/np.sqrt(2)


def device(rng,m=8):
    # Intentional stress distribution: spacing scale and placement offsets;
    # a gain/phase response that stays static between beacon and test clips.
    base=nominal(m)
    x=base.positions*rng.uniform(.90,1.10)+np.r_[0,rng.uniform(-.055,.055,m-1)]
    g=np.r_[1,10**(rng.uniform(-3,3,m-1)/20)*np.exp(1j*np.deg2rad(rng.uniform(-65,65,m-1)))]
    return Model(x,g)


def capture(rng, model, angles, signals, snr):
    """signals shape N×sources. SNR is per reference sensor for a unit source."""
    a=manifold(model, angles)
    y=np.asarray(signals)@a.T
    y=y+10**(-snr/20)*noise(rng,y.shape)
    return y


def calibrators(rng, truth, snr=19, degrees=(-58.,0.,58.), n=160):
    ps=[pilots(rng,n) for _ in degrees]
    xs=[capture(rng,truth,[a],p[:,None]*np.exp(1j*rng.uniform(-np.pi,np.pi)),snr) for a,p in zip(degrees,ps)]
    return np.array(degrees),xs,ps
