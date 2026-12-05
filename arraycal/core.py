"""Narrowband front-half-plane ULA models. Distances in carrier wavelengths."""
from dataclasses import dataclass
import numpy as np


def _vector(x, label):
    a = np.asarray(x)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("invalid " + label)
    return a


def iq_matrix(x):
    z = np.asarray(x, dtype=np.complex128)
    if z.ndim != 2 or min(z.shape) < 2 or not np.isfinite(z).all():
        raise ValueError("expected finite complex IQ [snapshots,channels]")
    return z


@dataclass(frozen=True)
class Model:
    positions: np.ndarray
    gain: np.ndarray

    def __post_init__(self):
        pos = _vector(self.positions, "positions").astype(float)
        gain = _vector(self.gain, "complex gain").astype(complex)
        if len(pos) != len(gain) or np.any(np.diff(pos) <= 0) or abs(gain[0]) < 1e-9 or min(abs(gain)) < 1e-6:
            raise ValueError("array geometry/gain invalid")
        pos = pos-pos[0]
        gain = gain/gain[0]
        pos.setflags(write=False)
        gain.setflags(write=False)
        object.__setattr__(self, "positions", pos)
        object.__setattr__(self, "gain", gain)


def nominal(channels=8):
    if not 3 <= channels <= 64:
        raise ValueError("channels outside 3..64")
    return Model(np.arange(channels)*.5, np.ones(channels))


def manifold(model, degrees):
    d = _vector(np.atleast_1d(degrees), "angles").astype(float)
    if np.any(abs(d) > 90):
        raise ValueError("angles outside front half plane")
    return model.gain[:,None]*np.exp(2j*np.pi*model.positions[:,None]*np.sin(np.deg2rad(d))[None,:])


def beacon_response(iq, pilot):
    iq = iq_matrix(iq)
    p = _vector(pilot, "pilot").astype(complex)
    if len(p) != len(iq) or np.vdot(p,p).real < 1e-10:
        raise ValueError("unusable pilot or length mismatch")
    h = (p.conj() @ iq)/np.vdot(p,p).real
    if abs(h[0]) < 1e-8 or np.min(abs(h)) < 1e-5*max(abs(h)):
        raise ValueError("reference or array channel lacks a usable pilot")
    return h/h[0]


def fit(base, beacon_deg, captures, pilots, geometry=True):
    """Pilot-regressed relative gain, optionally linear phase slope vs sin(angle)."""
    angles = _vector(beacon_deg, "beacon angles").astype(float)
    if np.any(abs(angles)>75) or len(captures)!=len(angles) or len(pilots)!=len(angles):
        raise ValueError("invalid calibration angle/capture list")
    u=np.sin(np.deg2rad(angles)); order=np.argsort(u)
    u=u[order]
    h=np.array([beacon_response(captures[j],pilots[j]) for j in order])
    if h.shape[1] != len(base.gain):
        raise ValueError("number/order of channels differs")
    h/=manifold(base,angles[order]).T
    mag=np.exp(np.mean(np.log(abs(h)),axis=0))
    if geometry:
        if len(u)<3 or np.ptp(u)<.55 or np.min(np.diff(u))<.07:
            raise ValueError("geometry fitting needs three well-separated beacon angles")
        unwrapped=np.unwrap(np.angle(h),axis=0)
        coef=np.linalg.lstsq(np.stack([np.ones_like(u),u],axis=1),unwrapped,rcond=None)[0]
        delta=coef[1]/(2*np.pi)
        if np.any(abs(delta)>0.65):
            raise ValueError("geometry leaves constrained calibration range")
        phase=coef[0]
    else:
        delta=np.zeros_like(base.positions)
        phase=np.angle(np.sum(h/abs(h),axis=0))
    return Model(base.positions+delta,base.gain*mag*np.exp(1j*phase))


def covariance(iq):
    z=iq_matrix(iq)
    return z.T @ z.conj()/len(z)


def spectrum(cov, locations, algorithm="music", sources=1):
    """locations is an M×grid manifold, with gain included to retain white noise."""
    r=np.asarray(cov)
    a=np.asarray(locations)
    if r.ndim!=2 or r.shape[0]!=r.shape[1] or a.ndim!=2 or a.shape[0]!=r.shape[0]:
        raise ValueError("covariance/manifold shape mismatch")
    if not np.isfinite(r).all() or not np.isfinite(a).all() or not np.allclose(r,r.conj().T,atol=1e-9):
        raise ValueError("invalid covariance/manifold")
    norms=np.linalg.norm(a,axis=0)
    if np.any(norms<1e-12):
        raise ValueError("zero steering vector")
    a=a/norms
    if algorithm=="bartlett":
        return np.maximum(0,np.einsum("ij,ij->j",a.conj(),r@a).real)
    if algorithm=="mvdr":
        noise_scale=max(1e-12,np.trace(r).real/len(r))
        ra=np.linalg.solve(r+np.eye(len(r))*(.02*noise_scale),a)
        return 1/np.maximum(1e-14,np.einsum("ij,ij->j",a.conj(),ra).real)
    if algorithm=="music" and isinstance(sources,int) and 0<sources<len(r):
        _,vec=np.linalg.eigh(r)
        noise=vec[:,:len(r)-sources]
        return 1/np.maximum(1e-14,np.sum(abs(noise.conj().T@a)**2,axis=0))
    raise ValueError("unknown estimator or invalid source count")


def peaks(scores, grid, count=1, gap=2.0):
    g=_vector(grid,"angle grid").astype(float)
    p=_vector(scores,"spectrum").astype(float)
    if len(g)!=len(p) or np.any(np.diff(g)<=0) or count<1 or gap<0:
        raise ValueError("invalid grid or peak count")
    indices=np.flatnonzero((p>=np.r_[-np.inf,p[:-1]]) & (p>=np.r_[p[1:],-np.inf]))
    ans=[]
    for i in sorted(indices,key=lambda k:(-p[k],k)):
        if all(abs(g[i]-a)>=gap for a in ans):
            ans.append(float(g[i]))
            if len(ans)==count: break
    return sorted(ans)


def select_angle(iq, model, grid, algorithm="music"):
    return peaks(spectrum(covariance(iq),manifold(model,grid),algorithm),grid)[0]
