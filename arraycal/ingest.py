"""Validate a session of already synchronized external CF32 captures."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .core import Model, beacon_response, fit, manifold, select_angle
from .lab import GRID

SCHEMA = "arraycal.capture.v1"
PHASE_LIMIT = 10.
MIN_COHERENCE = .50


def number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("expected a finite number")
    return float(x)


def clip_file(root, name, channels):
    p=(root/name).resolve()
    if Path(name).is_absolute() or not p.is_relative_to(root) or not p.is_file():
        raise ValueError(f"missing file or invalid relative path: {name}")
    n=p.stat().st_size
    if n > 16*1024**2 or n < 64*channels*8 or n%(channels*8):
        raise ValueError(f"{name}: expected 64+ whole CF32 frames up to 16 MiB")
    b=p.read_bytes()
    if len(b) != n:
        raise ValueError(f"{name}: file size changed during reading")
    z=np.frombuffer(b,dtype="<c8").reshape(-1,channels)
    if not np.isfinite(z).all():
        raise ValueError(f"{name}: nonfinite IQ values")
    return z,sha256(b).hexdigest()



def temporal_phase_audit(x, p):
    """Compare pilot subblock phase to the full estimate, relative to channel 0."""
    def response(y, pilot):
        e=np.vdot(pilot,pilot).real
        if e<=1e-12:
            return None
        h=(pilot.conj()@y)/e
        signal=abs(h)**2
        total=np.sum(abs(y)**2,axis=0)
        q=np.divide(signal*e,total,out=np.zeros(len(h)),where=total>0)
        if np.min(q)<.25 or np.min(signal)<1e-18:
            return None
        residual=y-pilot[:,None]*h
        variance=np.sum(abs(residual)**2,axis=0)/max(1,len(y)-1)
        angle_var=variance/(2*e*signal)
        uncertainty=np.degrees(np.sqrt(angle_var[1:]+angle_var[0]))
        return h[1:]/h[0], uncertainty

    # Four blocks minimum; permit eight on long pilots for higher time resolution.
    n=min(8,max(4,len(x)//64))
    blocks=[]
    merged=response(x,p)
    for k,idx in enumerate(np.array_split(np.arange(len(x)),n)):
        stats=response(x[idx],p[idx])
        if stats is None or merged is None:
            blocks.append({"block":k,"warning":"insufficient_block_coherence"})
            continue
        relative,se=stats
        reference,ref_se=merged
        phase=np.degrees(np.angle(relative*reference.conj()))
        # Conservative engineering gate: not a calibrated p-value. The
        # block and full-window measurements share samples.
        limit=np.maximum(12.,5*np.hypot(se,ref_se))
        blocks.append({"block":k,"relative_phase_change_deg":phase.tolist(),
                       "warning_limit_deg":limit.tolist(),
                       "warning":"relative_phase_unstable" if np.any(abs(phase)>limit) else None})
    return {"warning":any(b["warning"] is not None for b in blocks),
            "blocks":blocks,"reference_channel":0}

def fit_session(manifest):
    root=manifest.resolve().parent
    j=json.loads(manifest.read_text(encoding="utf-8"))
    if j["schema"] != SCHEMA or j["format"] != "CF32_LE_TMC":
        raise ValueError("unsupported schema or IQ storage format")
    origin=j["provenance"]
    if origin["kind"] not in ("synthetic","measured") or not str(origin["description"]).strip():
        raise ValueError("explicit provenance kind and description are required")
    if j["synchronization"] not in ("hardware-coherent", "synthetic-coherent"):
        raise ValueError("channels must share sample clock, trigger and phase reference")
    if (origin["kind"]=="synthetic") != (j["synchronization"]=="synthetic-coherent"):
        raise ValueError("provenance and synchronization declarations conflict")
    fs,fc=map(number,(j["sample_rate_hz"],j["carrier_hz"]))
    if not 0 < fs <= .1*fc:
        raise ValueError("invalid sample rate/carrier or not narrowband")
    channels=j["channels"]
    if not isinstance(channels,list) or not 3<=len(channels)<=16 or not all(isinstance(k,str) and len(k.strip()) for k in channels) or len(set(channels))!=len(channels):
        raise ValueError("need 3..16 unique ordered channel labels")
    m=len(channels)
    x=np.asarray([number(k) for k in j["positions_wavelength"]])
    if len(x)!=m or not np.all((np.diff(x)>0)&(np.diff(x)<=.5)):
        raise ValueError("ordered nominal positions must use no more than half-wavelength spacing")
    base=Model(x,np.ones(m))
    captures=j["calibration"]
    if not 3<=len(captures)<=9:
        raise ValueError("need 3..9 independently captured calibration angles")
    tags=[number(a["angle_deg"]) for a in captures]
    probe=j["probe"]
    probe_angle=number(probe["angle_deg"])
    if abs(probe_angle)>75 or any(abs(probe_angle-a)<5 for a in tags):
        raise ValueError("probe must be within ±75° and at least 5° from all fitted angles")

    observed_hashes=set()
    records=[]
    def load_iq(rec,role):
        z,h=clip_file(root,rec["iq"],m)
        if h in observed_hashes:
            raise ValueError("calibration, probe and test must be distinct IQ recordings")
        observed_hashes.add(h)
        info={"role":role,"iq_sha256":h,"total_samples":len(z)}
        records.append(info)
        return z,info

    def pilot_clip(rec,role):
        z,info=load_iq(rec,role)
        p,h=clip_file(root,rec["pilot"],1)
        p=p[:,0].astype(complex)
        offset=rec.get("pilot_start_index",0)
        if type(offset) is not int or offset<0 or offset+len(p)>len(z):
            raise ValueError("pilot_start_index outside IQ frame")
        x=z[offset:offset+len(p)].astype(complex)
        numerator=abs(p.conj()@x)**2
        denominator=np.sum(abs(p)**2)*np.sum(abs(x)**2,axis=0)
        q=np.divide(numerator,denominator,out=np.zeros(m),where=denominator>0)
        q=np.clip(q,0,1)
        if min(q)<MIN_COHERENCE:
            raise ValueError(f"{role}: low pilot coherence ({min(q):.3f}); check pilot timing, channel assignment, noise or phase stability")
        info.update(pilot_sha256=h,pilot_samples=len(p),pilot_start_index=offset,minimum_pilot_coherence=float(min(q)),
                    temporal_phase_audit=temporal_phase_audit(x,p))
        return x,p

    cal,pil=zip(*(pilot_clip(r,"calibration") for r in captures))
    fitted=fit(base,tags,cal,pil)
    pz,pp=pilot_clip(probe,"independent_probe")
    h=beacon_response(pz,pp)
    predicted=manifold(fitted,[probe_angle])[:,0]
    residual=np.degrees(np.angle((h*predicted.conj())[1:]))
    rms=float(np.sqrt(np.mean(residual**2)))
    probe_warn=rms>PHASE_LIMIT
    temporal_warn=any(r["temporal_phase_audit"]["warning"] for r in records)
    warn=probe_warn or temporal_warn
    raw,xmeta=load_iq(j["test"],"test")
    if np.sum(abs(raw.astype(complex))**2)<=1e-10:
        raise ValueError("test IQ has no signal energy")
    return {
        "provenance":origin,
        "synchronization_metadata_self_declared":j["synchronization"],
        "sample_rate_hz":fs,"carrier_hz":fc,"channels":channels,
        "calibration_angles_deg":tags,"positions_wavelength":fitted.positions.tolist(),
        "temporal_phase_warning":temporal_warn,
        "independent_probe":{
            "known_angle_deg":probe_angle,"not_used_in_fit":True,
            "relative_phase_residual_by_nonreference_channel_deg":residual.tolist(),
            "phase_rms_deg":rms,"warning_threshold_deg":PHASE_LIMIT,"warning":bool(probe_warn),
        },
        "records":records,
        "target":{
            "usable_as_calibrated_result":not warn,
            "uncalibrated_angle_deg":select_angle(raw,base,GRID),
            "calibrated_angle_deg":None if warn else select_angle(raw,fitted,GRID),
        }
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path);p.add_argument("--output",type=Path)
    a=p.parse_args()
    try:
        r=fit_session(a.manifest)
        out=json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
        if a.output:
            with a.output.open("x",encoding="utf-8") as f:
                f.write(out)
        else:
            print(out,end="")
        if not r["target"]["usable_as_calibrated_result"]:
            p.exit(3,"标定验收告警（独立探针或跨时段相位）：已抑制校准后的目标测角输出。\n")
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as err:
        p.exit(2,f"arraycal ingest: {err}\n")

if __name__=="__main__":
    main()
