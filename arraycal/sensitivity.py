"""Paired angle-spread and mislabeled-angle experiments."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from .core import beacon_response, covariance, fit, manifold, nominal, peaks, spectrum
from .lab import GRID
from .sim import calibrators, capture, device, pilots

# Stress-test settings are fixed independently of recorded test results.
SEED=91206107
PLAN={
    "wide": (58.,(0.,0.,0.)),
    "medium": (25.,(0.,0.,0.)),
    "narrow": (17.,(0.,0.,0.)),
    "shift1": (58.,(1.,1.,1.)),
    "shift2": (58.,(2.,2.,2.)),
    "outer2": (58.,(0.,0.,2.)),
}
PROBE_ANGLE=33.
PHASE_WARNING_DEG=10.


def phase_check(model, known_angle, probe_iq, probe_pilot):
    """Phase-only consistency at an independent known-angle capture."""
    h=beacon_response(probe_iq,probe_pilot)
    pred=manifold(model,[known_angle])[:,0]
    residual=np.rad2deg(np.angle(h[1:]*pred[1:].conj()))
    rms=float(np.sqrt(np.mean(residual**2)))
    return rms,rms>PHASE_WARNING_DEG


def _csv(path, header, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f);writer.writerow(header);writer.writerows(rows)


def experiment(out, devices=48, snapshots=160):
    if not 8<=devices<=96 or not 16<=snapshots<=512:
        raise ValueError("devices must be 8..96 and calibration snapshots 16..512")
    out.mkdir(parents=True,exist_ok=True)
    metrics=[];checks=[]
    base=nominal()
    trials=8
    for d in range(devices):
        true=device(np.random.default_rng(np.random.SeedSequence([SEED,d,0])))
        rng=np.random.default_rng(np.random.SeedSequence([SEED,d,1]))
        probe_s=pilots(rng,768)
        probe_y=capture(rng,true,[PROBE_ANGLE],probe_s[:,None],22)
        rng=np.random.default_rng(np.random.SeedSequence([SEED,d,2]))
        angles=rng.uniform(-65,65,trials)
        targets=[covariance(capture(rng,true,[a],pilots(rng,128)[:,None],4)) for a in angles]
        for snr in (0,8,19):
            # Pair the noise vectors and pilots across sweep settings.
            # Same physical calibration captures reused for pure label offset cases.
            batches={}
            for name,(span,offset) in PLAN.items():
                if span not in batches:
                    c_rng=np.random.default_rng(np.random.SeedSequence([SEED,d,3]))
                    batches[span]=calibrators(c_rng,true,snr,[-span,0.,span],snapshots)
                actual,xb,pb=batches[span]
                tags=actual+np.array(offset)
                fitted=fit(base,tags,xb,pb)
                rms,warn=phase_check(fitted,PROBE_ANGLE,probe_y,probe_s)
                dx=float(np.sqrt(np.mean((fitted.positions-true.positions)**2)))
                checks.append((d,snr,name,dx,rms,int(warn)))
                grid=manifold(fitted,GRID)
                for case,(a,cov) in enumerate(zip(angles,targets)):
                    pred=peaks(spectrum(cov,grid),GRID)[0]
                    metrics.append((d,case,snr,name,a,pred,pred-a,abs(pred-a)))
    _csv(out/"angle-trials.csv",["device","case","cal_snr_db","plan","true_deg","estimated_deg","signed_error_deg","absolute_error_deg"],metrics)
    _csv(out/"probe-trials.csv",["device","cal_snr_db","plan","position_rmse_lambda","probe_phase_rms_deg","warning"],checks)
    by=defaultdict(list)
    cb=defaultdict(list)
    for r in metrics:by[(r[2],r[3])].append(r)
    for r in checks:cb[(r[1],r[2])].append(r)
    sampler=np.random.default_rng(84527).integers(0,devices,size=(750,devices))
    summary=[]
    for (snr,name),r in by.items():
        v=np.asarray([x[-1] for x in r])
        wide=np.asarray([x[-1] for x in by[(snr,"wide")]])
        delta=(v-wide).reshape(devices,trials).mean(axis=1)
        c=cb[(snr,name)]
        summary.append({
            "plan":name,"cal_snr_db":snr,"n":len(v),"rmse_deg":float(np.sqrt(np.mean(v**2))),
            "p90_deg":float(np.quantile(v,.9)),"signed_bias_deg":float(np.mean([x[-2] for x in r])),
            "median_geometry_rmse_lambda":float(np.median([x[3] for x in c])),
            "probe_warning_count":sum(x[5] for x in c),
            "paired_mae_increase_ci95_deg":np.quantile(delta[sampler].mean(axis=1),[.025,.975]).tolist(),
        })
    payload=dict(devices=devices,unique_targets=devices*trials,evaluations=len(metrics),snapshots=snapshots,seed=SEED,
                 probe_angle=PROBE_ANGLE,probe_threshold_deg=PHASE_WARNING_DEG,summary=summary)
    (out/"angle-summary.json").write_text(json.dumps(payload,allow_nan=False,separators=(",",":"))+"\n",encoding="utf-8")
    return payload


def main():
    ap=argparse.ArgumentParser(description="ArrayCal angle-ablation lab")
    ap.add_argument("output",type=Path)
    ap.add_argument("--devices",type=int,default=48)
    ap.add_argument("--snapshots",type=int,default=160)
    a=ap.parse_args()
    try:
        s=experiment(a.output,a.devices,a.snapshots)
    except (OSError,ValueError) as err:
        ap.exit(2,f"arraycal sensitivity: {err}\n")
    print(f"{s['unique_targets']} paired target captures, {s['evaluations']} estimates")

if __name__=="__main__":
    main()
