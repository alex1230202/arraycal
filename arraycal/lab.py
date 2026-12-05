import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from .core import Model, covariance, fit, iq_matrix, manifold, nominal, peaks, spectrum
from .sim import calibrators, capture, device, pilots

GRID=np.linspace(-75,75,601)
METHODS=("uncalibrated","single_beacon","multi_beacon","oracle")
ALGOS=("bartlett","mvdr","music")
BEACONS=(-58.,0.,58.)


def fit_pair(base,angles,xb,pb):
    idx=int(np.argmin(abs(angles)))
    one=fit(base,angles[idx:idx+1],xb[idx:idx+1],pb[idx:idx+1],geometry=False)
    return one,fit(base,angles,xb,pb)


def bench(output, name):
    seed=18267913 if name=="holdout" else 489267
    count=48 if name=="holdout" else 12
    rows=[]; example=None; per_device=[]
    for d in range(count):
        rng=np.random.default_rng(np.random.SeedSequence([seed,d,0]))
        truth=device(rng); base=nominal()
        cal_rng=np.random.default_rng(np.random.SeedSequence([seed,d,1]))
        angles,xb,pb=calibrators(cal_rng,truth,degrees=BEACONS)
        one,multi=fit_pair(base,angles,xb,pb)
        geom=float(np.sqrt(np.mean((multi.positions-truth.positions)**2)))
        per_device.append(geom)
        models=dict(zip(METHODS,[base,one,multi,truth]))
        banks={k:manifold(v,GRID) for k,v in models.items()}
        for j,snr in enumerate((-8,-2,4,10)):
            for i in range(6):
                rr=np.random.default_rng(np.random.SeedSequence([seed,d,j,i,2]))
                theta=float(rr.uniform(-65,65)); echo=float(np.clip(theta+rr.choice([-1,1])*rr.uniform(17,33),-73,73))
                for scenario in ("single","coherent_echo"):
                    p=pilots(rr,128)
                    if scenario=="single":
                        y=capture(rr,truth,[theta],p[:,None],snr)
                    else:
                        y=capture(rr,truth,[theta,echo],np.stack([p,.76*np.exp(1j*rr.uniform(-np.pi,np.pi))*p],axis=1),snr)
                    cov=covariance(y)
                    for alg in ALGOS:
                        spectra={}
                        for method in METHODS:
                            spec=spectrum(cov,banks[method],alg)
                            pred=peaks(spec,GRID)[0]
                            rows.append((name,d,j*6+i,snr,scenario,alg,method,theta,pred,abs(theta-pred)))
                            if d==0 and j==2 and i==1 and alg=="music" and scenario=="single":
                                spectra[method]=(10*np.log10(np.maximum(spec/spec.max(),1e-8))).round(5).tolist()
                        if spectra:
                            np.savez_compressed(output/"example.npz",iq=y,cal_angles=angles,cal_iq=np.asarray(xb),
                                                cal_pilots=np.asarray(pb))
                            example={"target_deg":theta,"snr_db":snr,"grid":GRID.tolist(),"spectra":spectra}
    with (output/"trials.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["split","device","case","snr_db","scenario","algorithm","method","true_deg","estimated_deg","absolute_error_deg"])
        w.writerows(rows)
    groups=defaultdict(list)
    for _,d,_,snr,scenario,alg,method,theta,pred,err in rows:
        groups[snr,scenario,alg,method].append((d,theta,pred,err))
    summary=[]
    bootstrap=np.random.default_rng(60318)
    sample=bootstrap.integers(0,count,size=(750,count))
    for (snr,scenario,alg,method),group in groups.items():
        values=np.array(group)
        err=values[:,-1]
        row=dict(snr=snr,scenario=scenario,algorithm=alg,method=method,n=len(err),
                 rmse=float(np.sqrt(np.mean(err**2))),median=float(np.median(err)),
                 p90=float(np.quantile(err,.90)),failure_rate=float(np.mean(err>5)))
        base_vals=np.array(groups[snr,scenario,alg,"uncalibrated"])[:,-1]
        # Resample by device to avoid treating trials on one fixed array as independent.
        difference=(base_vals-err).reshape(count,6)
        resampled=np.mean(difference.mean(axis=1)[sample],axis=1)
        row["mean_paired_improvement_ci95"]=np.quantile(resampled,[.025,.975]).round(5).tolist()
        summary.append(row)
    info=dict(split=name,seed=seed,devices=count,captures=len(rows)//(len(METHODS)*len(ALGOS)),estimate_count=len(rows),
              geometry_rmse_median_lambda=float(np.median(per_device)),summary=summary,example=example)
    (output/"summary.json").write_text(json.dumps(info,allow_nan=False,separators=(",",":"))+"\n",encoding="utf-8")
    print(f"{count} devices, {info['captures']} capture instances, {len(rows)} estimates ({name})")


def analyze(path, algorithm, angle_bias=None):
    with np.load(path,allow_pickle=False) as d:
        y=iq_matrix(d["iq"])
        base=nominal(y.shape[1])
        a=np.asarray(d["cal_angles"],float)
        if angle_bias is not None:
            b=np.asarray(angle_bias,float)
            if b.shape not in {(1,),a.shape} or not np.isfinite(b).all():
                raise ValueError("angle bias needs one value or one per calibration capture")
            a=a+b
        one,multi=fit_pair(base,a,d["cal_iq"],d["cal_pilots"])
    cov=covariance(y)
    result={}
    for name,mod in zip(METHODS[:3],[base,one,multi]):
        result[name]=peaks(spectrum(cov,manifold(mod,GRID),algorithm),GRID)[0]
    print(json.dumps(dict(algorithm=algorithm,calibration_labels_deg=a.tolist(),estimate_deg=result,positions_wavelength=multi.positions.tolist()),indent=2))


def main():
    p=argparse.ArgumentParser(description="ArrayCal Lab · array calibration")
    sub=p.add_subparsers(dest="cmd",required=True)
    b=sub.add_parser("bench");b.add_argument("directory",type=Path);b.add_argument("--split",choices=("dev","holdout"),default="holdout")
    a=sub.add_parser("analyze");a.add_argument("capture",type=Path);a.add_argument("--algorithm",choices=ALGOS,default="music");a.add_argument("--cal-angle-bias",type=float,nargs="+",help="deliberately change angle labels without changing IQ")
    args=p.parse_args()
    try:
        if args.cmd=="bench":
            args.directory.mkdir(parents=True,exist_ok=True);bench(args.directory,args.split)
        else:
            analyze(args.capture,args.algorithm,args.cal_angle_bias)
    except (OSError,ValueError,KeyError) as exc:
        p.exit(2,f"arraycal: {exc}\n")

if __name__=="__main__":
    main()
