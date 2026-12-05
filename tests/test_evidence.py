import csv
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from arraycal.core import select_angle
from arraycal.lab import GRID, fit_pair, bench
from arraycal.core import nominal

root=Path(__file__).resolve().parents[1]/"evidence"


class Evidence(unittest.TestCase):
    def test_pairing_covers_all_modes_and_reported_accuracy(self):
        sums=defaultdict(list); identities=defaultdict(dict)
        with TemporaryDirectory() as directory:
            data=root/"trials.csv"
            if not data.is_file():
                base=Path(directory)
                bench(base,"holdout")
                data=base/"trials.csv"
            with open(data,encoding="utf-8",newline="") as f:
                for r in csv.DictReader(f):
                    capture=tuple(r[k] for k in ("device","case","snr_db","scenario"))
                    k=(r["algorithm"],r["method"])
                    assert k not in identities[capture]
                    true,pred,err=(float(r[a]) for a in ("true_deg","estimated_deg","absolute_error_deg"))
                    self.assertAlmostEqual(err,abs(true-pred),places=11)
                    identities[capture][k]=true
                    if r["scenario"]=="single" and r["snr_db"]=="4" and r["algorithm"]=="music":
                        sums[r["method"]].append(err)
        self.assertEqual(len(identities),2304)
        self.assertTrue(all(len(v)==12 and len(set(v.values()))==1 for v in identities.values()))
        rmse=lambda m:np.sqrt(np.mean(np.square(sums[m])))
        self.assertEqual(len(sums["multi_beacon"]),288)
        self.assertLess(rmse("multi_beacon"),.25)
        self.assertGreater(rmse("uncalibrated"),7)

    def test_saved_case_uses_only_calibration_iq_and_pilots(self):
        s=json.loads((root/"summary.json").read_text(encoding="utf-8"))
        with np.load(root/"example.npz",allow_pickle=False) as u:
            _,fit_model=fit_pair(nominal(u["iq"].shape[1]),u["cal_angles"],u["cal_iq"],u["cal_pilots"])
            estimated=select_angle(u["iq"],fit_model,GRID,"music")
        self.assertLess(abs(estimated-s["example"]["target_deg"]),.5)
