import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from arraycal.core import manifold, nominal
from arraycal.sensitivity import phase_check, experiment

root=Path(__file__).resolve().parents[1]/"evidence"


class AngleExperiment(unittest.TestCase):
    def test_hold_observations_constant_across_18_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            data=root/"angle-trials.csv"
            if not data.is_file():
                base=Path(directory)
                experiment(base)
                data=base/"angle-trials.csv"
            with open(data,newline="",encoding="utf-8") as f:
                rows=list(csv.DictReader(f))
        targets={}
        cells=set()
        for r in rows:
            k=(r["device"],r["case"])
            v=r["true_deg"]
            self.assertEqual(targets.setdefault(k,v),v)
            cell=(k,r["cal_snr_db"],r["plan"])
            self.assertNotIn(cell,cells);cells.add(cell)
        self.assertEqual(len(targets),384)
        self.assertEqual(len(cells),6912)

    def test_probe_detects_phase_disagreement(self):
        model=nominal()
        p=np.array([1,-1,1j,-1j])
        iq=p[:,None]*manifold(model,[33]).T
        err,warn=phase_check(model,33,iq,p)
        self.assertAlmostEqual(err,0)
        err,warn=phase_check(model,35,iq,p)
        self.assertTrue(warn)
        self.assertGreater(err,10)

    def test_released_angle_metrics_and_small_replay(self):
        s=json.loads((root/"angle-summary.json").read_text(encoding="utf-8"))
        r={(x["plan"],x["cal_snr_db"]):x for x in s["summary"]}
        self.assertLess(r["wide",19]["rmse_deg"],.3)
        self.assertGreater(r["shift2",19]["rmse_deg"],1.6)
        self.assertEqual(r["shift2",19]["probe_warning_count"],48)
        self.assertEqual(r["wide",19]["probe_warning_count"],0)
        with tempfile.TemporaryDirectory() as tmp:
            replay=experiment(Path(tmp),8,160)
            self.assertEqual(replay["evaluations"],1152)
