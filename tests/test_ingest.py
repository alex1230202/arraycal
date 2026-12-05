import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from arraycal.capture_fixture import make
from arraycal.ingest import fit_session

class Capture(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"fixture"
        make(self.root)

    def mutate(self,fn):
        p=self.root/"correct.json"
        j=json.loads(p.read_text())
        fn(j)
        p.write_text(json.dumps(j))
        return p

    def test_correct_and_label_error_use_identical_cf32(self):
        valid=fit_session(self.root/"correct.json")
        shifted=fit_session(self.root/"labels-plus2.json")
        self.assertEqual(valid["records"],shifted["records"])
        self.assertEqual(valid["provenance"]["kind"],"synthetic")
        self.assertFalse(valid["independent_probe"]["warning"])
        self.assertLessEqual(abs(-34.5-valid["target"]["calibrated_angle_deg"]),.25)
        self.assertTrue(shifted["independent_probe"]["warning"])
        self.assertIsNone(shifted["target"]["calibrated_angle_deg"])

    def test_duplicate_probe_refused(self):
        p=self.mutate(lambda j: j["probe"].update(iq=j["calibration"][1]["iq"]))
        with self.assertRaisesRegex(ValueError,"distinct"):
            fit_session(p)

    def test_pilot_timing_error_refused(self):
        p=self.mutate(lambda j:j["probe"].update(pilot_start_index=10))
        with self.assertRaisesRegex(ValueError,"coherence"):
            fit_session(p)

    def test_partial_cf32_frame_refused(self):
        p=self.root/"target.cf32"
        p.write_bytes(p.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError,"whole"):
            fit_session(self.root/"correct.json")

    def test_metadata_consistency_requires_coherence(self):
        p=self.mutate(lambda j:j.update(synchronization="independent clocks"))
        with self.assertRaisesRegex(ValueError,"clock"):
            fit_session(p)
