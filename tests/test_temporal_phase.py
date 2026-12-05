from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arraycal.ingest import fit_session,temporal_phase_audit
from arraycal.phase_fixture import create


class PhaseLock(unittest.TestCase):
    def test_end_to_end_relative_vs_common_phase_step(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"experiment"
            create(p)
            a,b,c=(fit_session(p/x) for x in ("correct.json","relative-step.json","common-step.json"))
            self.assertEqual([a["temporal_phase_warning"],b["temporal_phase_warning"],c["temporal_phase_warning"]],
                             [False,True,False])
            self.assertFalse(b["independent_probe"]["warning"])
            self.assertIsNone(b["target"]["calibrated_angle_deg"])
            self.assertEqual(a["target"]["calibrated_angle_deg"],c["target"]["calibrated_angle_deg"])
            self.assertGreater(b["records"][0]["minimum_pilot_coherence"],.5)
            self.assertEqual(b["records"][0]["temporal_phase_audit"]["blocks"][0]["warning"],"relative_phase_unstable")

    def test_gradual_relative_drift_warns(self):
        x=np.ones((512,4),complex)
        x[:,2]*=np.exp(1j*np.radians(np.linspace(-26,26,len(x))))
        self.assertTrue(temporal_phase_audit(x,np.ones(len(x)))["warning"])

    def test_silent_block_warns_despite_other_clean_blocks(self):
        x=np.ones((512,4),complex)
        x[128:192,1]=0
        r=temporal_phase_audit(x,np.ones(len(x)))
        self.assertEqual(r["blocks"][2]["warning"],"insufficient_block_coherence")
