"""Synthetic control/relative phase-step/common phase-step experiment."""
import argparse
import json
from pathlib import Path

import numpy as np

from .capture_fixture import make


def create(root):
    make(root)
    raw=np.frombuffer((root/"cal0.cf32").read_bytes(),dtype="<c8").reshape(-1,8)
    control=json.loads((root/"correct.json").read_text(encoding="utf-8"))
    for name,channels in [("relative-step", [4]),("common-step", list(range(8)))]:
        z=raw.copy()
        start=control["calibration"][0]["pilot_start_index"]
        end=len(z)
        center=(start+end)//2
        z[start:center,channels]*=np.exp(1j*np.deg2rad(-22))
        z[center:end,channels]*=np.exp(1j*np.deg2rad(22))
        (root/(name+".cf32")).write_bytes(z.astype("<c8").tobytes())
        j=json.loads(json.dumps(control))
        j["calibration"][0]["iq"]=name+".cf32"
        (root/(name+".json")).write_text(json.dumps(j,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    create(p.parse_args().output)
