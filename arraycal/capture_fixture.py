"""Generate externally formatted CF32 files. These are synthetic, not SDR data."""
import argparse
import json
from pathlib import Path

import numpy as np
from .core import Model
from .ingest import SCHEMA
from .sim import capture,pilots

def make(root):
    root.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(661204)
    x=np.arange(8)*.5+np.array([0,.024,-.011,.044,.013,-.012,.049,.03])
    gain=np.array([1,1.12,.82,1.05,.94,1.02,1.09,.92])*np.exp(1j*np.radians([0,42,-44,35,-18,27,-56,38]))
    a=Model(x,gain)
    def iq_file(name,z):
        (root/name).write_bytes(np.asarray(z,dtype="<c8").tobytes())
    def rec(name,angle,known=True):
        p=pilots(rng,512 if known else 768)
        iq=capture(rng,a,[angle],p[:,None],24 if known else 8)
        if known:
            iq=np.vstack([np.zeros((11,8),complex),iq])
            iq_file(name+"_pilot.cf32",p)
        iq_file(name+".cf32",iq)
        r={"iq":name+".cf32"}
        if known:r.update(angle_deg=angle,pilot=name+"_pilot.cf32",pilot_start_index=11)
        return r
    j=dict(schema=SCHEMA,format="CF32_LE_TMC",provenance={"kind":"synthetic","description":"seeded narrowband simulation, not an SDR recording"},
           synchronization="synthetic-coherent",sample_rate_hz=1e6,carrier_hz=915e6,channels=[f"rx{k}" for k in range(8)],
           positions_wavelength=[k*.5 for k in range(8)],calibration=[rec(f"cal{k}",a) for k,a in enumerate([-58.,0.,58.])],
           probe=rec("probe",33.),test=rec("target",-34.5,known=False))
    def save(name):
        (root/name).write_text(json.dumps(j,indent=2)+"\n",encoding="utf-8")
    save("correct.json")
    for r in j["calibration"]:r["angle_deg"]+=2
    save("labels-plus2.json")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    make(p.parse_args().output)
