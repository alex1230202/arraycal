"""Package the measured benchmark into a standalone local dashboard."""
import json
from pathlib import Path
import sys

if len(sys.argv) not in (3,4):
    raise SystemExit("usage: render.py SUMMARY.json OUTPUT.html [ANGLE-SUMMARY.json]")
src,dst=map(Path,sys.argv[1:3])
raw=json.loads(src.read_text(encoding="utf-8"))
raw["angles"]=json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")) if len(sys.argv)==4 else None
data=json.dumps(raw,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
template=Path(__file__).with_name("template.html").read_text(encoding="utf-8")
dst.write_text(template.replace("%%DATA%%",data),encoding="utf-8")
