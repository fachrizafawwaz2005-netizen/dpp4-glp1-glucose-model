#!/usr/bin/env python3
"""One command to reproduce every figure, table and number of the paper:  python kode/run_all.py   (~2 min)"""
import subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
for s in ("dpp4_glp1_analysis.py", "sensitivity_analysis.py", "sensitivity_revised.py", "group_space_analysis.py", "topp_comparison.py", "audit_references.py", "consistency_audit.py"):
    print(f"=== {s}", flush=True)
    r = subprocess.run([sys.executable, str(here / s)], cwd=here.parent, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:]); sys.exit(f"FAILED: {s}")
print("all scripts finished; figures/ and results/ regenerated")
