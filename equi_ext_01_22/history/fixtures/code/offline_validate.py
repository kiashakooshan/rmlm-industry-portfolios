"""Validate the portable reference bundle without R, network, or source checkout.

Run from any directory:
    python /path/to/bundle/code/offline_validate.py --output /path/to/replay
The expected six R errors are matched statuses, not silently successful fits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve();output=args.output.resolve()
    if output==root or root in output.parents:
        raise ValueError("Put replay outputs outside the checksummed bundle")
    output.mkdir(parents=True,exist_ok=True)
    checked=0
    for row in (root/"SHA256SUMS.txt").read_text().splitlines():
        digest,name=row.split("  ",1)
        path=root/name
        if not path.resolve().is_relative_to(root):
            raise ValueError("Unsafe manifest path")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError("Checksum mismatch: "+name)
        checked+=1
    # Compile source text in memory, leaving the delivered bundle unchanged.
    for path in (root/"code").glob("*.py"):
        compile(path.read_text(),str(path),"exec")
    env=os.environ.copy();env["PYTHONDONTWRITEBYTECODE"]="1"
    env["OPENBLAS_NUM_THREADS"]="1";env["OMP_NUM_THREADS"]="1"
    commands=[
        [sys.executable,str(root/"code/compare_reference_fixtures.py"),str(root),"--out",str(output/"reference")],
        [sys.executable,str(root/"code/test_v63_population.py"),"--fixtures",str(root),"--module",str(root/"code/v63_reference.py"),"--output",str(output/"population")],
        [sys.executable,str(root/"code/test_v63_scalar_stages.py"),"--fixtures",str(root),"--module",str(root/"code/v63_reference.py"),"--output",str(output/"scalars")],
        [sys.executable,str(root/"code/test_v63_threshold_boundaries.py"),"--fixtures",str(root),"--module",str(root/"code/v63_reference.py"),"--expected",str(root/"threshold_expected_R"),"--output",str(output/"thresholds")]
    ]
    receipts=[]
    for idx,command in enumerate(commands):
        started=time.perf_counter()
        result=subprocess.run(command,cwd=output,env=env,text=True,capture_output=True)
        (output/("step_%d.log"%idx)).write_text(result.stdout+result.stderr)
        receipts.append(dict(step=idx,script=Path(command[1]).name,exit_code=result.returncode,wall_seconds=time.perf_counter()-started))
        if result.returncode:
            (output/"OFFLINE_VALIDATION_RECEIPT.json").write_text(json.dumps(dict(status="FAIL",files_checked=checked,steps=receipts),indent=2)+"\n")
            raise SystemExit("Offline validation failed; see "+str(output/("step_%d.log"%idx)))
    receipt=dict(status="PASS",files_checked=checked,steps=receipts,
                 full_python_pipeline_attempts=49,authentic_R_calls=0,
                 new_simulated_datasets=0,learner_fits=0,
                 module_sha256=hashlib.sha256((root/"code/v63_reference.py").read_bytes()).hexdigest())
    (output/"OFFLINE_VALIDATION_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
