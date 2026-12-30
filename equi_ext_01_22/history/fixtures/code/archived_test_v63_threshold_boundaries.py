"""Offline R-threshold fixtures and isolated research abstention-guard tests.

python test_v63_threshold_boundaries.py --fixtures ../fixtures --module ../repair/v63_reference.py --expected threshold_expected_R --output .

No complete estimator fit is run. Three additional research-wrapper scenarios
inject fixed coefficient squares in place of its reference core so numerical
guards, not a statistical fitting procedure, are tested independently.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd


def load_module(path):
    spec=importlib.util.spec_from_file_location("tested_v63_reference",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fixtures",type=Path,required=True)
    parser.add_argument("--module",type=Path,required=True)
    parser.add_argument("--expected",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    mod=load_module(args.module);rows=[]
    F=np.array([[1.,2.,3.],[2.,3.,1.],[3.,1.,2.]])
    for name in ("threshold_zero_diagonal","threshold_tiny_diagonal","threshold_valid_small_diagonal"):
        A=pd.read_csv(args.fixtures/"inputs"/(name+".csv")).to_numpy(float)
        R_H=np.loadtxt(args.expected/(name+"_H.csv"),delimiter=",")
        R_W=np.loadtxt(args.expected/(name+"_weighted.csv"),delimiter=",")
        ref=mod.margins_reference(A,.1)
        mask=np.isfinite(R_H)
        passed=np.array_equal(np.isposinf(ref["H"]),np.isposinf(R_H)) and np.allclose(ref["H"][mask],R_H[mask],rtol=5e-10,atol=5e-11)
        rows.append(dict(fixture=name,check="authentic_R_indirect_H",passed=bool(passed),details="H[0,2]="+str(ref["H"][0,2])))
        expected={(j,i) for i in range(3) for j in range(3) if i!=j and R_W[i,j]>0}
        rows.append(dict(fixture=name,check="authentic_R_threshold_edges",passed=ref["edges"]==expected,details=str(sorted(ref["edges"]))))
        mock_core=dict(groups=[[2],[1],[0]],order=[0,1,2],A2_signed=A*A,
                       A2_ordered_signed=A*A,order_trace=[],scaling_trace=[])
        with patch.object(mod,"reference_pipeline",return_value=mock_core):
            safe=mod.research_pipeline(None,frechet=F,k1=2,k2=2,delta=.1)
        below=name!="threshold_valid_small_diagonal"
        rows.append(dict(fixture=name,check="research_invalid_path_abstention",
                         passed=bool(safe["abstention_mask"][0,2])==below,
                         details="pair 2->0 abstains="+str(safe["abstention_mask"][0,2])))
        rows.append(dict(fixture=name,check="public_scores_masked",
                         passed=bool(np.isnan(safe["scores"][safe["abstention_mask"]]).all()
                                     and np.isnan(safe["margins"][safe["abstention_mask"]]).all()
                                     and np.isnan(safe["positive_margins"][safe["abstention_mask"]]).all()),
                         details="masked directed pairs="+str(int(safe["abstention_mask"].sum()))))
        if below:
            rows.append(dict(fixture=name,check="invalid_pair_not_certified_removed",
                             passed=(2,0) not in safe["edges"] and np.isnan(safe["scores"][0,2]),
                             details="unknown score is NaN, not a definite zero"))
    table=pd.DataFrame(rows);table.to_csv(args.output/"THRESHOLD_BOUNDARY_CHECKS.csv",index=False)
    receipt=dict(module_sha256=hashlib.sha256(args.module.read_bytes()).hexdigest(),
                 direct_threshold_python_calls=3,research_guard_mock_scenarios=3,
                 full_estimator_fits=0,new_simulated_datasets=0,authentic_R_calls_during_offline_test=0,
                 expected_R_fixture_provenance="threshold_reference.R executed three mwp_gr_eps calls separately",
                 passed=int(table.passed.sum()),checks=len(table))
    (args.output/"THRESHOLD_TEST_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))
    if not table.passed.all():
        print(table.loc[~table.passed].to_string(index=False))
        raise SystemExit("Threshold boundary regression failed")


if __name__=="__main__":
    main()
