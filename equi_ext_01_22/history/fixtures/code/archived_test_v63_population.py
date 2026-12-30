"""Offline population-algebra tests of the shipped finite-sample module's recursion.

No graph generation, learned fitting, R executable or network is required. The
scaling function is replaced TEMPORARILY in this test process by exact population
scales from the supplied oracle A. This tests recursion algebra, not statistical
estimation or agreement with finite-sample R output.

python test_v63_population.py --fixtures ../fixtures --module ../repair/v63_reference.py --output .
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np


def load_module(path):
    spec = importlib.util.spec_from_file_location("tested_v63_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_valid_groups(A, groups):
    d = len(A)
    labels = {j:t for t,g in enumerate(groups) for j in g}
    if sorted(labels) != list(range(d)):
        return False
    return all(i == j or A[i,j] == 0 or labels[j] < labels[i]
               for i in range(d) for j in range(d))


def population_sigma(A):
    def sigma(F, nodes, k, **kwargs):
        nodes = list(nodes)
        if not nodes:
            return 0.0
        # Node identity comes from a marker matrix, which permits the sequential
        # reference's fixed-order permutation without pretending to simulate X.
        original_nodes = F[0,nodes].astype(int)
        return float(np.sum(np.max(A[original_nodes,:]**2,axis=0),dtype=np.longdouble))
    return sigma


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures",type=Path,required=True)
    parser.add_argument("--module",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    module = load_module(args.module)
    start = time.perf_counter()
    rows=[]
    calls=0
    for path in sorted((args.fixtures/"inputs").glob("hand_*_oracle.npz")):
        with np.load(path,allow_pickle=False) as archive:
            A=archive["A"]
            groups=json.loads(str(archive["groups_json"]))
        assert check_valid_groups(A,groups),path.name
        assert np.all(np.diag(A)>0),path.name
        assert np.allclose(np.sum(A*A,axis=1),1,atol=5e-14),path.name
        marker=np.tile(np.arange(len(A),dtype=float),(2,1))
        with patch.object(module,"sigma_coefficient",population_sigma(A)):
            for name,fn,gg in [
                    ("signed_peer_cut",module.groupcut_coefficients,groups),
                    ("signed_peer_cut_reversed_peers",module.groupcut_coefficients,[g[::-1] for g in groups]),
                    ("signed_sequential_reference",module.coefficient_reference,groups)]:
                result=fn(marker,1,gg)
                calls+=1
                squared=result["A2_signed"]
                max_error=float(np.max(np.abs(squared-A*A)))
                bound=5e-11+5e-10*max(1.0,float(np.max(np.abs(A*A))))
                rows.append(dict(fixture=path.stem.removesuffix("_oracle"),check=name,
                                 assumption="complete_valid_causal_generations",
                                 max_squared_error=max_error,bound=bound,
                                 passed=max_error<=bound,
                                 expected="recover_A_squared",observed_status="executed"))
    # Deliberately invalid groups: chain's ancestor and descendant are placed in
    # one generation. Failure to recover here is EXPECTED, not a false pass.
    path=args.fixtures/"inputs/hand_chain3_oracle.npz"
    with np.load(path,allow_pickle=False) as archive:
        A=archive["A"]
    bad_groups=[list(range(len(A)))]
    assert not check_valid_groups(A,bad_groups)
    marker=np.tile(np.arange(len(A),dtype=float),(2,1))
    with patch.object(module,"sigma_coefficient",population_sigma(A)):
        result=module.groupcut_coefficients(marker,1,bad_groups)
        calls+=1
    max_error=float(np.max(np.abs(result["A2_signed"]-A*A)))
    rows.append(dict(fixture="hand_chain3_invalid_single_generation",check="invalid_group_counterexample",
                     assumption="violated_ancestry_within_generation",
                     max_squared_error=max_error,bound=1e-3,passed=max_error>1e-3,
                     expected="must_NOT_recover_A_squared",observed_status="expected_counterexample"))
    with (args.output/"POPULATION_ALGEBRA_CHECKS.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    manifest=dict(module_sha256=hashlib.sha256(args.module.read_bytes()).hexdigest(),
                  oracle_matrices=len(list((args.fixtures/"inputs").glob("hand_*_oracle.npz"))),
                  oracle_recursion_calls=calls,full_estimator_fits=0,
                  authentic_R_calls=0,new_simulated_datasets=0,passed=sum(r["passed"] for r in rows),
                  checks=len(rows),wall_seconds=time.perf_counter()-start)
    (args.output/"POPULATION_TEST_RECEIPT.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))
    if not all(r["passed"] for r in rows):
        raise SystemExit("Population algebra regression failure; inspect CSV")


if __name__=="__main__":
    main()
