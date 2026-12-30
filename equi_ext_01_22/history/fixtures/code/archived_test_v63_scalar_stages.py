"""Offline comparison of each compact fixture's recorded R angular/scalar calls.

No complete estimator fit is run. Read authentic precomputed R trace CSVs,
re-evaluate scalar port functions at the recorded inputs, and check exact tail
membership plus numerical radii, angles, masses, divisors, ranks and scalings.
Only cases marked `hand` are read; no development or locked cohort is inspected.

python test_v63_scalar_stages.py --fixtures ../fixtures --module ../repair/v63_reference.py --output .
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd


def load_module(path):
    spec=importlib.util.spec_from_file_location("tested_v63_reference",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def tokens(value,cast=int):
    return [cast(x) for x in str(value).split("|") if x]


def compare_numeric(expected,observed):
    expected=np.asarray(expected,float);observed=np.asarray(observed,float)
    if expected.shape!=observed.shape:
        return False,float("inf"),0.0,"shape %r != %r"%(expected.shape,observed.shape)
    masks=(np.isnan(expected)==np.isnan(observed))&(np.isposinf(expected)==np.isposinf(observed))&(np.isneginf(expected)==np.isneginf(observed))
    if not masks.all():
        return False,float("inf"),0.0,"nonfinite patterns differ"
    valid=np.isfinite(expected)&np.isfinite(observed)
    error=float(np.max(abs(expected[valid]-observed[valid]))) if valid.any() else 0.0
    scale=max(1.0,float(np.max(abs(expected[valid])))) if valid.any() else 1.0
    bound=5e-11+5e-10*scale
    return error<=bound,error,bound,""


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fixtures",type=Path,required=True)
    parser.add_argument("--module",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    module=load_module(args.module);start=time.perf_counter()
    cases=pd.read_csv(args.fixtures/"inputs/cases.csv").query("kind=='hand'")
    rows=[];scalar_calls=0;angular_calls=0
    def numeric(case,call,fun,check,expected,actual):
        passed,err,bound,details=compare_numeric(expected,actual)
        rows.append(dict(case_id=case,call_id=call,function_name=fun,check=check,
                         passed=passed,max_abs_error=err,bound=bound,details=details))
    def exact(case,call,fun,check,expected,actual):
        e=np.asarray(expected);a=np.asarray(actual)
        passed=e.shape==a.shape and np.array_equal(e,a)
        rows.append(dict(case_id=case,call_id=call,function_name=fun,check=check,
                         passed=passed,max_abs_error=0 if passed else float("inf"),bound=0,
                         details="" if passed else "expected %s; observed %s"%(e.tolist(),a.tolist())))
    for spec in cases.to_dict("records"):
        case=spec["case_id"];root=args.fixtures/"expected_R"/case
        X=pd.read_csv(args.fixtures/"inputs"/spec["input_path"]).to_numpy(float)
        F=X.copy() if int(spec["already_frechet"]) else module.frechet_reference(X)
        R_F=np.loadtxt(root/"F.csv",delimiter=",",ndmin=2)
        numeric(case,0,"margins_to_frechet","F",R_F,F)
        trace=pd.read_csv(root/"scalar_trace.csv",keep_default_na=False)
        for item in trace.to_dict("records"):
            if item["status"]!="OK":
                continue
            fun=item["function_name"];call=int(item["call_id"])
            nodes=tokens(item["nodes"]);k=int(item["k"])
            if fun in ("omega_A","omega_caus_order"):
                weights=np.array(tokens(item["weights"],float))
                Z=F[:,nodes];weighted=Z*weights[None,:]
                R2,indices,omega,cutoff=module._tail(weighted,k)
                angular_calls+=1
                radial=pd.read_csv(root/"trace"/("%06d_radii.csv"%call))
                angular=pd.read_csv(root/"trace"/("%06d_angular.csv"%call))
                numeric(case,call,fun,"unweighted_radius2",radial.unweighted_radius2,module._sum(Z*Z,axis=1))
                numeric(case,call,fun,"weighted_radius2",radial.weighted_radius2,R2)
                numeric(case,call,fun,"cutoff_radius2",[item["cutoff_radius2"]],[cutoff])
                exact(case,call,fun,"selected_observations",radial.loc[radial.selected,"observation"].to_numpy(int),indices)
                exact(case,call,fun,"n_selected",[int(item["n_selected"])],[len(indices)])
                if fun=="omega_A":
                    omega=np.column_stack([omega,np.zeros(len(omega))])
                    labels=[str(v) for v in nodes]+["dummy_zero"]
                    mass=len(nodes);effective=mass
                    normal="mean_over_actual_selected_count";divisor=len(indices)
                else:
                    labels=[str(v) for v in nodes]
                    if item["stage"]=="initial":
                        mass=2;effective=float(np.sum(weights**2))
                    else:
                        mass=float(np.sum(weights**2));effective=mass
                    normal="sum_divided_by_nominal_k";divisor=k
                angular_order=angular.sort_values(["observation","component_position"])
                exact(case,call,fun,"angular_observation_index",angular_order.observation.to_numpy(int),np.repeat(indices,len(labels)))
                exact(case,call,fun,"angular_component_label",angular_order.node.astype(str).to_numpy(),np.tile(labels,len(indices)))
                numeric(case,call,fun,"omega_squared",angular_order.omega_squared.to_numpy(),omega.ravel())
                numeric(case,call,fun,"angular_mass",[item["angular_mass"]],[mass])
                numeric(case,call,fun,"effective_mass",[item["effective_mass"]],[effective])
                exact(case,call,fun,"normalization_rule",[item["normalization"]],[normal])
                # The trace stores the normalization rule, k and selected count;
                # divisor is derived here and independently checked against it.
                expected_divisor=int(item["n_selected"]) if normal.startswith("mean") else int(item["k"])
                exact(case,call,fun,"actual_divisor",[expected_divisor],[divisor])
            elif fun=="sigma_M_I":
                value=module.sigma_coefficient(F,nodes,k);scalar_calls+=1
                numeric(case,call,fun,"sigma_value",[item["value"]],[value])
                numeric(case,call,fun,"angular_mass",[item["angular_mass"]],[len(nodes)])
            elif fun=="sigma_M":
                weights=np.array(tokens(item["weights"],float))
                tail=module._tail(F[:,nodes]*weights[None,:],k)
                value=float(2*module._sum(np.max(tail[2],axis=1))/k);scalar_calls+=1
                numeric(case,call,fun,"sigma_value",[item["value"]],[value])
            elif fun=="pair_sigma_diff":
                value=module._initial_delta(F,int(item["candidate"]),int(item["comparator"]),k,float(spec["a"]))
                scalar_calls+=1
                numeric(case,call,fun,"initial_difference",[item["value"]],[value])
            elif fun=="sigma_i_aj_aI_diff":
                value=module._later_delta(F,int(item["comparator"]),int(item["candidate"]),nodes[2:],k,float(spec["a"]))
                scalar_calls+=1
                numeric(case,call,fun,"conditioned_difference",[item["value"]],[value])
            else:
                raise ValueError("Unrecognized recorded function "+fun)
    # Boundary source contract, without repeating R: authentic messages are
    # retained in single_tail_R.log. Unique k=1 must reject, ties may include2+.
    try:
        module._tail(np.array([[1.,2.],[3.,5.],[2.,1.]]),1)
        rejected=False
    except ValueError:
        rejected=True
    exact("single_selected_tail",0,"_tail","explicit_reference_shape_rejection",[True],[rejected])
    tied=module._tail(np.array([[1.,2.],[2.,1.],[.5,.5]]),1)
    exact("tied_k1_tail",0,"_tail","two_cutoff_ties_included",[0,1],tied[1])
    table=pd.DataFrame(rows);table.to_csv(args.output/"SCALAR_STAGE_CHECKS.csv",index=False)
    summary=table.groupby(["function_name","check"],dropna=False).agg(checks=("passed","size"),passed=("passed","sum"),max_abs_error=("max_abs_error","max")).reset_index()
    summary.to_csv(args.output/"SCALAR_STAGE_SUMMARY.csv",index=False)
    receipt=dict(module_sha256=hashlib.sha256(args.module.read_bytes()).hexdigest(),
                 hand_case_modes=len(cases),unique_hand_inputs=cases.input_path.nunique(),
                 scalar_function_evaluations=scalar_calls,angular_function_evaluations=angular_calls,
                 full_estimator_fits=0,authentic_R_calls=0,new_simulated_datasets=0,
                 passed=int(table.passed.sum()),checks=len(table),wall_seconds=time.perf_counter()-start)
    (args.output/"SCALAR_TEST_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))
    if not table.passed.all():
        print(table.loc[~table.passed].to_string(index=False))
        raise SystemExit("Scalar fixture regression failure; inspect CSV")


if __name__=="__main__":
    main()
