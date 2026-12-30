"""Compare portable expected R stages without R or network access."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
import v63_reference as R

def groups_from_csv(path):
    rows=pd.read_csv(path)
    return [[int(v) for v in group.node.dropna()] for _,group in rows.groupby("generation",sort=True)]

def matrix(path):
    return np.loadtxt(path,delimiter=",",ndmin=2)

def numeric_check(actual,expected,ordinary_coefficient=False):
    if actual.shape!=expected.shape:
        return dict(passed=False,error="shape",max_abs=np.nan,tolerance=np.nan)
    finite=np.isfinite(actual)&np.isfinite(expected)
    same_nonfinite=np.array_equal(np.isnan(actual),np.isnan(expected)) and np.array_equal(np.isposinf(actual),np.isposinf(expected)) and np.array_equal(np.isneginf(actual),np.isneginf(expected))
    err=float(np.max(np.abs(actual[finite]-expected[finite]))) if finite.any() else 0.
    scale=max(1.,float(np.max(np.abs(expected[np.isfinite(expected)])))) if np.isfinite(expected).any() else 1.
    tol=1e-8 if ordinary_coefficient else 5e-11+5e-10*scale
    return dict(passed=bool(same_nonfinite and err<=tol),error="",max_abs=err,tolerance=tol)

def run(inputs,expected,output,subset=None):
    cases=pd.read_csv(inputs/"cases.csv").fillna("")
    if subset:
        cases=cases[cases.case_id.isin(subset)]
    output.mkdir(parents=True,exist_ok=True)
    rows=[];statuses=[]
    for row in cases.to_dict("records"):
        case=row["case_id"];exp=expected/case
        if not (exp/"status.csv").exists():
            statuses.append(dict(case_id=case,status="missing_R_output"));continue
        rs=pd.read_csv(exp/"status.csv").iloc[0].to_dict()
        X=pd.read_csv(inputs/row["input_path"]).to_numpy(float)
        kw=dict(a=float(row["a"]),eps=float(row["eps"]),k1=int(row["k1"]),k2=int(row["k2"]),delta=float(row["delta"]))
        if int(row["already_frechet"]):kw["frechet"]=X
        if row.get("order_mode")=="known":kw["groups"]=groups_from_csv(inputs/row["known_groups_path"])
        t=time.perf_counter()
        try:
            p=R.reference_pipeline(X,apply_threshold=False,**kw)
            status="OK"
            exception=""
            try:
                p.update(R.margins_reference(p["A"],kw["delta"]))
            except FloatingPointError as e:
                # Preserve the exported partial reference stages and its error.
                status="ERROR";exception=f"{type(e).__name__}: {e}"
                diagnostic=p["A"].copy()
                off=~np.eye(len(diagnostic),dtype=bool)
                diagnostic[off&np.isnan(diagnostic)]=0.
                h=R.margins_reference(diagnostic,kw["delta"])["H"]
                p["H"]=h;p["margins"]=p["A"]-h
                np.fill_diagonal(p["margins"],0.)
                p["edges"]=None
        except Exception as e:
            p=None;status="ERROR";exception=f"{type(e).__name__}: {e}"
        statuses.append(dict(case_id=case,R_status=rs["status"],Python_status=status,
                             Python_error=exception,python_seconds=time.perf_counter()-t))
        rows.append(dict(case_id=case,stage="execution_status",passed=(status==rs["status"]),
                         error=exception,max_abs=np.nan,tolerance=np.nan))
        if p is None:
            continue
        for key,file,ordinary in [
            ("F","F.csv",False),("A2_ordered_signed","B_ordered.csv",False),
            ("A2_signed","B_mapped.csv",False),("A2_clipped","A2_clipped.csv",False),
            ("A_before_normalization","A_unnormalized.csv",True),("A","A.csv",True),
            ("H","H.csv",False),("margins","margins.csv",False)]:
            rows.append(dict(case_id=case,stage=key,**numeric_check(p[key],matrix(exp/file),ordinary)))
        eg=groups_from_csv(exp/"generations.csv")
        eo=pd.read_csv(exp/"order.csv").node.tolist()
        ep=None
        if (exp/"adjacency.csv").exists():
            eadj=matrix(exp/"adjacency.csv")>0
            ep={(j,i) for i,j in zip(*np.where(eadj))}
        for stage,passed in [
            ("generation_blocks_ordered",[set(g) for g in p["groups"]]==[set(g) for g in eg]),
            ("within_block_and_sink_order",p["order"]==eo),
            ("edge_set_or_matching_unavailable",p["edges"]==ep),
            ("raw_positive_support",np.array_equal(p["A"]>0,matrix(exp/"A.csv")>0))]:
            rows.append(dict(case_id=case,stage=stage,passed=bool(passed),error="",max_abs=np.nan,tolerance=np.nan))
        # Compare actual candidate minima, not merely the resulting partition.
        scorepath=exp/"order_min_scores.csv"
        if row.get("order_mode")!="known" and scorepath.exists():
            sc=pd.read_csv(scorepath)
            stageorder=list(dict.fromkeys(sc.stage))
            for idx,trace in enumerate(p["order_trace"]):
                if idx>=len(stageorder):
                    rows.append(dict(case_id=case,stage=f"order_minima_{idx}",passed=False,error="missing_R_stage",max_abs=np.nan,tolerance=np.nan));continue
                sub=sc[sc.stage==stageorder[idx]]
                actual=np.array([trace["col_min"][int(n)] for n in sub.candidate])
                rows.append(dict(case_id=case,stage=f"order_minima_{idx}",**numeric_check(actual,sub.minimum.to_numpy(float))))
        # Archive Python stages; these also make any mismatch inspectable.
        np.savez_compressed(output/f"{case}.npz",F=p["F"],A=p["A"],A2_signed=p["A2_signed"],
                            margins=p["margins"],groups_json=json.dumps(p["groups"]),
                            edges=np.array(sorted(p["edges"] or []),dtype=int).reshape(-1,2),
                            edge_set_available=p["edges"] is not None)
    df=pd.DataFrame(rows);df.to_csv(output/"REFERENCE_STAGE_CHECKS.csv",index=False)
    pd.DataFrame(statuses).to_csv(output/"REFERENCE_EXECUTION_STATUS.csv",index=False)
    summary=df.groupby("stage").passed.agg(["sum","count"])
    summary.to_csv(output/"REFERENCE_STAGE_SUMMARY.csv")
    print(summary.to_string())
    print("FAILED_CHECKS")
    print(df[~df.passed].to_string(index=False))
    return df

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("fixture_root",type=Path)
    a.add_argument("--out",type=Path)
    a.add_argument("--case",action="append")
    args=a.parse_args()
    out=args.out or args.fixture_root/"python_comparison"
    result=run(args.fixture_root/"inputs",args.fixture_root/"expected_R",out,args.case)
    # A nonzero exit is evidence; the driver never rewrites expected outputs.
    sys.exit(0 if result.passed.all() else 1)
