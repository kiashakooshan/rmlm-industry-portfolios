"""v64_stageA.py - Stage A (old 20 roots only), TRUTH-FREE diagnostics. Frozen protocol: results/v64/V64_CONFIG.json. No new data generated; truth edges are NOT available in this container so F1/AP/FP/FN are not computed.
Usage: python v64_stageA.py --fixtures /tmp/claude-0/reffix --out ../results/v64 [--workers 2]"""
import argparse, json, os, sys, time, hashlib, traceback
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "rmlm"); sys.path.insert(0, ".")
import rmlm.fast_lib as FL
import v63_reference as R
import v64_pair_increment as P
N2, K1, K2, DELTA, A_, EPS = 2285, 251, 91, 0.1, 1.3, 0.1
KS = (91, 180, 360)

def r_groups(fix, gid):
    g = pd.read_csv(f"{fix}/expected_R/pool_{gid}/generations.csv").sort_values(["generation", "within_generation"])
    return [grp["node"].dropna().astype(int).tolist() for _, grp in g.groupby("generation", sort=True) if grp["node"].notna().any()]

def diag_stats(A, B=None):
    Af = np.where(np.isfinite(A), A, 0.0); d = len(A); out = dict(n_zero_diag=int(np.sum(np.diag(Af) == 0)), n_small_diag_1e6=int(np.sum(np.diag(Af) <= 1e-6)), n_small_diag_1e3=int(np.sum(np.diag(Af) <= 1e-3)),
        n_zero_rows=int(np.sum(~(np.isfinite(A).all(axis=1)) | (np.abs(Af).sum(axis=1) == 0))), min_row_norm=float(np.min(np.sqrt((Af ** 2).sum(axis=1)))), max_row_norm=float(np.max(np.sqrt((Af ** 2).sum(axis=1)))))
    out["n_negative_signed"] = int(np.sum(B < 0)) if B is not None else None; out["n_negative_signed_diag"] = int(np.sum(np.diag(B) < 0)) if B is not None else None
    out.update(P.closure_diagnostics(A)); return out

def job(args):
    gid, fix = args; X = pd.read_csv(f"{fix}/inputs/pool_{gid}.csv").to_numpy(); rows = []; arrays = {}; groups = r_groups(fix, gid); fails = []
    def add(method, edges=None, A=None, B=None, runtime=None, status="OK", extra=None, guarded=None):
        r = dict(gid=gid, method=method, status=status, runtime_s=runtime, n_edges=None if edges is None else len(edges), n_generations=len(groups) if method.startswith(("r_", "pair")) else None)
        if A is not None: r.update(diag_stats(A, B)); arrays[f"{method}__A"] = np.asarray(A, float)
        if edges is not None: arrays[f"{method}__edges"] = np.array(sorted(edges), int).reshape(-1, 2)
        if extra: r.update(extra)
        rows.append(r)
    # 1 historical Fast-Phi (full)
    t = time.perf_counter(); e, A, g = FL.pipeline(X, A_, EPS, K1, K2, DELTA); add("historical_fast_phi_full", e, A, None, time.perf_counter() - t, extra=dict(n_generations=len(g)))
    Xf = FL.to_frechet(X)
    # 2 R reference full (python port); failures are failures
    try:
        t = time.perf_counter(); ref = R.reference_pipeline(X, A_, EPS, K1, K2, DELTA); same = [sorted(x) for x in ref["groups"] if len(x)] == [sorted(x) for x in groups]
        add("r_reference_full", ref["edges"], ref["A"], ref["A2_signed"], time.perf_counter() - t, extra=dict(n_generations=len([x for x in ref["groups"] if len(x)]), groups_match_archived_R=bool(same)))
    except Exception as ex:
        add("r_reference_full", status=f"FAILED: {type(ex).__name__}: {str(ex)[:120]}"); fails.append((gid, "r_reference_full", str(ex)[:200]))
    F = R.frechet_reference(X)
    # 3 R order (archived group sets, set semantics -> sorted label order inside group = Fast convention) + Fast coefficients
    t = time.perf_counter(); Af = FL.algorithm2(Xf, [sorted(x) for x in groups], K2); add("r_order_plus_fast_coefficients", FL.hard_threshold_dag(Af, DELTA), Af, None, time.perf_counter() - t)
    # 4 R global sequential / 5 R global groupcut (diagnostic comparators; the groups are R's archived sets)
    for name, fn in (("r_global_sequential", lambda: R.coefficient_reference(F, K2, groups, global_radius=True)), ("r_global_groupcut", lambda: R.groupcut_coefficients(F, K2, groups, global_radius=True))):
        try:
            t = time.perf_counter(); res = fn(); Ar = res["A"]; m = R.margins_reference(Ar, DELTA); add(name, m["edges"], Ar, res["A2_signed"], time.perf_counter() - t)
        except Exception as ex:
            add(name, status=f"FAILED: {type(ex).__name__}: {str(ex)[:120]}"); fails.append((gid, name, str(ex)[:200]))
    # 6/7 candidate raw and guarded (three prespecified common samples)
    for k in KS:
        res = P.run(F, k, groups, DELTA); ex = dict(k2=k, n_tail=res["n_tail"], coverage=res["coverage"], n_unresolved_rows=res["n_unresolved_rows"], n_zero_B_diag=res["n_zero_B_diag"], n_abstained_pairs=int(res["uncertain"].sum()), n_edges_guarded=len(res["edges_guarded"]))
        add(f"pair_increment_raw_k{k}", res["edges_raw"], res["A"], res["B"], res["runtime_seconds"], extra=ex)
        arrays[f"pair_increment_k{k}__uncertain"] = res["uncertain"]; arrays[f"pair_increment_k{k}__edges_guarded"] = np.array(sorted(res["edges_guarded"]), int).reshape(-1, 2)
    return gid, rows, arrays, fails

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fixtures", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=2); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    t0 = time.perf_counter(); gids = list(range(10000, 10020))
    with Pool(a.workers) as p: res = p.map(job, [(g, a.fixtures) for g in gids])
    rows = [r for _, rr, _, _ in res for r in rr]; df = pd.DataFrame(rows); df.to_csv(f"{a.out}/V64_STAGEA_PER_ROOT.csv", index=False)
    arrays = {f"pool_{g}__{k}": v for g, _, arr, _ in res for k, v in arr.items()}; np.savez_compressed(f"{a.out}/V64_STAGEA_ARRAYS.npz", **arrays)
    json.dump([f for _, _, _, ff in res for f in ff], open(f"{a.out}/V64_STAGEA_FAILURES.json", "w"), indent=1)
    wall = time.perf_counter() - t0; json.dump(dict(wall_seconds=wall, cpu_seconds_upper_bound=wall * a.workers, workers=a.workers, python_attempts=len(rows), new_R_calls=0, trained_models=0), open(f"{a.out}/V64_STAGEA_RUNTIME.json", "w"), indent=1)
    print("done", len(rows), "rows; wall", round(wall, 1), "s")
if __name__ == "__main__": main()
