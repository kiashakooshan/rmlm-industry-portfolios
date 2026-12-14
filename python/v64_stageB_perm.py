"""v64_stageB_perm.py - Stage B (partial, coefficient stage only): fixed generation sets, coupled node permutations and row permutations for the pair-increment candidate.
Generation-stage equivariance is NOT tested (the R order itself is label-dependent). Streams: v62_ids.stream(root, 'v64_col_perm'|'v64_row_perm', rep)."""
import sys, json, glob, os, numpy as np, pandas as pd
sys.path.insert(0, "rmlm"); sys.path.insert(0, ".")
import v62_ids as I, v63_reference as R, v64_pair_increment as P
import v64_stageA as SA
FIX = sys.argv[1]; OUT = sys.argv[2]; rows = []
def case(name, X, groups, k, root):
    F = R.frechet_reference(X); n, d = F.shape; base = P.run(F, k, groups, 0.1)
    for rep in range(2):
        p = I.stream(root, "v64_col_perm", rep).permutation(d); inv = np.argsort(p); gp = [[int(inv[v]) for v in G] for G in groups]
        rp = I.stream(root, "v64_row_perm", rep).permutation(n)
        for kind, Fp, gg, back in (("column", F[:, p], gp, True), ("row", F[rp], groups, False), ("column+row", F[rp][:, p], gp, True)):
            r = P.run(Fp, k, gg, 0.1)
            B = r["B"][np.ix_(inv, inv)] if back else r["B"]; unc = r["uncertain"][np.ix_(inv, inv)] if back else r["uncertain"]
            mapE = lambda E: {(int(p[a]), int(p[b])) for (a, b) in E} if back else set(E)
            rows.append(dict(case=name, root_stream=root, rep=rep, kind=kind, k=k, max_abs_dB=float(np.abs(B - base["B"]).max()), same_tail_count=bool(r["n_tail"] == base["n_tail"]),
                             same_raw_edges=bool(mapE(r["edges_raw"]) == base["edges_raw"]), same_guarded_edges=bool(mapE(r["edges_guarded"]) == base["edges_guarded"]), same_abstention_mask=bool(np.array_equal(unc, base["uncertain"])),
                             passed=bool(np.abs(B - base["B"]).max() <= 1e-12 and mapE(r["edges_raw"]) == base["edges_raw"] and mapE(r["edges_guarded"]) == base["edges_guarded"] and np.array_equal(unc, base["uncertain"]) and r["n_tail"] == base["n_tail"])))
cases = pd.read_csv(f"{FIX}/inputs/cases.csv")
for gid in range(10000, 10020):
    X = pd.read_csv(f"{FIX}/inputs/pool_{gid}.csv").to_numpy(); case(f"pool_{gid}", X, SA.r_groups(FIX, gid), 91, gid)
i = 0
for _, c in cases[cases.kind == "hand"].iterrows():
    if c.order_mode != "known": continue          # known generation sets (the inferred-order path is the label-dependent R stage)
    X = pd.read_csv(f"{FIX}/inputs/{c.input_path}").to_numpy(); G = pd.read_csv(f"{FIX}/inputs/{c.known_groups_path}")
    cols = G.columns.tolist(); gcol = [x for x in cols if "gen" in x.lower()][0]; ncol = [x for x in cols if "node" in x.lower()][0]
    groups = [grp[ncol].dropna().astype(int).tolist() for _, grp in G.groupby(gcol, sort=True) if grp[ncol].notna().any()]
    try: case(c.case_id, X, groups, int(c.k2), 30200 + i)
    except Exception as ex: rows.append(dict(case=c.case_id, kind="ALL", passed=False, note=f"FAILED {type(ex).__name__}: {str(ex)[:100]}"))
    i += 1
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/V64_PERMUTATION_CHECKS.csv", index=False)
print(df.groupby(df.case.str.startswith("pool_")).passed.agg(["sum", "count"])); print(df[~df.passed.astype(bool)].head(20).to_string())
