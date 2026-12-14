"""v62_fair60_rescore.py - tie-aware rescoring of the V6 fair60 benchmark (legacy results untouched).
bag/fa_bag: from the 180 stored frequency NPZs (verified: legacy AP recomputed from NPZ == stored legacy CSV).
single-run methods: scores were not saved -> regenerated with the identical seeds/code path (7000+rep), verified against stored legacy AP; truth verified against NPZ truth."""
import numpy as np, pandas as pd, sys
from rmlm.fast_lib import *
from factor_robust import resid_losses
from v5_bench import margin_matrix, sim_add_oracle
from v6_common import ap_scores as legacy_ap, TRUTH_DELTA
from baselines_bench import mat
import v62_metrics as VM
O = "../results/v6/fair60/"; OUT = "../results/v62/fair60/"; import os; os.makedirs(OUT, exist_ok=True)
raw = pd.read_csv(O + "fair60_raw_all.csv"); d, n = 30, 2285; rows = []; chk = []
def tie_ap(M, T):
    return VM.directed_ap(M, T), VM.skeleton_ap(M, T, "max")
store = {}
for c in (0.0, 2.0, 4.0):
    for rep in range(60):
        z = np.load(f"{O}freq/c{c:g}_rep{rep}.npz"); T = z["truth"].astype(bool); seed = 7000 + rep
        S = {"bag": z["bag"], "fa_bag": z["fa_bag"]}
        if c > 0: X, A, u, Mf = sim_add_oracle(d, n, 0.1, c, seed)
        else: X, A, _ = simulate_rmlm(d, n, 0.1, seed=seed)
        truth = hard_threshold_dag(A, TRUTH_DELTA); assert (mat(truth, d).astype(bool) == T).all(), ("truth mismatch", c, rep)
        Xa = resid_losses(X)
        e0, A0, _ = pipeline(X, 1.3, 0.1, int(.11 * n), int(.04 * n), 0.1); S["single_binary"] = mat(e0, d); S["single_cont_margin"] = margin_matrix(A0)[0]
        ea, Aa, _ = pipeline(Xa, 1.3, 0.1, int(.11 * n), int(.04 * n), 0.1); S["fa_single_cont_margin"] = margin_matrix(Aa)[0]
        for m, M in S.items():
            lg, lgs = legacy_ap(M, truth, d); ta, tas = tie_ap(M, T)
            s = raw[(raw.c == c) & (raw.rep == rep) & (raw.method == m)].iloc[0]
            chk.append(dict(c=c, rep=rep, method=m, d_legacy_dir=abs(lg - s.AP_dir), d_legacy_skel=abs(lgs - s.AP_skel)))
            rows.append(dict(c=c, rep=rep, method=m, AP_dir_legacy=s.AP_dir, AP_skel_legacy=s.AP_skel, AP_dir_tieaware=ta, AP_skel_tieaware=tas, source="npz" if m in ("bag", "fa_bag") else "regenerated"))
        store[(c, rep)] = S
    print("c", c, "done", flush=True)
df = pd.DataFrame(rows); chk = pd.DataFrame(chk); df.to_csv(OUT + "fair60_per_rep_tieaware.csv", index=False); chk.to_csv(OUT + "fair60_legacy_reproduction_check.csv", index=False)
np.savez_compressed(OUT + "fair60_scores.npz", **{f"c{c:g}_rep{r}_{m}": M for (c, r), S in store.items() for m, M in S.items()})
print("max |legacy recomputed - stored|:", chk.groupby("method")[["d_legacy_dir", "d_legacy_skel"]].max().to_string())
# summary + paired CIs
rng = np.random.default_rng(62_0000 + 7); out = []
def boot(x): 
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)]; return np.percentile(b, [2.5, 97.5])
for c in (0.0, 2.0, 4.0):
    P = {k: df[(df.c == c)].pivot(index="rep", columns="method", values=k) for k in ("AP_dir_legacy", "AP_dir_tieaware", "AP_skel_legacy", "AP_skel_tieaware")}
    for m in P["AP_dir_tieaware"].columns:
        out.append(dict(c=c, kind="mean", a=m, b="", **{k: P[k][m].mean() for k in P}))
    for a, b in (("fa_bag", "bag"), ("fa_bag", "fa_single_cont_margin"), ("fa_bag", "single_cont_margin"), ("fa_single_cont_margin", "single_cont_margin"), ("fa_bag", "single_binary")):
        r = dict(c=c, kind="paired_diff", a=a, b=b)
        for k in P:
            x = (P[k][a] - P[k][b]).values; lo, hi = boot(x); r[k] = x.mean(); r[k + "_lo"] = lo; r[k + "_hi"] = hi
        out.append(r)
res = pd.DataFrame(out); res.to_csv("../results/v62/FAIR60_TIEAWARE.csv", index=False)
pd.set_option("display.width", 250); print(res[res.kind == "mean"][["c", "a", "AP_dir_legacy", "AP_dir_tieaware", "AP_skel_legacy", "AP_skel_tieaware"]].round(3).to_string())
print(res[res.kind == "paired_diff"][["c", "a", "b", "AP_dir_tieaware", "AP_dir_tieaware_lo", "AP_dir_tieaware_hi", "AP_dir_legacy"]].round(3).to_string())
