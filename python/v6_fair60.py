"""v6_fair60.py - Task 1: fair continuous-margin benchmark on 60 paired seeds (7000..7059) for c=0,2,4, corrected truth (delta=1e-9), B=30, block 20.
Methods: single binary, single continuous margin (raw), single continuous margin (factor-adjusted), bag-only, FA-RMLM-Bag. Saves frequency matrices (for calibration and cycle checks).
Usage: python v6_fair60.py --start 0 --stop 30   (two processes: 0-30 and 30-60)"""
import argparse, os, time
import numpy as np, pandas as pd
from rmlm.fast_lib import *
from factor_robust import resid_losses
from consensus_order import mbb
from v5_bench import margin_matrix, sim_add_oracle
from v6_common import *
from baselines_bench import mat

def freqs(X, B, seed, L=20):
    rng = np.random.default_rng(seed); d = X.shape[1]; n = len(X); F = np.zeros((d, d))
    for _ in range(B):
        for (j, i) in pipeline(mbb(X, L, rng), 1.3, 0.1, int(.11 * n), int(.04 * n), 0.1)[0]: F[j, i] += 1
    return F / B
def main():
    p = argparse.ArgumentParser(); p.add_argument("--start", type=int, default=0); p.add_argument("--stop", type=int, default=60); p.add_argument("--B", type=int, default=30); a = p.parse_args(); out = "../results/v6/fair60"; os.makedirs(out + "/freq", exist_ok=True); d, n = 30, 2285
    for c in (0.0, 2.0, 4.0):
        f = f"{out}/fair60_c{c:g}_{a.start}_{a.stop}.csv"; rows = pd.read_csv(f).to_dict("records") if os.path.exists(f) else []; done = {r["rep"] for r in rows}
        for rep in range(a.start, a.stop):
            if rep in done: continue
            t0 = time.time(); seed = 7000 + rep
            if c > 0: X, A, u, Mf = sim_add_oracle(d, n, 0.1, c, seed)
            else: X, A, _ = simulate_rmlm(d, n, 0.1, seed=seed)
            truth = hard_threshold_dag(A, TRUTH_DELTA); Xa = resid_losses(X); S = {}; ed = {}
            e0, A0, _ = pipeline(X, 1.3, 0.1, int(.11 * n), int(.04 * n), 0.1); S["single_binary"] = mat(e0, d); S["single_cont_margin"] = margin_matrix(A0)[0]; ed["single_binary"] = ed["single_cont_margin"] = e0
            ea, Aa, _ = pipeline(Xa, 1.3, 0.1, int(.11 * n), int(.04 * n), 0.1); S["fa_single_cont_margin"] = margin_matrix(Aa)[0]; ed["fa_single_cont_margin"] = ea
            S["bag"] = freqs(X, a.B, 7 + rep); S["fa_bag"] = freqs(Xa, a.B, 7 + rep); np.savez_compressed(f"{out}/freq/c{c:g}_rep{rep}.npz", bag=S["bag"], fa_bag=S["fa_bag"], truth=mat(truth, d))
            for m, M in S.items():
                e = ed.get(m, edge_set(M, 0.5)); ap, apk = ap_scores(M, truth, d); P, R, F, SHD = prf_shd(e, truth); cyc = (not is_acyclic(e, d)) if m in ("bag", "fa_bag") else False
                rows.append(dict(c=c, rep=rep, seed=seed, method=m, AP_dir=ap, AP_skel=apk, precision=P, recall=R, F1=F, SHD=SHD, n_edges=len(e), cyclic_at_0p5=cyc, cyclic_at_0p7=(not is_acyclic(edge_set(M, .7), d)) if m in ("bag", "fa_bag") else False, n_truth=len(truth), runtime_s=round(time.time() - t0, 2)))
            pd.DataFrame(rows).to_csv(f, index=False); print(c, rep, round(time.time() - t0), "s", flush=True)
if __name__ == "__main__":
    main()
