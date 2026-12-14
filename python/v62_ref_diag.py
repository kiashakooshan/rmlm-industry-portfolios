"""v62_ref_diag.py - DIAGNOSTIC ablation (not a candidate for promotion): which departure of RefPhi from Fast-Phi drives the accuracy difference seen on the 20 development graphs?
 V_fast      : historical Fast-Phi (global radius, index-ordered generations, sequential Algorithm 2)
 V_ref       : RefPhi-candidate (equal-loss ranks, LOCAL radii in Alg.1 and 2, order-free generation-aware Alg.2)
 V_glob_alg2 : Fast-Phi generations (global radius, treated as sets) + order-free generation-aware Algorithm 2 with GLOBAL radius
 V_loc_alg2  : Fast-Phi generations + order-free Algorithm 2 with LOCAL radii
 V_locA1_gA2 : RefPhi local-radius generations + order-free Algorithm 2 with GLOBAL radius
All variants use the same k1,k2, delta; NO tuning against truth. Output results/v62/ref_variant_diagnostic.csv"""
import json, numpy as np, pandas as pd
from multiprocessing import Pool
import rmlm.fast_lib as FL, v62_phi as RP
from v61_gen import gen_ml, OUT
def sig_global(F, k):
    R2 = RP.sq_sum(F); idx = np.argsort(-R2, kind="stable")[:k]; d = F.shape[1]
    def sig(nodes, w=None):
        Z = F[:, list(nodes)]; f = (Z * (1.0 if w is None else np.asarray(w)[None, :])).max(axis=1); return float(d * np.mean(f[idx] ** 2 / R2[idx]))
    return sig
def run(gid):
    s = json.loads(str(np.load(f"{OUT}/pool_{gid}.npz", allow_pickle=True)["meta"])); X, T, an, ext, ok = gen_ml(s); n, d = X.shape; k1, k2 = int(.11 * n), int(.04 * n); out = []
    F = RP.frechet_equal_loss(X); fg = [sorted(g) for g in FL.algorithm1(F, 1.3, 0.1, k1)]; lg = RP.algorithm1_fast(F, k1)
    e, A, g = FL.pipeline(X, 1.3, 0.1, k1, k2, 0.1); V = {"V_fast": (e, len(g))}
    V["V_ref"] = (FL.hard_threshold_dag(RP.algorithm2(RP.make_sigma(F, k2), d, lg), 0.1), len(lg))
    V["V_glob_alg2"] = (FL.hard_threshold_dag(RP.algorithm2(sig_global(F, k2), d, fg), 0.1), len(fg)); V["V_loc_alg2"] = (FL.hard_threshold_dag(RP.algorithm2(RP.make_sigma(F, k2), d, fg), 0.1), len(fg)); V["V_locA1_gA2"] = (FL.hard_threshold_dag(RP.algorithm2(sig_global(F, k2), d, lg), 0.1), len(lg))
    for k, (ed, ng) in V.items(): tp = len(ed & T); out.append(dict(graph=f"pool_{gid}", variant=k, n_generations=ng, n_edges=len(ed), n_truth=len(T), precision=tp / max(1, len(ed)), recall=tp / len(T), F1=2 * tp / max(1, len(ed) + len(T))))
    return out
if __name__ == "__main__":
    with Pool(2) as P: rows = [r for rr in P.map(run, range(10000, 10020)) for r in rr]
    D = pd.DataFrame(rows); D.to_csv("../results/v62/ref_variant_diagnostic_per_graph.csv", index=False); S = D.groupby("variant")[["n_generations", "n_edges", "precision", "recall", "F1"]].mean().round(3); S.to_csv("../results/v62/ref_variant_diagnostic.csv"); print(S)
