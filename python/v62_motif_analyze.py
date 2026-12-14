"""Tune on dev motifs, evaluate on held-out challenge motifs; writes PATH_MOTIF_RESULTS.csv (+ paired diffs, per-stratum target-edge table)."""
import os, numpy as np, pandas as pd
import v62_ids as ids
O = os.environ.get("V62_MOTIF_OUT", "../results/v62/maintenance/motif_fixed/")
dev = pd.read_csv(O + "path_motif_fixture_scores_dev.csv"); ch = pd.read_csv(O + "path_motif_fixture_scores_challenge.csv")
fam = lambda s: "exact" if s == "exact" else ("noisy" if s == "noisy" else "sampled")
def pooled(df):
    g = df.groupby("method")[["tp", "n_cand", "n_del", "fp_removed", "ess_removed", "fp_retained", "fn", "shd_dir", "shd_skel", "abstain"]].sum()
    n_ret = g.n_cand - g.n_del; n_ess = g.tp + g.fn
    g["precision"] = g.tp / n_ret.clip(lower=1); g["recall"] = g.tp / n_ess.clip(lower=1); g["f1"] = 2 * g.precision * g.recall / (g.precision + g.recall).replace(0, np.nan)
    return g
def pick(devdf, prefix):
    g = pooled(devdf); g = g[g.index.str.startswith(prefix)]
    # tuned on dev F1; ties -> fewer essential removals, then name order
    g = g.assign(neg_ess=-g.ess_removed).sort_values(["f1", "neg_ess"], ascending=False); return g.index[0]
rows = []; chosen = {}
for stage in ("exact", "noisy", "sampled"):
    d = dev[dev.stage == stage]; c = ch[ch.stage == stage]
    mtau = pick(d, "margin|"); unc = pick(d, "unc|"); chosen[stage] = dict(margin=mtau, unc=unc)
    zr = unc.split("|")[1]; tau = mtau.split("|")[1]
    methods = {"generic": "generic", "transitive_reduction": "transitive_reduction", "margin_tuned": mtau, "unc_tuned": unc,
               "weakest_matched_to_unc": f"weakest_matched|{zr}", "marginrank_matched_to_unc": f"marginrank_matched|{zr}", "weakest_matched_to_margin": f"weakest_matched_tau|{tau}"}
    for coh, df in (("dev", d), ("challenge", c)):
        g = pooled(df)
        for nm, key in methods.items():
            r = g.loc[key]; sub = df[df.method == key]
            rows.append(dict(cohort=coh, stage=stage, method=nm, config=key, n_fixture_runs=len(sub), n_cand=int(r.n_cand), n_deleted=int(r.n_del), fp_removed=int(r.fp_removed), essential_removed=int(r.ess_removed),
                             fp_retained=int(r.fp_retained), fn=int(r.fn), precision=r.precision, recall=r.recall, f1=r.f1, shd_dir=int(r.shd_dir), shd_skel=int(r.shd_skel),
                             coverage=float(sub.coverage.mean()), risk_decided=float(sub.risk.mean()), abstentions=int(r.abstain)))
res = pd.DataFrame(rows)
# paired fixture-level bootstrap of F1 differences on challenge (fixture-run units, 5000 resamples; conditional on tuned rules)
rng = ids.stream(31000, "split", 0); pd_rows = []
for stage in ("exact", "noisy", "sampled"):
    c = ch[ch.stage == stage]; zr = chosen[stage]["unc"].split("|")[1]; tau = chosen[stage]["margin"].split("|")[1]
    def per(key):
        s = c[c.method == key]; return s.groupby("fixture")[["tp", "n_cand", "n_del", "fn", "ess_removed", "fp_removed"]].sum()
    U = per(chosen[stage]["unc"]); comps = {"margin_tuned": per(chosen[stage]["margin"]), "marginrank_matched": per(f"marginrank_matched|{zr}"), "weakest_matched": per(f"weakest_matched|{zr}"), "generic": per("generic"), "transitive_reduction": per("transitive_reduction")}
    fxs = U.index.values
    def f1(df):
        tp = df.tp.sum(); ret = (df.n_cand - df.n_del).sum(); ess = (df.tp + df.fn).sum(); P = tp / max(ret, 1); R = tp / max(ess, 1); return 2 * P * R / (P + R) if P + R else 0.0
    for nm, Cm in comps.items():
        obs = f1(U) - f1(Cm); eo = U.ess_removed.sum() - Cm.ess_removed.sum(); bs = []
        for _ in range(5000):
            s = rng.choice(fxs, len(fxs)); bs.append(f1(U.loc[s]) - f1(Cm.loc[s]))
        pd_rows.append(dict(stage=stage, comparison=f"unc_tuned_minus_{nm}", f1_diff=obs, ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), essential_removed_diff=int(eo)))
pdf = pd.DataFrame(pd_rows)
# per-stratum target-edge table on challenge
pe = pd.read_csv(O + "path_motif_per_edge_challenge.csv"); t = pe[pe.is_target == 1]; tr = []
for stage in ("exact", "noisy", "sampled"):
    for st in t.stratum.unique():
        s = t[(t.stage == stage) & (t.stratum == st)]
        for nm, col in (("margin_tuned", chosen[stage]["margin"]), ("unc_tuned", chosen[stage]["unc"]), ("transitive_reduction", "transitive_reduction"), ("generic", "generic")):
            if col not in s: continue
            v = s[col]; ess = s.truth == "essential"
            tr.append(dict(stage=stage, stratum=st, method=nm, n=len(s), n_essential=int(ess.sum()), removed=int((v == "remove").sum()), essential_removed=int(((v == "remove") & ess).sum()),
                           nonessential_retained=int(((v != "remove") & ~ess).sum()), abstain=int((v == "abstain").sum())))
tdf = pd.DataFrame(tr)
res.to_csv(O + "PATH_MOTIF_RESULTS.csv", index=False); pdf.to_csv(O + "path_motif_paired_diffs.csv", index=False); tdf.to_csv(O + "path_motif_target_edges_by_stratum.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(chosen); print(res[res.cohort == "challenge"].drop(columns=["cohort", "n_fixture_runs", "config"]).round(3).to_string()); print(pdf.round(3).to_string()); print(tdf[tdf.method.isin(["margin_tuned", "unc_tuned"])].to_string())
