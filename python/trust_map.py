"""trust_map.py - classify every edge of the reference graph by how it survives resampling (uses results/consensus_order/edge_freq_real.csv).
Tiers (thresholds are our choice, descriptive):
  A robust            : frequency >= 0.7 with the order re-estimated (full)
  B supported         : full >= 0.5 and consensus >= 0.5
  C order-dependent   : fixed >= 0.7 or consensus >= 0.7, but full < 0.5   (stable only if the order is trusted)
  D unsupported       : everything else
Usage (from python/): python trust_map.py     Outputs -> ../results/trust_map/
"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("../results/trust_map", exist_ok=True)
T = pd.read_csv("../results/consensus_order/edge_freq_real.csv")
def tier(r):
    if r.freq_full >= .7: return "A robust"
    if r.freq_full >= .5 and r.freq_consensus >= .5: return "B supported"
    if (r.freq_fixed >= .7 or r.freq_consensus >= .7) and r.freq_full < .5: return "C order-dependent"
    return "D unsupported"
T["tier"] = T.apply(tier, axis=1); T = T.sort_values(["tier", "freq_full"], ascending=[True, False]); T.to_csv("../results/trust_map/trust_map.csv", index=False)
cnt = T.tier.value_counts().sort_index(); out = open("../results/trust_map/summary.txt", "w")
def say(s): print(s); out.write(s + "\n")
say("edges seen at least once in any scheme: %d" % len(T)); say(cnt.to_string())
for t in ("A robust", "B supported"): say(f"\n{t}:\n" + T[T.tier == t][["parent", "child", "freq_full", "freq_fixed", "freq_consensus"]].round(2).to_string(index=False))
out.close()
col = {"A robust": "#14325c", "B supported": "#2f7d4f", "C order-dependent": "#b45309", "D unsupported": "#9ca3af"}
fig, ax = plt.subplots(figsize=(5.6, 4.6)); rng = np.random.default_rng(0)
for t, g in T.groupby("tier"): ax.scatter(g.freq_full + rng.normal(0, .008, len(g)), g.freq_consensus + rng.normal(0, .008, len(g)), s=14, c=col[t], label=f"{t} ({len(g)})", alpha=.8)
ax.axvline(.5, c="k", lw=.5, ls=":"); ax.axhline(.5, c="k", lw=.5, ls=":"); ax.set_xlabel("selection frequency, order re-estimated (full)"); ax.set_ylabel("selection frequency, consensus order"); ax.legend(fontsize=7, loc="lower right"); ax.set_title("Trust map of the estimated edges", fontsize=9)
plt.tight_layout(); plt.savefig("../results/trust_map/fig_trust_map.png", dpi=200)
