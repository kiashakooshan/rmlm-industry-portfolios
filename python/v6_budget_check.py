"""v6_budget_check.py - budget-matched control: FA-bag with B=40 adjusted bootstraps (same 40 pipeline runs as the learned/fusion scorers, which use 20 raw + 20 adjusted) on the 30 test graphs."""
import numpy as np, pandas as pd
from v6_features import *
from factor_robust import resid_losses
rows = []
for gid in SPLITS["test"]:
    X, T, an, meta = make_graph(gid); Xa = resid_losses(X); Fa, _, _, _ = boot(Xa, 40, gid); d = 30; Tn = T
    dap, sap = ap_scores(Fa, Tn, d); rows.append(dict(gid=gid, AP_dir_FA_bag_B40=dap, c=meta["c"])); print(gid, round(dap, 3), flush=True)
r = pd.DataFrame(rows); r.to_csv("../results/v6/learn/budget_check_FA_bag_B40.csv", index=False)
t = pd.read_csv("../results/v6/learn/test_per_graph.csv"); b = t[t.method == "FA_bag"].set_index("gid").AP_dir; m = t[t.method == "MLP"].set_index("gid").AP_dir; x = r.set_index("gid").AP_dir_FA_bag_B40
print("FA_bag B=20", b.mean(), "FA_bag B=40", x.mean(), "MLP", m.mean(), "MLP-FA_bag40", (m - x).mean(), "se", (m - x).std(ddof=1) / np.sqrt(len(x)))
