"""v62_selection_check.py - re-runs ONLY the validation hyper-parameter selection of V6.1 (full feature set; same graphs/splits) with the tie-aware metric and compares to the saved selection. No test data touched."""
import json, pickle
import numpy as np, pandas as pd
import v62_patch; L = v62_patch.install()
pool = {g["gid"]: g for g in L.load(["pool"])}; sp = json.load(open(f"{L.R}/learn/splits.json")); rows = []; log = []
for s in range(3):
    Gtr, Gva = [pool[i] for i in sp[s]["train"]], [pool[i] for i in sp[s]["val"]]; models = L.fit_all(Gtr, Gva, log, s, abl=[]); old = pickle.load(open(f"{L.R}/models/split{s}.pkl", "rb"))["models"]
    for n in ("LR", "MLP", "HGB"): rows.append(dict(split=s, model=n, saved_hp=json.dumps(old[n][1]), tieaware_selected_hp=json.dumps(models[n][1]), same=json.dumps(old[n][1]) == json.dumps(models[n][1])))
D = pd.DataFrame(rows); D.to_csv("../results/v62/metric_correction/selection_recheck.csv", index=False); pd.DataFrame(log).to_csv("../results/v62/metric_correction/selection_recheck_log_tieaware.csv", index=False); print(D.to_string(index=False))
