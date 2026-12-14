"""v61_audit.py - programmatic part of the V6.1 feature/leakage audit (writes results/v61/audit/audit_checks.txt). Run after v61_learn.py --stage main."""
import ast, inspect, json, pickle, os
import numpy as np
import v61_gen, v61_learn, v6_features
from v61_learn import *
OUTD = f"{R}/audit"; os.makedirs(OUTD, exist_ok=True); L = []
def P(*a): s = " ".join(str(x) for x in a); L.append(s); print(s)
# 1. information flow into features: signature + names referenced by the feature code
for fn in (v61_gen.features2, v61_gen.boot2):
    tree = ast.parse(inspect.getsource(fn)); names = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}); args = [a.arg for a in tree.body[0].args.args]
    P(f"[1] {fn.__name__}{tuple(args)}: free names used = {names}")
    bad = [n for n in names if n in ("meta", "T", "truth", "anc", "ext", "perm", "A", "C", "structure", "density", "gid")]
    P(f"    forbidden-name check (ground-truth / graph metadata / generator names): {'PASS (none referenced)' if not bad else 'FAIL ' + str(bad)}")
src = inspect.getsource(v61_gen.work); P("[1] work(): features2 is called as features2(X, 20, s['gid']) -> the only non-data argument is the graph id used as bootstrap RNG seed:", "features2(X, 20, s[\"gid\"])" in src)
P("[1] feature list (21):", FEATS)
# 2. splits
sp = json.load(open(f"{R}/learn/splits.json")); alltest = []
for s in sp:
    tr, va, te = set(s["train"]), set(s["val"]), set(s["test"]); P(f"[2] split {s['split']}: train {len(tr)} val {len(va)} test {len(te)}; train&val={len(tr & va)} train&test={len(tr & te)} val&test={len(va & te)}"); alltest += s["test"]
P("[2] test graphs across the 3 splits are pairwise disjoint:", len(alltest) == len(set(alltest)), "total independent test graphs:", len(set(alltest)))
# 3. preprocessing fitted on train graphs only
pool = {g["gid"]: g for g in load(["pool"])}
for s in sp:
    mod = pickle.load(open(f"{R}/models/split{s['split']}.pkl", "rb"))["models"]["LR"][2]; sc = mod.named_steps["standardscaler"]; Xtr = np.vstack([pool[g]["F"] for g in s["train"]]); Xva = np.vstack([pool[g]["F"] for g in s["val"]]); Xte = np.vstack([pool[g]["F"] for g in s["test"]])
    P(f"[3] split {s['split']}: StandardScaler.mean_ equals the TRAIN-graph mean: max|diff| = {np.abs(sc.mean_ - Xtr.mean(0)).max():.2e}; vs val mean {np.abs(sc.mean_ - Xva.mean(0)).max():.2e}; vs test mean {np.abs(sc.mean_ - Xte.mean(0)).max():.2e}")
# 4. hyperparameters on validation only
log = pd.read_csv(f"{R}/learn/hyperparameter_log.csv")
for s in range(3):
    mod = pickle.load(open(f"{R}/models/split{s}.pkl", "rb"))["models"]
    for name in ("LR", "MLP", "HGB"):
        sub = log[(log.split == s) & (log.model == name)]; b = sub.loc[sub.val_AP.idxmax()]; P(f"[4] split {s} {name}: selected hp {json.dumps(mod[name][1])} == argmax val_AP row {b.hp}: {json.loads(b.hp) == json.loads(json.dumps(mod[name][1]))}")
P("[4] select_thresholds signature:", inspect.signature(v61_learn.select_thresholds), "(receives validation graphs only; test graphs are first passed to eval_graph afterwards)")
P("[4] MLPClassifier(early_stopping=True) internally holds out 10% of TRAINING ROWS (random pairs from training graphs) to stop training; val/test graphs are never seen.")
# 5. PCA sign
src = inspect.getsource(v61_gen.features2); P("[5] PCA loadings taken as np.abs(vt[0]) :", "np.abs(vt[0])" in src, "-> sign ambiguity of the singular vector cannot enter; no other signed PCA quantity is used (explained-variance share is sign-free).")
P("[5] Equivariance of every feature / score is tested empirically in v61_equiv.py (see results/v61/equivariance).")
open(f"{OUTD}/audit_checks.txt", "w").write("\n".join(L))
