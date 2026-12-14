"""v61_b40.py - computational-budget-matched baseline: FA-RMLM-Bag with B=40 adjusted-data bootstraps (= the 40 pipeline runs used by raw+adjusted learned scorers).
Saves adjusted bootstrap frequency matrices per graph to results/v61/b40/<name>.npy. Usage: python v61_b40.py --sets pool B C D E --workers 2"""
import argparse, os, json
import numpy as np
from multiprocessing import Pool
from v61_gen import *
O = "../results/v61/b40"
def work(name):
    f = f"{O}/{name}.npy"
    if os.path.exists(f): return name
    s = json.loads(str(np.load(f"{OUT}/{name}.npz", allow_pickle=True)["meta"])); X = (gen_ml if s["kind"] == "ml" else gen_sem)(s)[0]; Fa = boot2(resid_losses(X), 40, s["gid"] + 777)[0]; np.save(f, Fa); return name
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--sets", nargs="+", default=["pool"]); p.add_argument("--workers", type=int, default=2); a = p.parse_args(); os.makedirs(O, exist_ok=True)
    names = sorted(f[:-4] for f in os.listdir(OUT) if f.endswith(".npz") and f.split("_")[0] in a.sets)
    with Pool(a.workers) as P:
        for k, nm in enumerate(P.imap_unordered(work, names)): print(k, len(names), nm, flush=True)
