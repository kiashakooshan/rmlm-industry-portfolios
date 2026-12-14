"""v61_perm.py - permutation test inputs: for the first N pool graphs, permute the node labels of the DATA (columns of X) by a random permutation, recompute the full feature vector with the same bootstrap seed and save it with the permutation.
(new index a holds old node perm[a]). Usage: python v61_perm.py --n 24"""
import argparse, os, json
import numpy as np
from v61_gen import *
def work(args):
    name, seed = args; s = json.loads(str(np.load(f"{OUT}/{name}.npz", allow_pickle=True)["meta"])); X = gen_ml(s)[0]; p = np.random.default_rng(seed).permutation(X.shape[1]); F, off, Aa, Ar = features2(X[:, p], 20, s["gid"]); np.savez_compressed(f"../results/v61/perm/{name}.npz", F=F, perm=p, Aadj=Aa); return name
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=24); ap.add_argument("--workers", type=int, default=2); a = ap.parse_args(); os.makedirs("../results/v61/perm", exist_ok=True)
    names = sorted(f[:-4] for f in os.listdir(OUT) if f.startswith("pool_"))[:a.n]
    with Pool(a.workers) as P:
        for nm in P.imap_unordered(work, [(n, 5000 + k) for k, n in enumerate(names)]): print(nm, flush=True)
