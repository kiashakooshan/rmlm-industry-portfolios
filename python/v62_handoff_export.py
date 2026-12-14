"""Export plain-array inputs for an external reference (R/Python) alignment agent: 12 deterministic fixtures + 20 development graphs, with the exact coupled permutations and bootstrap row indices used in V6.2. No pickle. No lockbox IDs."""
import os, json, numpy as np
import rmlm.fast_lib as FL, v62_ids as I
from consensus_order import mbb
from v61_gen import gen_ml, OUT
from v62_est_tests import FIX, fixture_C
H = "../results/v62/handoff/inputs/"; os.makedirs(H, exist_ok=True); man = []
n = 4000
for k, (name, (d, edges)) in enumerate(FIX.items()):
    root = 30000 + k; I.assert_role("dev_motif", [root]); C = fixture_C(name, d, edges); A = FL.A_from_C(C); X = FL.sample_from_A(A, n, I.stream(root, "noise"))
    perms = np.stack([I.stream(root, "permutation", rr).permutation(d) for rr in range(3)]); rowperm = I.stream(root, "split").permutation(n)
    np.savez_compressed(H + f"fixture_{name}.npz", root_id=root, C=C, A=A, X=X, k1=int(.11 * n), k2=int(.04 * n), col_perms=perms, row_perm=rowperm, a=1.3, eps=0.1, delta=0.1)
    man.append(dict(kind="fixture", name=name, root_id=root, d=d, n=n))
for gid in range(10000, 10020):
    s = json.loads(str(np.load(f"{OUT}/pool_{gid}.npz", allow_pickle=True)["meta"])); X, T, an, ext, ok = gen_ml(s); nn, d = X.shape; r = 30100 + gid - 10000
    p = I.stream(r, "permutation").permutation(d)
    idx = np.stack([np.arange(nn)] + [mbb(np.arange(nn)[:, None].astype(float), 20, I.stream(r, "bootstrap", b))[:, 0].astype(int) for b in range(3)])
    np.savez_compressed(H + f"devgraph_{gid}.npz", pool_id=gid, X=X, truth_edges=np.array(sorted(T), dtype=int).reshape(-1, 2), col_perm=p, row_indices=idx, k1=int(.11 * nn), k2=int(.04 * nn), a=1.3, eps=0.1, delta=0.1, spec_json=json.dumps(s))
    man.append(dict(kind="devgraph", pool_id=gid, d=d, n=nn, perm_stream_root=r))
json.dump(man, open(H + "manifest.json", "w"), indent=1); print(len(man), "inputs exported")
