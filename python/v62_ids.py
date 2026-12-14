"""v62_ids.py - data roles, reserved ID ranges and named independent RNG substreams for V6.2+.
Structural-root IDs (one ID = one structural graph/motif root; every repeated observation or nuisance condition derived from it stays in the root's role). FINAL ranges are reserved only:
nothing may be generated, scored or inspected from them until `open_final()` is called deliberately (it refuses unless V62_OPEN_FINAL=1 is set by the owner)."""
import os, hashlib
import numpy as np
ROLES = {  # role -> (first_id, last_id) inclusive
    "dev_motif": (30000, 30999), "dev_challenge_motif": (31000, 31999), "train": (32000, 32999), "stopping": (33000, 33299), "selection": (33300, 33599),
    "calibration": (33600, 33899), "dev_challenge_graph": (34000, 34499),
    "final_in_distribution": (40000, 40999), "final_ood": (41000, 41999), "final_motif": (42000, 42499)}
RESERVED_FINAL = ("final_in_distribution", "final_ood", "final_motif")
ROOT_ENTROPY = 62_000_000
def role_of(i):
    for r, (a, b) in ROLES.items():
        if a <= i <= b: return r
    return None
def assert_role(role, ids):
    a, b = ROLES[role]; bad = [i for i in ids if not a <= i <= b]; assert not bad, f"ids {bad[:5]} outside role {role} range {a}-{b}"
    if role in RESERVED_FINAL: open_final()
def open_final():
    if os.environ.get("V62_OPEN_FINAL") != "1": raise PermissionError("final/OOD/motif lockbox is reserved and unopened in this phase")
def stream(root_id, name, repeat=0):
    """named independent RNG substream: depends only on (root id, stream name, repeat index) -> adding/removing other streams never changes it."""
    code = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"); return np.random.default_rng(np.random.SeedSequence([ROOT_ENTROPY, int(root_id), code, int(repeat)]))
STREAMS = ("structure", "weights", "noise", "factor", "permutation", "bootstrap", "split", "init")
