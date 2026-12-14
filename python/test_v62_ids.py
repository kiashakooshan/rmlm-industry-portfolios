"""Tests for roles/streams (python test_v62_ids.py)."""
import os, json, numpy as np
import v62_ids as I
def test_roles_disjoint_and_above_used():
    m = json.load(open("../results/v62/USED_AND_RESERVED_IDS.json")); sp = sorted(I.ROLES.values()); assert all(sp[k][1] < sp[k + 1][0] for k in range(len(sp) - 1)); assert all(a > m["max_used_id"] for a, b in sp)
    used = {int(k) for k in m["used_ids_detail"]}; assert not any(a <= u <= b for a, b in sp for u in used)
def test_final_is_locked():
    os.environ.pop("V62_OPEN_FINAL", None)
    for r in I.RESERVED_FINAL:
        try: I.assert_role(r, [I.ROLES[r][0]]); raise SystemExit("lock failed")
        except PermissionError: pass
def test_streams_are_named_and_independent():
    a = I.stream(30001, "noise").random(3); assert np.allclose(a, I.stream(30001, "noise").random(3)); assert not np.allclose(a, I.stream(30001, "weights").random(3)); assert not np.allclose(a, I.stream(30002, "noise").random(3)); assert not np.allclose(a, I.stream(30001, "noise", 1).random(3))
def test_role_of():
    assert I.role_of(30000) == "dev_motif" and I.role_of(40500) == "final_in_distribution" and I.role_of(16209) is None
if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
