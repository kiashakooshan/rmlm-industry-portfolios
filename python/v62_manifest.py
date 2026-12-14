"""v62_manifest.py - builds results/v62/USED_AND_RESERVED_IDS.json from ALL local archives:
 (1) every feature/score file name and per-graph CSV id column in results/ (observed ids), (2) the generator recipes in python/v61_gen.py (spec ids), (3) literal seed constants found in python/*.py (heuristic scan),
 (4) member names of the earlier code-package zips supplied by the user. Then collision-checks the new reserved ranges and asserts role disjointness."""
import glob, os, re, json, zipfile, hashlib
import numpy as np, pandas as pd
import v62_ids as I
from v61_gen import specs
root = "../results"; used = {}
def mark(i, how, src):
    used.setdefault(int(i), []).append(dict(how=how, source=src))
# (1) observed ids ---------------------------------------------------------------------------------
for f in glob.glob(f"{root}/**/*.npz", recursive=True):
    b = os.path.basename(f)[:-4]; m = re.search(r"(\d{4,5})$", b)
    if m and ("features" in f) and "/perm/" not in f: mark(m.group(1), "features_npz", os.path.relpath(f, root))
    if m and "/perm/" in f: mark(m.group(1), "permutation_input", os.path.relpath(f, root))
    if "/b40/" in f and m: mark(m.group(1), "b40_baseline", os.path.relpath(f, root))
for f in glob.glob(f"{root}/**/*.csv", recursive=True):
    try: h = pd.read_csv(f, nrows=1).columns
    except Exception: continue
    for c in ("gid", "seed"):
        if c in h and "mlp_seed" not in f:
            vals = pd.read_csv(f, usecols=[c])[c].dropna().unique()
            for v in vals:
                if float(v) == int(float(v)) and int(v) > 99: mark(int(v), f"csv_column_{c}", os.path.relpath(f, root))
for f in glob.glob(f"{root}/v6/fair60/freq/*.npz"):
    m = re.match(r"c(\d)_rep(\d+)", os.path.basename(f)); mark(7000 + int(m.group(2)), "fair60_freq_npz", os.path.relpath(f, root))
# (2) recipes (spec ids) ---------------------------------------------------------------------------
recipes = {}
for name in ("pool", "B", "C", "D", "E"):
    L = specs(name); recipes[name] = dict(n=len(L), ids=sorted(s["gid"] for s in L), sets=sorted({s["set"] for s in L}))
    for s in L: mark(s["gid"], "v61_gen_recipe", f"v61_gen.specs('{name}')")
# (3) literal seeds in sources (heuristic) ---------------------------------------------------------
lit = []
for f in sorted(glob.glob("*.py")):
    for k, line in enumerate(open(f), 1):
        for m in re.finditer(r"range\((\d{3,6}),\s*(\d{3,6})\)", line): lit.append(dict(file=f, line=k, kind="range", first=int(m.group(1)), last=int(m.group(2)) - 1))
        for m in re.finditer(r"(?:seed\s*=\s*|default_rng\()(\d{3,6})\b", line): lit.append(dict(file=f, line=k, kind="seed_literal", first=int(m.group(1)), last=int(m.group(1))))
        for m in re.finditer(r"\b(\d{3,5})\s*\+\s*(?:rep|r|k|gid)\b", line): lit.append(dict(file=f, line=k, kind="base_plus_index", first=int(m.group(1)), last=int(m.group(1))))
# (4) zip members ----------------------------------------------------------------------------------
zips = []
for z in glob.glob("/mnt/user-data/attachments/*/*.zip"):
    try: names = zipfile.ZipFile(z).namelist()
    except Exception: continue
    zips.append(dict(zip=os.path.basename(z), n_members=len(names), seed_like_members=sorted({m for m in names if re.search(r"(seed|gid|rep)\w*\d{3,5}", m)})[:20]))
# ranges of observed ids ---------------------------------------------------------------------------
def ranges(ids):
    ids = sorted(ids); out = []; a = b = None
    for i in ids:
        if a is None: a = b = i
        elif i == b + 1: b = i
        else: out.append([a, b]); a = b = i
    if a is not None: out.append([a, b])
    return out
observed = sorted(used); max_used = max(observed + [x["last"] for x in lit])
# collision checks and role assertions -------------------------------------------------------------
for r, (a, b) in I.ROLES.items(): assert a > max_used, f"role {r} {a}-{b} not above max used id {max_used}"; assert not any(a <= i <= b for i in observed), f"collision in {r}"
spans = sorted(I.ROLES.values()); assert all(spans[k][1] < spans[k + 1][0] for k in range(len(spans) - 1)), "roles overlap"
assert all(a > x["last"] for (a, b) in I.ROLES.values() for x in lit), "reserved range collides with a literal seed in the code"
manifest = dict(
    generated_by="python/v62_manifest.py", policy="All V5, V6 and V6.1 data (including every V6.1 'OOD' and 'test' graph) are DEVELOPMENT evidence. Earlier final/OOD/motif reservations (per the independent plan: 12000-12119, 13000-13423, 14000-14047 and the 135xx/136xx blocks) are RETIRED. "
    "The three V6.1 40-graph test blocks are disjoint, but 24-27 test ids of each fold are training ids of another: cross-fitted development evaluation, not independent training replications.",
    n_observed_used_ids=len(observed), max_used_id=int(max_used), used_ranges=ranges(observed),
    used_ids_detail={str(i): used[i] for i in observed if i >= 5000}, v61_recipes=recipes, source_literal_seeds=lit, code_package_zips=zips,
    v61_consumption_note="In THIS repository every generated V6.1 OOD graph (sets B 11000-11311, C 12000-12311, D 13000-13411, E 14000-16209; 214 graphs) was scored by all three split models; all are consumed. The supplied-archive counts quoted in the audit (22 / 60 / 10 ids) are subsets of these.",
    new_roles={r: dict(first=a, last=b, n_ids=b - a + 1, status=("RESERVED_UNOPENED" if r in I.RESERVED_FINAL else "development"), generated=False) for r, (a, b) in I.ROLES.items()},
    role_rules=["one id = one structural root; all repeated observations / nuisance conditions of a root stay in its role", "named independent RNG substreams: v62_ids.stream(root_id, name, repeat) = SeedSequence([62_000_000, root, hash(name), repeat])", "stopping, selection and calibration graphs are disjoint from train graphs and from each other",
                "final_* ranges: no generation, scoring or inspection in this phase; v62_ids.open_final() refuses unless V62_OPEN_FINAL=1", "targets/seeds are not to be substituted after looking at performance"],
    assertions_passed=["all roles strictly above the maximum used id", "no observed used id inside any role", "no literal seed in code inside any role", "roles pairwise disjoint"])
os.makedirs(f"{root}/v62", exist_ok=True); json.dump(manifest, open(f"{root}/v62/USED_AND_RESERVED_IDS.json", "w"), indent=1)
print("observed used ids:", len(observed), "max used", max_used, "ranges", ranges(observed)[:30], "\nroles OK; literal seeds:", len(lit), "zips:", len(zips))
