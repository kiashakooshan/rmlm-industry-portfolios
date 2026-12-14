# V6.4 — Bounded coherent coefficient-estimation pilot (partial; blocked on truth labels)

Branch `v64-coherent-local-work` (local). Nothing pushed. Reserved ranges 40000–40999, 41000–41999, 42000–42499 untouched; no fresh roots generated; no learner, GNN, bootstrap feature pack or external call. Protocol frozen before evaluation: `V64_CONFIG.json` (SHA-256 of canonical JSON b5c93c3f…527ffd5dc).

## Decision
**Stage A could only be run truth-free. Stage B was run for the coefficient stage only. Stage C was not run. The candidate has NOT passed any gate and no accuracy claim is made.** The blocker is a missing file, not a result: the 20 development roots' `truth_edges` exist only in `V62_handoff_estimator.zip` (devgraph_*.npz), which is not in this container (the container was replaced; the master V6.3 archive was not supplied either). Per instructions I did not generate lookalike inputs. **Please re-attach `V62_handoff_estimator.zip`**; then F1/precision/recall/FP/FN, margin AP (abstentions last), abstained-positive counts and the paired whole-root bootstrap can be added with one rerun (`v64_stageA.py` + a small truth-join script; no new fits needed beyond the 18 s run).

## Setup and verification (what was actually done)
* Base recovered by a read-only `git clone` of `audit-update-nov19` (cc9af85); V6.2 maintenance overlay (delta-update19) imported as a local commit; `V63_REFERENCE_REPAIR.patch` passed `git apply --check`, applied on a separate branch; `v63_reference.py` SHA-256 = 1786de3d…a319f (matches). Nothing in the four patch files was edited.
* `offline_validate.py` on the extracted fixtures: **PASS**, 2709 files checked, 49 Python pipeline attempts, 0 R calls (receipt in `logs/`). This is a platform replay on NumPy 2.5.3 / SciPy 1.18.1 / pandas 3.0.5 / Python 3.13.18 (audit used 2.3.5 / 1.17.0 / 2.2.3 / 3.12.16), not a new R execution and not proof of universal equivalence. `test_v63_reference_fixtures.py`: all 49 gates pass.
* Motif-guard test: 12/12 pass against the pre-maintenance archived `v62_motifs.py`; against the maintenance-edited file one test (which expects the archived 1e9 sentinel) errors by design — the guard itself is unaffected.
* Unit tests: 24 pass (`test_v64_pair_increment.py` 9 + V6.2 suites).

## Candidate (proposed here; not the author's Algorithm 2; no novelty claim)
`python/v64_pair_increment.py`. One common global angular sample (rows with radius ≥ kth cutoff, ties included; Q = F²/ΣF²; weights w = d/actual count, Σw = d), independent of the node subset. On fixed generation **sets**: B_ii = Σ w (Q_i − max_{P_t}Q)₊; for a source j in an earlier generation u, B_ij = Σ w min((Q_i − M)₊,(Q_j − M)₊), M = max over P_u ∪ (G_u∖{j}); all other entries 0 (not estimated). Nonnegative by construction. Population claim (stated assumptions: valid complete generations, nonnegative RMLM matrix, positive innovation diagonals, column diagonal dominance A[j,j] ≥ A[i,j]): atoms Q[l,v] = A[v,l]², B = A². Tested: 10/10 hand oracles recovered to <1e-12 (all satisfy the assumption), and an invalid all-in-one generation for a chain **fails** (error >0.1) — a counterexample, not a success. It does not guarantee positive diagonals, unit row mass, max-linear closure, correct groups, or good estimation, and does not identify a confounded/additive model. Rows with no positive mass are returned as unresolved (NaN) and all incident pairs abstain; the guard also abstains for diagonals ≤ 1e-6, paths through such nodes, and threshold-boundary pairs (frozen constants, not tuned). The mask is a conservative diagnostic, not a statistical guarantee.

## Stage A — 20 already-consumed development roots, truth-free (not new holdout evidence)
Fixed R generation sets (archived, set semantics), n = 2285, d = 30, k1 = 251, δ = 0.1, the three prespecified k2 = 91/180/360 for the candidate (k2 = 91 for all others). 160 attempts, wall 18 s. Totals over defined fits (`V64_RESULTS.csv`, `V64_STAGEA_PER_ROOT.csv`, arrays in `V64_STAGEA_ARRAYS.npz`):

| Method | Defined | Mean edges | Signed negatives | Zero diagonals | Zero rows | Mean closure-violating triples | Max violation | Undefined triples/root | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical Fast-Φ (full) | 20 | 65.2 | n/a (clipped) | 81 | 0 | 211.1 | 0.90 | 0 | n/a |
| R reference (full) | **19** (10004 fails) | 94.1 | 2776 (72 on diagonals) | 72 | 0 | 283.5 | 3.48 | 61.3 | n/a |
| R order + Fast coefficients | 20 | 66.0 | n/a | 89 | 0 | 218.9 | 0.90 | 0 | n/a |
| R global sequential | 20 | 71.8 | 473 | 86 | 0 | 130.7 | 22.3 | 2.1 | n/a |
| R global group-cut | 20 | 75.9 | 681 | 75 | 0 | 169.8 | 2.65 | 7.9 | n/a |
| Pair-increment raw, k2 = 91 | 20 | 66.8 | 0 | 75 | 0 | 88.1 | 0.71 | 0 | 0.769 guarded |
| Pair-increment raw, k2 = 180 | 20 | 79.4 | 0 | 40 | 0 | 93.4 | 0.73 | 0 | 0.874 |
| Pair-increment raw, k2 = 360 | 20 | 94.6 | 0 | 15 | 0 | 70.5 | 0.50 | 0 | 0.953 |

* Independent cross-check: my implementation reproduces ChatGPT's diagnostic CSV **exactly** on edge count, coverage, zero-diagonal and zero-row counts for all 20 roots at k2 = 91 (its F1 .4458 / guarded .3728 cannot be checked without truth).
* The candidate has no negative squares by construction, but still has many zero diagonals (75 at k=91), closure violations (not zero; max 0.5–0.73), and column-diagonal-dominance violations (0.65/0.40/0.15 per root). Larger tail counts reduce zero diagonals and raise coverage (0.77 → 0.87 → 0.95) but the raw graph grows from 66.8 to 94.6 edges, consistent with the warned threshold bias; whether those edges are true is unknown here. The guarded graph keeps 54.5/72.8/92.2 edges.
* Edge-set Jaccard with historical Fast-Φ: 0.41 (k=91), 0.35, 0.31; with the R reference (19 roots): 0.26, 0.29, 0.32 — i.e. the estimators disagree substantially; agreement is not accuracy.
* R reference failure on root 10004 is kept as a failure (no empty-graph or imputed score). Archived R group sets matched the Python reference's groups on all 19 defined roots.
* Not computed (no truth): F1, precision, recall, FP/FN, abstained-positive counts, margin AP, operating-point/matched-coverage tables, paired bootstrap. **No comparison of accuracy to Fast-Φ is possible yet.**

## Stage B — coefficient stage only
Fixed generation sets; coupled column permutations, row permutations and both, 2 draws each (named v62_ids streams), on 20 roots + 14 known-group hand cases: **204/204 pass** (max |ΔB| ≤ 1e-12, identical raw edges, guarded edges, abstention masks, tail count). Duplicate-column/equal-loss cases are in the hand set. **Not tested:** the generation stage (inferred order; the authentic R order is label-dependent, historical Fast-Φ 0/80, port 67/80), a numerically stable local-formula generation stage, and non-fixed groups. The tests show only that the coefficient stage is order-free given sets; they say nothing about accuracy, and no equivariance of a full pipeline is declared.

## Stage C
Not run: it needs a truth-based Stage A result and a frozen candidate. The continuation gate is registered in `V64_CONFIG.json` (guarded F1 mean paired diff vs historical Fast-Φ ≥ −0.02 with 95% lower endpoint ≥ −0.04; mean coverage ≥ 0.90; no catastrophic normalization failure; all permutation fixtures within 1e-9 with identical/consistently abstained decisions). Engineering margins, not guarantees; if the gate turns out infeasible it is to be reported, not edited after outcomes. Note the k=91 coverage (0.77) already misses 0.90 on the old roots; k=360 meets it but with the threshold-bias caveat above, and only three k values were pre-specified.

## Unresolved / next
1. Re-attach `V62_handoff_estimator.zip` to complete Stage A with truth; then decide whether the guarded candidate is worth Stage B on a generation stage.
2. The R-order/Fast-coefficient control (F1 .4437 per the V6.3 report) and the candidate's unguarded .4458 (ChatGPT) are post-hoc development numbers on consumed roots; the candidate's low coverage (0.77) at k=91 is the honest cost.
3. Fallback only as a proposal if the candidate fails: permutation-averaged Fast-Φ.

## Replay
`python -m zipfile -e R_REFERENCE_FIXTURES.zip <fixtures>`; `cd python; OPENBLAS_NUM_THREADS=1 python v64_stageA.py --fixtures <fixtures> --out ../results/v64 --workers 2; python v64_stageB_perm.py <fixtures> ../results/v64; V64_FIXTURES=<fixtures> python -m pytest -q test_v64_pair_increment.py`. Hashes: `SHA256SUMS.txt`. Ledger: `V64_USED_ID_LEDGER.json`.
