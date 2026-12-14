# V6.2 — Targeted integrity repair and path-reasoning pilot

Branch `v62-pilot` (from `v61-pilot`). All V5/V6/V6.1 code and results are untouched. Final/OOD/motif lockbox ranges are reserved in the manifest and were **never generated or inspected**.

## Completed vs. proposed
| Section | Status |
|---|---|
| A. Tie-aware metric + rescoring of saved V6.1 predictions | **Done** |
| B. Used-ID manifest, retired lockboxes, new roles, assertions | **Done** |
| C. Estimator integrity diagnostics | **Done (diagnostics). Gate FAILED / UNVERIFIED** |
| D. Coefficient-aware path experiment | **Done — negative result** |
| E. Learner update | **Not executed** (gate in C failed, as instructed) |
| External S3ME/eSCM/tailSCM/river benchmarks | Proposed, later |

## A. Metric correction
One shared library (`python/v62_metrics.py`, 8 unit tests: sklearn equivalence with/without ties, all-equal scores, tied-permutation invariance, no positives → NaN, reversal, masks/diagonal, skeleton OR/max, target-specific ancestor closure). Installed via `v62_patch.py` into the V6.1 call sites (validation, canonical, OOD, ablation, LOFO) without editing V6.1 files. Saved models/features were rescored (no retraining; all non-AP columns reproduce V6.1 exactly). Plain NPZ score arrays and per-graph CSVs: `metric_correction/`.

Directed AP on the 120 independent test graphs (legacy → tie-aware): raw bag 0.566→0.544; FA-Bag B20 0.775→0.759; **FA-Bag B40 0.790→0.781**; fixed fusion 0.775→0.774; LR 0.822, HGB 0.847, MLP 0.858 (unchanged). **MLP − B40 = +0.0769** (percentile CI [0.067, 0.087]; HGB +0.066; LR +0.041; fixed fusion −0.007). These intervals are over test graphs only, **conditional on the already-fitted models; they do not include training variability.** Validation selection was re-run with the corrected metric (`selection_recheck.csv`). Caveat: the MLP refit is not deterministic (val AP differs up to ±0.02 between refits, alpha differs in 2/3 splits); saved models were kept.
Still using legacy ties: `v6_common.ap_scores`, `v6_learn.ap1` (V6 fair60 table). Not rescored; treat V6 fair60 frequency baselines as possibly inflated.
`fixed_fusion` has 7,261 negative scores, so it is a ranking score, not a probability.

## B. Data roles
V6/V6.1 are labelled *development evidence* (cross-fitted, not independent training replications). 844 used IDs (max 16209) from all local archives; all old final/OOD/motif reservations are retired. New roles (≥30000, collision-checked): dev_motif 30000–30999, dev_challenge_motif 31000–31999, train 32000–32999, stopping 33000–33299, selection 33300–33599, calibration 33600–33899, dev_challenge_graph 34000–34499; **reserved/locked**: final_in_distribution 40000–40999, final_ood 41000–41999, final_motif 42000–42499. Named SeedSequence substreams (structure/weights/noise/bootstrap/split…). 4 tests pass.

## C. Estimator integrity — gate FAILED
* **Historical Fast-Φ is not permutation-equivariant**: 160/194 fixture checks pass; 0/80 dev-graph runs match under coupled permutations (mean max|ΔA| 0.45, ~30 of ~65 edges change). Cause: within-generation label order is read as a causal order.
* **Canonical diagnostic** (not promoted): edges identical in 80/80 runs but max|ΔA| 3–8e-8, groups differ in 6/80 (7.5%; discrete flips at near-tied thresholds from ~1e-14 float differences), margins differ up to 0.68 because of instability at A_mm≈1e-8 vs 0. This isolates the residual discrepancy.
* **Reference-aligned candidate `v62_phi.py`** (local radii, equal-loss ranks, causal generations, order-free same-generation exclusion during coefficient estimation, row normalisation): exactly equivariant (194/194 fixtures; 80/80 graph-runs at 1e-9; oracle scalings recover truth, 24/24). **But** it is much less accurate on 20 dev graphs (F1 0.216 vs 0.420; 19.6 vs 10.2 generations), and the loss is mostly from local-radius Algorithm 2. Its choices are read from the paper text and **unverified**: R and the authors' code are unavailable here, so equivalence to the reference is **not claimed** and no R checks were run.
* Graph selection (hard threshold) commutes with relabelling on 12/12 fixtures; symmetric-conflict abstention was not needed there and is untested at scale.
* Decision: no full retraining. Section E not run.

## D. Path-reasoning pilot (negative result)
48 dev motifs (roots 30100–30147; 12 per stratum: indirect-only, redundant direct, near-tie indispensable, well-separated indispensable; variants length-2/length-3/competing/small-diagonal) and a **separate 48-motif challenge cohort** (31000–31047). Stages: exact A, controlled lognormal noise (σ .02/.05/.10 × 3 draws), sampled raw clean RMLM data at k=60/180 (n=3000, Fast-Φ; bootstrap bands B=15, empirical). Rule parameters tuned on dev only (margin τ; uncertainty z,r). Uncertainty rule: sequential retain/remove/abstain, recomputed after each deletion, supports of a deletion protected, non-certification ≠ redundancy.

Challenge F1 (pooled): exact — generic .802, TR .918, margin .995, unc .963; noisy — .802/.918/.956/.926; sampled — .684/.679/.798/.784. Against the **matched-count margin-ranked control** the uncertainty rule has ΔF1 = 0.000 (exact), −0.002 [−0.005, 0.000] (noisy), −0.002 [−0.006, 0.000] (sampled); against the tuned margin rule it is worse or equal in F1 (−0.032, −0.030, −0.015). It beats weakest-edge deletion and transitive reduction (noisy vs TR: +0.009, CI crosses 0). Its only visible effect is a more conservative operating point (fewer essential edges removed: 50 vs 149 noisy) obtained by abstaining, with no gain at matched deletion counts. Per the protocol: **the uncertainty rule adds nothing beyond the existing margin ranking; stop.** Near-tie indispensable edges are the weak point for all rules (tuned margin removes 107/108 under noise); the F1 tuning criterion favours deleting. Oracle/noisy stages are ceilings, not evidence on real data. No SEM or residualised data were used.

## Unresolved / next
1. Obtain the authors' R code or reference fixtures to verify C (local radii, generation rule); until then prefer the historical Fast-Φ with the non-equivariance disclosed.
2. Rescore the V6 fair60 table with the tie-aware metric; multi-seed MLP refits.
3. If path reasoning continues, tune for false-deletion cost, not F1, and test near-tie edges with larger k.
4. E (learner update, grouped stopping, calibration, SEM target renaming) waits on a passed gate. Not claimed: full neuro-symbolic accuracy, general financial causality.

## Replay
`cd python; python test_v62_metrics.py; python test_v62_ids.py; python v62_rescore.py; python v62_selection_check.py; python v62_manifest.py; python v62_est_tests.py; python v62_ref_diag.py; python v62_motifs.py; python v62_motif_analyze.py` (needs `results/v61` features/models). Hashes: `SHA256SUMS.txt`.
