# V6.2 follow-up — small maintenance (branch `v62-pilot`)

Preserved untouched: commits 55fe2d3 / 47800af, all earlier results, reserved ranges 40000–40999, 41000–41999, 42000–42499 (never opened, never generated). No GNN/Transformer/LLM, no retraining, no V6.1 rerun, no search for a positive path result.

## 1. Fair60 tie-aware rescoring — done (`FAIR60_TIEAWARE.csv`, `fair60/`)
* 180 frequency NPZs (bag, fa_bag, truth) read directly; legacy AP recomputed from them reproduces the stored V6 CSV to ≤1.1e-16 (all 5 methods, directed and skeleton). Truth matrices re-derived from the seeds equal the NPZ truth in all 180 runs.
* Single-run scores (single_binary, single_cont_margin, fa_single_cont_margin) were not saved, so they were regenerated with the identical seeds/code (≈50 s total); legacy AP of the regenerated scores equals the stored values to ≤1e-16. Scores saved in `fair60/fair60_scores.npz`; per-rep legacy and tie-aware AP in `fair60/fair60_per_rep_tieaware.csv`. Legacy columns are kept alongside; nothing overwritten.
* Raw bag / FA-Bag directed AP, tie-aware (legacy): c=0 **.819/.826** (.829/.833); c=2 **.554/.813** (.568/.822); c=4 **.402/.819** (.414/.828). This matches the independent audit values exactly.
* Paired graph-level (60 seeds, 5000 bootstrap resamples, conditional on the fixed methods) FA-Bag − raw bag, directed AP: c=0 +0.007 [−0.006, 0.022]; c=2 +0.260 [0.232, 0.288]; c=4 +0.417 [0.388, 0.446]. FA-Bag − fa_single_cont_margin: +0.131 / +0.142 / +0.155 (all CIs exclude 0). Legacy ties had slightly inflated the single-binary baseline (c=0: .458 → .380), so its gap to FA-Bag grows. Conclusions of V6 fair60 are unchanged in sign; magnitudes shift ≤0.01 for bag methods.
* Legacy call sites now explicitly marked LEGACY (comment-only): `v6_common.ap_scores`, `v6_learn.ap1`, `v61_learn.ap1`. New `v6_common.ap_scores_tieaware` routes through `v62_metrics`. Behaviour of legacy functions unchanged.

## 2. Uncertainty-rule bug (`v62_motifs.py`) — confirmed, fixed, effect negligible
* Source check was confirmed by replay: `bootstrap_sd_fn` returned 1e9 when <3 finite bootstrap log-gaps existed; with g ≤ r·sd, any finite gap was then **removed** for r>0 (selected sampled config z=2, r=1).
* Fix: sd is NaN in that case; `unc_rule` abstains and retains (flagged), never removes or certifies. `gap_edge` is documented as a **two-retained-arc rule** (best 2-hop product through arcs still retained; not a full path refit; estimated A is not re-fitted after deletions).
* Replay (original dev 30100–30147 and challenge 31000–31047, same seeds, sampled stage only is affected): legacy mode (`V62_MOTIF_LEGACY_SD=1`) reproduces the archived CSVs exactly (DataFrame equality on fixture scores, per-edge, PATH_MOTIF_RESULTS). The corrected run is written to `maintenance/motif_fixed/`; originals are untouched.
* Incidence (measured in the corrected replay, `unavailable_band_events_*.csv`): unavailable-band decisions on gaps that were finite: **dev 27, challenge 9 across all 9 (z,r) configs; for the selected config z=2,r=1: dev 3, challenge 1** (of 761 challenge sampled candidate edges per config). Because later decisions are sequential, counts in the legacy path may differ slightly; they were not measured separately.
* Effect: dev selection unchanged (same tuned configs). Challenge sampled unc: deletions 178→177, essential removed 11→11, F1 .7836→.7829, abstentions 36→37. Paired F1 differences vs margin-ranked matched control remain −0.002 [−0.006, 0.000] and vs tuned margin −0.015 [−0.037, 0.006]. **The negative result stands, unchanged to three decimals.**
* Scope: the pilot uses no MLP and no learned model; it applies hand-written rules to Fast-Φ coefficients (and oracle/noisy coefficients as ceilings). It is **not** a neuro-symbolic test, and the negative result must not be extended to path-aware learning in general. No parameter search beyond the original dev protocol.
* Regression tests `python/test_v62_motifs.py` (finite gap, <3 usable draws, r>0 → abstain+retain; legacy 1e9 documents old removal; NaN from <3 draws).

## 3. Handoff for the reference-alignment agent — `V62_handoff_estimator.zip`
Estimator code, dependency list with versions, 12 fixtures and 20 dev graphs as plain NPZ (including coupled permutations and identical bootstrap row indices), existing diagnostic CSVs, exact scripts, README. No new approximation attempted. **Blocker logged:** the independent audit files (INDEPENDENT_AUDIT.md, RMLM_Independent_Audit.zip, NEURO_SYMBOLIC_DESIGN.md) are not present in this environment; they must be supplied by the user. R is unavailable here; equivalence to the reference remains unverified.

## 4. Tests, diff, hashes
* Unit tests: 15 pass (`python -m pytest -q test_v62_motifs.py test_v62_metrics.py test_v62_ids.py`; log `logs/unit_tests_maintenance.log`).
* Minimal diff: `maintenance/V62_maintenance_minimal_diff.patch` (tracked files only; new files are listed in `SHA256SUMS.txt`).
* Hashes: `results/v62/SHA256SUMS.txt`. Used/reserved ID manifest: `USED_AND_RESERVED_IDS.json` (unchanged).
* Push: see status below (needs the repo added to the session; not bypassed). The patch + ZIP are the archive for the user.

## Replay
`cd python; python v62_fair60_rescore.py; V62_MOTIF_LEGACY_SD=1 V62_MOTIF_OUT=../results/v62/maintenance/motif_legacy_replay/ python v62_motifs.py; python v62_motifs.py; python v62_motif_analyze.py; python -m pytest -q test_v62_*.py`
