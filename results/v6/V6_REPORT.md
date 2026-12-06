# V6 Pilot — Learnable Edge Reliability and Neuro-Symbolic Extension

Branch `v6-pilot` (from `v5-pilot`). All V5 code and results are untouched. Everything below is a **completed pilot result** unless it is under "Hypotheses / future work". Synthetic data only: d=30, n=2285, max-linear (RMLM) graphs for training and testing; heavy-tailed additive SEM for the generalization check. Nothing here is a real-data result.

## 1. Closing the V5 audit (Task 1)

**Truth validation.** An independent path-based test (generating edge k→i is redundant iff another path has weight product ≥ C[i,k](1−1e-12); it does not use A) agrees with `hard_threshold_dag(A, 1e-9)` on **100/100 graphs (0 differing edges)**. The edge count is identical for δ from 1e-13 to 1e-4 (42.59 edges per graph); δ=0 gives 53.56; δ=1e-3 removes 3 further edges in total over 100 graphs (real near-ties). So δ=1e-9 is on a wide plateau. (`results/v6/audit/audit_close.txt`)

**Discrepancy reconciled.** The V5 report quoted "11.2 redundant edges (50.8 vs 40.5)". Those came from different seed sets: seeds 5000–5019 give 50.8 vs 40.5 = **10.3** redundant; seeds 5000–5029 give 11.2; all 100 graphs give **11.0**. The V5 statement mixing them was inconsistent (the V5 report is not edited; this is the correction).

**Fair benchmark, 60 paired seeds (7000–7059), B=30, corrected truth.** Directed AP (mean; paired difference vs the continuous-margin single run, 95% CI; win rate):

| c | single binary | single cont. margin | FA single cont. | bag | FA-RMLM-Bag | FA-Bag − single cont. [95% CI] | win |
|---|---|---|---|---|---|---|---|
| 0 | 0.458 | 0.675 | 0.697 | 0.829 | 0.833 | +0.158 [0.140, 0.176] | 60/60 |
| 2 | 0.289 | 0.305 | 0.674 | 0.568 | 0.822 | +0.518 [0.493, 0.542] | 100% |
| 4 | 0.182 | 0.202 | 0.665 | 0.414 | 0.828 | +0.625 [0.604, 0.647] | 100% |

FA-Bag vs bag-only: +0.005 (c=0, not tested for significance), +0.254 (c=2), +0.413 (c=4). F1/SHD for FA-Bag: 0.79/16.8, 0.76/19.7, 0.77/19.3 (single run: 0.58/46, 0.45/57, 0.35/61). Raw per-seed rows: `fair60/fair60_raw_all.csv`.

**Calibration with corrected truth** (pooled ordered pairs): ECE of bootstrap frequencies as probabilities is 0.024/0.024/0.023 (FA-Bag) vs 0.031/0.027/0.025 (bag-only); Brier 0.019/0.020/0.020 vs 0.022/0.035/0.039. Pairs with frequency ≥0.9 are true edges 98.4/98.2/97.6% of the time with FA-Bag, but only 97.1/86.5/83.9% with bag-only. Frequencies are over-confident in mean (mean score 0.073 vs prevalence 0.052 in the learning data).

**Cycles in thresholded bagged outputs.** FA-Bag at 0.5: cyclic in 3.3%/1.7%/0% of graphs (c=0/2/4); bag-only at 0.5: 0%/5%/1.7%; at 0.7 no cycles in either. Cycles are therefore rare but not impossible at 0.5.

## 2. Supervised edge-reliability pilot (Task 2)

Setup: 80 train / 20 val / 30 test graphs (disjoint ids), structures {ER, hub, layered}, density {0.05, 0.1, 0.15}, factor strength c ∈ {0,1,2,4}, node labels randomly permuted. Labels: corrected minimum-DAG edges. 21 observable features per ordered pair (raw/adjusted bootstrap frequency, reverse frequencies, continuous margins, coefficients, order stability, empirical tail dependence, rank correlation, tail-coefficient score difference, PC1 loadings of both nodes, adjusted out/in-strength, 3 graph-level diagnostics). No node id, true order, true c or ground-truth property is a feature. Hyperparameters on val graphs only. B=20 per data version (raw, adjusted).

Test results (30 graphs; paired difference vs FA-Bag; se):

| method | AP dir | AP skel | AP anc | F1 | SHD | Brier | ΔAP dir vs FA-Bag (se) | ΔF1 (se) |
|---|---|---|---|---|---|---|---|---|
| raw bag | 0.568 | 0.620 | 0.548 | 0.495 | 38.4 | 0.039 | −0.184 (0.030) | −0.199 (0.031) |
| FA-RMLM-Bag | 0.751 | 0.787 | 0.608 | 0.694 | 26.6 | 0.029 | — | — |
| fixed-weight fusion | 0.757 | 0.786 | 0.624 | 0.691 | 26.5 | 0.027 | +0.006 (0.006) | −0.003 (0.008) |
| logistic regression | 0.805 | 0.829 | 0.721 | 0.740 | 25.1 | 0.022 | +0.054 (0.007) | +0.046 (0.008) |
| MLP (sklearn) | **0.834** | 0.851 | 0.750 | 0.751 | 24.2 | 0.020 | +0.083 (0.011) | +0.057 (0.010) |
| grad. boosting (sklearn HGB) | 0.823 | 0.842 | 0.747 | 0.739 | 25.4 | 0.021 | +0.072 (0.008) | +0.045 (0.009) |
| shuffled-label LR (control) | 0.046 | 0.259 | 0.109 | 0.062 | 404 | 0.049 | — | — |

Findings (this pilot, this simulator):
- Learned scores beat FA-Bag on 93–97% of test graphs in directed AP; the fixed-weight fusion does **not** (+0.006 ± 0.006), so the gain is not just "combine a few scores".
- Budget control: FA-Bag with B=40 (same 40 pipeline runs as learned/fusion scorers, which use 20 raw + 20 adjusted) gets AP 0.757 vs 0.751 at B=20; MLP − FA-Bag(B=40) = +0.077 ± 0.011. (`learn/budget_check_FA_bag_B40.csv`). Note: the primary table compares at B=20 for FA-Bag; the B=40 control is the budget-matched one.
- Shuffled-label control sits at base rate (AP 0.046 vs prevalence 0.052), so no leakage via labels/ordering was found.
- Learning from **raw-data features only** (no adjusted data) is worse than FA-Bag (AP 0.690; by factor strength 0.78/0.80/0.65/0.51 for c=0/1/2/4). The learner does not replace factor removal; removal supplies information the learner cannot recover.
- Graph-level diagnostics (PC1 share etc.) add nothing measurable (HGB with vs without: 0.823 vs 0.823).
- Gains hold across all four factor strengths (AP by c, MLP: 0.845/0.868/0.819/0.802 vs FA-Bag 0.711/0.802/0.755/0.748) and all three structures (`test_AP_by_*.csv`).
- Calibration (pooled test pairs): ECE 0.003 (MLP), 0.003 (HGB), 0.005 (LR) vs 0.028 (FA-Bag frequency); Brier 0.020/0.021/0.022 vs 0.029. Reliability bins in `test_reliability_bins.csv`.
- Runtime: feature extraction ≈3.9 s/graph (dominated by 40 pipeline runs); training 0.15 s (LR), ~3 s (MLP), 0.8 s (HGB); inference negligible.

## 3. Symbolic module: greedy acyclic projection (Task 3)

Deterministic greedy insertion by descending score (ties by index), skipping edges that would close a cycle; threshold chosen on val graphs separately with and without projection. Test results:

| method | cyclic graphs, thresholded | F1 / SHD no proj | F1 / SHD + proj |
|---|---|---|---|
| FA-Bag | 0% | 0.694 / 26.6 | 0.694 / 26.6 |
| LR | 37% | 0.740 / 25.1 | 0.740 / 25.0 |
| MLP | 37% | 0.751 / 24.2 | 0.758 / 23.0 |
| HGB | 40% | 0.739 / 25.4 | 0.737 / 25.4 |

Learned edge sets are cyclic in 37–40% of test graphs when thresholded, FA-Bag's are not; projection removes all cycles (verified) at small or zero cost in accuracy. Its measurable accuracy benefit is small (MLP: ΔF1 +0.007, ΔSHD −1.2; others within noise; no CIs were computed for these within-method differences). Honest reading: the projection is mainly a **validity guarantee** here, not a big accuracy gain. Learned scores + projection vs FA-Bag + projection: ΔSHD −1.6 (LR), −3.6 (MLP), −1.2 (HGB).

## 4. Generalization to unseen heavy-tailed additive SEMs (Task 4)

No retraining; thresholds from the RMLM validation graphs. 30 graphs (15 with c=0, 15 with c=2; density 0.1; Fréchet α=2 noise). Direct-edge and ancestor recovery reported separately (ancestor = scoring the same edge scores against the transitive closure):

| method | AP direct | AP ancestor | F1 | ΔAP dir vs FA-Bag (se) | ΔAP anc (se) |
|---|---|---|---|---|---|
| raw bag | 0.807 | 0.613 | 0.734 | −0.089 (0.022) | +0.027 (0.013) |
| FA-RMLM-Bag | 0.896 | 0.586 | 0.844 | — | — |
| LR | 0.955 | 0.712 | 0.886 | +0.059 (0.006) | +0.126 (0.007) |
| MLP | 0.954 | 0.792 | 0.850 | +0.058 (0.008) | +0.206 (0.011) |
| HGB | 0.946 | 0.758 | 0.858 | +0.050 (0.006) | +0.172 (0.015) |

The max-linear-trained scorers transfer on this SEM family: direct-edge AP +0.05–0.06 over FA-Bag; F1 gains are significant only for LR (+0.042 ± 0.007; MLP +0.007 ± 0.009). Ancestor AP also increases, but note that raw-only HGB reaches 0.776 ancestor AP, so ancestor recovery is not specific to the factor-adjusted route. **This is a single SEM family, one density, one noise law, 30 graphs, in-sample d and n. It supports "does not collapse on this one unseen family", not general generalization.**

## 5. Limitations (read before citing)
- Training and test graphs come from the same simulator family (d=30, n=2285, same Algorithms 1/2); learned gains are in-distribution except Section 4. No real data was used.
- Small grids; HGB's best setting is at the grid edge (depth 3, 200 iterations). MLP/HGB from scikit-learn only (no torch/xgboost available); 30 test graphs, so se are ~0.01 on AP.
- The learned scorers use two bootstrap runs (raw and adjusted); FA-Bag at the same total budget is reported above (B=40) and changes the picture by <0.01 AP.
- The corrected truth is the minimum max-linear DAG of the simulator; F1/SHD are on direct edges only. SHD here is the symmetric difference of directed edge sets.
- Thresholds are chosen on 20 val graphs; learned probabilities are well calibrated pooled over test but were not recalibrated per graph.
- Earlier figures in the v4 proposal PDF still use the old truth and the binary single-run baseline and should be regenerated before reuse.
- Not run (blocked: no R / no pip): S3ME, tailSCM, eSCM, river data; no external-method comparison is claimed.

## 6. Hypotheses / future work (not tested)
- Max-linear redundancy constraints (an edge j→i is redundant if A[i,j]=A[i,m]A[m,j]/A[m,m]) could prune projected graphs, but only in terms of estimated coefficients, never applied directly to neural probabilities; would need a coefficient-aware layer.
- A GNN/Transformer over the bootstrap evidence, and LLM-based priors, were deliberately not implemented.
- Whether gains persist for other d, n, tail indices, time-lagged data and real portfolios is unknown.

## Files
`python/v6_common.py, v6_audit_close.py, v6_fair60.py, v6_features.py, v6_learn.py, v6_budget_check.py, v6_collect.py, test_v6.py`; results in `results/v6/` (`V6_RESULTS.csv`, `V6_CONFIG.json`, `audit/`, `fair60/`, `features/`, `learn/`: per-graph test/val/SEM CSVs, thresholds, hyperparameter log).
