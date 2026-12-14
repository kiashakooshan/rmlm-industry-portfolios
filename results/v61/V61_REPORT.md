# V6.1 — Rigorous Validation of Learnable Edge Reliability

Branch `v61-pilot` (from `v6-pilot`; all V5/V6 code and results untouched). Synthetic data only. "Completed" = run and reported below; hypotheses are in §9. All differences are **paired at graph level** (mean of per-graph differences, normal 95% CI from the graph-level s.e., plus a 2000-resample graph bootstrap CI in `V61_RESULTS.csv`). No edge-level CIs are used. Abbreviations: AP = average precision of the directed edge ranking; B40 = FA-RMLM-Bag with 40 adjusted bootstraps (the same 40 pipeline runs as the 20 raw + 20 adjusted used by the learned scorers).
Related: `V61_FEATURE_AUDIT.md` (leakage audit, equivariance finding), `V61_RESULTS.csv` (2837 rows), `tables/`, `plots/`, `learn/` (raw per-graph results), `V61_CONFIG.json`.

## 0. Headline
1. On **120 independent test graphs** (3 disjoint blocks of 40; 3 independent train/val/test splits with 160/20/40 graphs) the learned scorers beat the **budget-matched B40 baseline**: directed AP MLP 0.858 vs 0.790 (**+0.068**, 95% CI [0.058, 0.077]), HGB +0.057 [0.048, 0.066], LR +0.032 [0.025, 0.039]; fixed-weight fusion −0.015 [−0.023, −0.008] (no gain). The MLP gain is positive in all three splits (+0.077, +0.062, +0.065).
2. Doubling the bootstrap budget helps FA-Bag only a little (+0.015 [0.009, 0.020] AP), so the learned gain is not a budget artefact.
3. OOD: the gain over B40 persists in nearly every shifted setting (density, factor strength, d, n, tail index, three additive-SEM families, leave-one-family-out), but each OOD cell has only 10–20 graphs; two cells (c=8 for LR/HGB, density 0.02) have CIs including 0.
4. **The audit found a real defect in the estimator, not in the learner:** Algorithm 1/2 orders nodes inside a generation by label, so the features (and learned scores) are *not* permutation equivariant (§2). Average AP is unaffected, per-pair scores are noisy. A label-free ordering fixes bootstrap-frequency equivariance exactly and raises FA-Bag AP by about 0.02 (diagnostic, §2).
5. Symbolic: greedy DAG projection guarantees acyclicity (learned edge sets are cyclic in 25–45% of graphs when thresholded) at essentially no accuracy cost; the coefficient-aware max-linear pruning gives small precision gains (heuristic with estimated coefficients). Neither is a source of the main gain.

## 1. Setup (as run)
Pool of 300 max-linear graphs (d=30, n=2285; structure ER/hub/layered; density .05/.1/.15; factor c ∈ {0,1,2,4}; node labels randomly permuted), B=20 bootstraps on raw and on market-adjusted data. 21 observable per-ordered-pair features (§ audit). Labels = corrected minimum max-linear DAG (δ=1e-9). Models: scikit-learn LR / MLP / HistGradientBoosting; hyper-parameters, thresholds, pruning tolerance and Platt recalibration on validation graphs only. Raw per-graph results: `learn/test_per_graph.csv`, `learn/val_per_graph.csv`, `learn/ood_per_graph_per_model.csv`, `learn/lofo_per_graph.csv`; splits in `learn/splits.json`; hyper-parameter log in `learn/hyperparameter_log.csv`. MLP seed sensitivity (split 0, 5 seeds): test AP 0.846–0.855 (`learn/mlp_seed_sensitivity_split0.csv`).

## 2. Permutation equivariance (Task 2) — **not satisfied, cause identified**
24 pool graphs, node labels of the data permuted, features recomputed with identical bootstrap rows, permutation undone (`equivariance/`).
- Exactly equivariant: `chi`, rank correlation, tail-coefficient scores, PCA features. Nearly: order-stability (≤0.2% of pairs). **Not**: bootstrap frequencies (21–27% of pairs change, up to 0.9), margins (33%), coefficients (21–26%).
- Learned scores after undoing the permutation: 21–46% of pairs differ by >1e-3 (mean abs diff 0.006–0.017, max up to 0.9); directed AP changes by −0.00004 to +0.007; 4–7 of 28–36 projected edges per graph change.
- Cause: `algorithm1` returns generations as `sorted(node indices)` and `algorithm2` reads that as an order. PCA sign ambiguity is not involved (absolute loadings). Index tie-breaking of the DAG projection is not the problem either: with identical scores and permuted labels 0 edges change (24 graphs), with index or label-free tie-breaking.
- Diagnostic variant (`v61_canon.py`, `v61_canon_run.py`; split 0 only, same graphs): within-generation order by a label-free tail-coefficient score (direction chosen on validation graphs). Adjusted bootstrap frequencies become exactly equivariant. All methods improve, including the baselines, e.g. directed AP (split 0, 40 test graphs): B40 0.801 vs 0.779, MLP 0.869 vs 0.856, HGB 0.861 vs 0.841, LR 0.841 vs 0.814; the learned gain over B40 stays: MLP +0.068 [0.051, 0.085], HGB +0.061 [0.048, 0.073], LR +0.041 [0.029, 0.053], fusion +0.003 [−0.007, 0.013]. Residual non-equivariance remains (features: 1.9% of pairs; scores: max 0.06–0.08 on 0.3–1.1% of pairs; source not isolated). **This variant changes Φ and was not used for any other table.**

## 3. Main comparison, 120 independent test graphs (`tables/main_120_test_graphs.csv`)
Thresholded metrics use validation-selected thresholds (no projection). Mean over graphs; Δ vs B40 with 95% CI.

| method | AP dir | AP skel | AP anc | F1 | SHD | Brier | ΔAP dir vs B40 | ΔF1 vs B40 |
|---|---|---|---|---|---|---|---|---|
| raw bag (B=20) | 0.566 | 0.621 | 0.553 | 0.499 | 39.9 | 0.037 | −0.224 [−0.258, −0.189] | −0.224 [−0.254, −0.195] |
| FA-Bag B=20 | 0.775 | 0.806 | 0.615 | 0.711 | 23.0 | 0.025 | −0.015 [−0.020, −0.009] | −0.012 [−0.020, −0.005] |
| **FA-Bag B=40** | 0.790 | 0.816 | 0.626 | 0.723 | 22.0 | 0.024 | — | — |
| fixed-weight fusion | 0.775 | 0.804 | 0.619 | 0.700 | 24.2 | 0.024 | −0.015 [−0.023, −0.008] | −0.023 [−0.034, −0.013] |
| logistic regression | 0.822 | 0.841 | 0.714 | 0.765 | 20.8 | 0.018 | +0.032 [0.025, 0.039] | +0.042 [0.030, 0.053] |
| MLP | **0.858** | 0.871 | 0.761 | 0.784 | **18.2** | 0.016 | **+0.068 [0.058, 0.077]** | +0.061 [0.049, 0.073] |
| gradient boosting | 0.847 | 0.863 | 0.745 | 0.775 | 19.8 | 0.017 | +0.057 [0.048, 0.066] | +0.052 [0.040, 0.063] |
| MLP, no graph/ctx features | 0.844 | 0.857 | 0.760 | 0.775 | 19.6 | 0.017 | +0.054 [0.045, 0.063] | +0.052 [0.040, 0.064] |

Win rates vs B40 (AP dir): MLP 88%, HGB 88%, LR 76%. Per split (40 graphs each, Δ vs B40): LR +0.036/+0.029/+0.031, MLP +0.077/+0.062/+0.065, HGB +0.062/+0.048/+0.060, all CIs above 0 (`tables/per_split.csv`). By factor strength and structure: `tables/AP_dir_by_c.csv`, `AP_dir_by_family.csv`. The splits share training graphs, so they are not independent replications of *training*; the 120 test graphs are independent.

## 4. Feature ablation (`tables/ablation_AP_dir.csv`)
Directed AP on the same 120 graphs; Δ vs B40; Δ vs the model's own full feature set in brackets. Hyper-parameters are those selected for the full set.

| feature set | LR | MLP | HGB |
|---|---|---|---|
| full (21) | 0.822 | 0.858 | 0.847 |
| no graph diagnostics (18) | 0.817 (−0.005) | 0.852 (−0.006) | 0.846 (0.000) |
| pair-only, no graph/context (16) | 0.815 (−0.006) | 0.844 (−0.013) | 0.842 (−0.005) |
| bootstrap features only | 0.779 | 0.786 | 0.786 |
| tail dependence + tail coefficients only | 0.291 | 0.355 | 0.354 |
| causal-order (order stability) only | 0.277 | 0.244 | 0.297 |
| factor-adjusted only | 0.778 | 0.790 | 0.794 |
| raw only | 0.642 | 0.690 | 0.687 |
| raw + adjusted | 0.816 | 0.841 | 0.840 |

Reading: (i) bootstrap features alone or adjusted features alone are about B40-level (Δ vs B40 −0.012 to +0.004); the learned gain needs raw **and** adjusted evidence plus the pair/context features. (ii) Raw-only is far worse than FA-Bag, so learning does not replace factor removal. (iii) Tail-dependence-only and order-only features cannot find edges (they are nearly symmetric or one-dimensional) but carry ancestor information (AP anc 0.53–0.70). (iv) Graph-level diagnostics add 0.000–0.006 AP: statistically nonzero for LR and MLP, zero for HGB, practically negligible. Rule applied: they are retained in the headline "full" model for comparability with V6, and the `no_ctx` variant (no graph-level features, no d-dependent sums) is reported alongside; it loses 0.005–0.013 AP.

## 5. Calibration (`tables/calibration.csv`, `reliability_bins.csv`, `plots/reliability_pooled.png`, `plots/graph_level_calibration.png`)
Binning: ECE with 10 equal-width bins on [0,1] and with 10 equal-mass bins (both reported); reliability diagram uses fixed bins [0,.005,.01,.02,.05,.1,.2,.4,.6,.8,1] with ≥20 pairs per plotted point because prevalence is ≈5%. Slope/intercept: logistic regression of the label on logit(p) (p clipped to [1e-3, 1−1e-3]); CITL = offset that matches mean prediction to prevalence. Recalibration = Platt scaling fitted on validation pairs, applied to test; test labels are used only to measure. Pooled over the 120 test graphs:

| scores | Brier | ECE (width) | ECE (mass) | slope | intercept | CITL |
|---|---|---|---|---|---|---|
| FA-Bag B40, raw | 0.0241 | 0.0243 | 0.0307 | 0.91 | −0.88 | −0.80 |
| FA-Bag B40, recalibrated | 0.0219 | 0.0107 | 0.0108 | 1.05 | 0.06 | −0.04 |
| LR, raw | 0.0184 | 0.0018 | 0.0016 | 1.01 | 0.04 | 0.01 |
| MLP, raw | 0.0162 | 0.0026 | 0.0013 | 0.97 | −0.00 | 0.05 |
| MLP, recalibrated | 0.0162 | 0.0019 | 0.0027 | 1.01 | 0.14 | 0.12 |
| HGB, raw | 0.0172 | 0.0024 | 0.0027 | 1.10 | 0.19 | 0.02 |

Graph level (expected ÷ observed edges per graph, mean (sd)): FA-Bag B40 raw 1.91 (0.98) → recalibrated 1.28 (0.64); LR 1.04 (0.18); MLP 1.00 (0.15); HGB 1.04 (0.21). Mean per-graph Brier: B40 0.0241 → recal. 0.0219; MLP 0.0162. The learned probabilities are already well calibrated pooled and per graph; the raw bootstrap frequencies over-predict (edge counts about 1.9×), and even after recalibration are less sharp (Brier) and have wider graph-to-graph spread. Caveats: the shuffled-label control's raw slope (−19.5) is a degenerate near-constant-score artefact; slope/intercept of frequencies are affected by the clipping of exact 0/1 values; calibration is measured in-distribution (pool), not under OOD shift.

## 6. Symbolic module (`tables/symbolic.csv`)
Variants: none (threshold), **projection** (greedy acyclic insertion by score, label-free secondary key; **hard constraint**: acyclicity, guaranteed for any DAG model), **projection + max-linear pruning** (drop (j,i) if a two-step path j→m→i inside the projected set explains the estimated coefficient: Â[i,m]Â[m,j]/Â[m,m] ≥ (1−τ)Â[i,j], τ selected on validation from {none, .02, .05, .1, .2, .3}). The pruning is a **hard constraint only for a true minimum max-linear DAG with exact coefficients**; with estimated coefficients and τ>0 it is a **heuristic**. It never touches the neural probabilities directly (it prunes the edge set using the estimator's coefficient matrix) and is **not applied to SEM data** (rows for SEM equal "projection").
- Cyclic graphs after thresholding: FA-Bag B40 0.8%, MLP 25%, HGB 33%, LR 35% on the pool test set (OOD: 24–46% for learned scorers). After projection: 0% everywhere (verified on all test and OOD graphs).
- Projection effect on F1: within ±0.002 of "none" for every method (CIs include 0 except precision +0.005 for LR/MLP); SHD −0.1 to −0.2 for LR/MLP; HGB is the exception (precision −0.010, recall +0.012, SHD +0.15, CI includes 0).
- Pruning effect vs projection (test): precision +0.001 to +0.011, recall −0.001 to −0.003, F1 +0.001 to +0.004 (LR +0.004 [0.002, 0.005]; MLP +0.001 [0.000, 0.002]), SHD −0.1 to −0.6 (LR −0.63 [−0.85, −0.40]; MLP −0.13 [−0.21, −0.04]). Selected τ was 0.02–0.2 or none (`models/split*.pkl`). Honest reading: a small, consistent but practically minor heuristic gain; the main benefit of the symbolic layer is validity.

## 7. Out-of-distribution tests (`tables/ood.csv`; per-graph metrics averaged over the 3 split models; Δ vs B40 [95% CI], MLP unless stated; n graphs per cell 10–20, so CIs are wide)
**A. Unseen topology (leave one family out; test on all pool graphs of the family, 96–102 graphs).** Held-out ER: MLP 0.841 (+0.037 [0.029, 0.045]); hub: 0.887 (+0.032 [0.021, 0.043]); layered: 0.765 (+0.068 [0.059, 0.076]). LR on hub: +0.002 [−0.006, 0.010] (no gain). Cost of not having seen the family, on the same graphs vs the in-family model: MLP −0.011 / −0.020 / −0.037 AP (`tables/lofo.csv`).
**B. Density and factor strength.** density 0.02: +0.025 [−0.009, 0.060]; density 0.25: +0.085 [0.068, 0.102]; c=0.5: +0.085 [0.061, 0.109]; c=8: MLP +0.037 [0.011, 0.062], LR +0.005 [−0.018, 0.028], HGB +0.019 [−0.007, 0.046].
**C. Dimension / sample size.** d=15: +0.036 [0.013, 0.059]; d=50: +0.036 [0.003, 0.069] (HGB +0.043, `no_ctx` MLP +0.045 [0.027, 0.063]); n=600: +0.088 [0.045, 0.131]; n=6000: +0.032 [0.012, 0.052]. The models were trained only at d=30, n=2285; d-dependent features (`outstr`, `instr`) are a known risk but `no_ctx` is not clearly better here.
**D. Tail shift.** Max-linear data with the factor's tail index changed: α_f=1.5 +0.066 [0.028, 0.103]; α_f=4 +0.107 [0.077, 0.137]. Max-linear structure itself is invariant to monotone marginal transforms (the pipeline works on ranks/Fréchet scores), so noise-law changes are tested on SEMs: linear SEM with Fréchet α=1.5 +0.060 [0.039, 0.081]; α=4 +0.063 [0.015, 0.111]; log-normal noise +0.034 [0.018, 0.051].
**E. Mechanism shift (max-linear training → additive heavy-tailed SEM, no retraining).** Three SEM families, 20 graphs each (c ∈ {0,2}): linear ER +0.056 [0.036, 0.076]; linear hub +0.087 [0.061, 0.112]; mildly nonlinear additive (slowly-varying distortion) +0.062 [0.039, 0.084]; LR gives +0.060/+0.074/+0.076. Fixed fusion: −0.012 to +0.018.
**Original vs extremal DAG (SEM).** The evaluation target must be fixed: for a linear additive SEM with coefficient matrix B, the *original* DAG is supp(B). The *extremal* DAG is defined here operationally as the minimum max-linear DAG (δ=1e-9) of A=(I−B)^{-1}; for linear SEMs it contains every original edge and adds edges explained only by parallel paths (e.g. 52.0 vs 45.1 edges/graph in linear ER, 47.8 vs 41.8 in D/Fréchet 1.5, 32.2 vs 31.0 in linear hub). It is undefined for the nonlinear SEM. Results are reported separately (AP direct vs AP extremal, MLP vs B40): linear ER 0.952 vs 0.918 (Δ vs B40 +0.056 vs +0.072); linear hub 0.977 vs 0.973 (+0.087 vs +0.099); Fréchet 1.5 0.969 vs 0.924; log-normal 0.962 vs 0.917; Fréchet 4 0.816 vs 0.803. All scorers score lower against the extremal target, and the learned gain over B40 is similar for both targets. Ancestor AP is in `tables/ood.csv`. This is an operational convention; no theorem about equivalence of the two targets is claimed.
**What is and is not claimed.** The learned scorers did not collapse in any of these ~20 shifted settings and improved on B40 in most; this is evidence of robustness *within heavy-tailed, directed, positive-coefficient models of d ≤ 50*. It is not evidence of generalization to real data, other tail laws without positive dependence, time series, or mechanisms outside the three SEM families.

## 8. Limitations
- All data are synthetic; train and in-distribution test share one generator family. OOD cells have 10–20 graphs; OOD CIs are conditional on the three trained models (the three models are not independent).
- Equivariance fails for the current Φ (§2); the canonical-order variant was only run for split 0, and is not the headline.
- Small hyper-parameter grids; scikit-learn models only; MLP seed sensitivity measured on split 0 only (±0.004 AP).
- Ablation models reuse the full-set hyper-parameters; ancestor and skeleton AP are secondary targets of a model trained on direct edges.
- The extremal-DAG target is operational. The ML pruning uses estimated coefficients and is heuristic.
- External methods (S3ME, tailSCM, eSCM) and real data (river, S&P industry portfolios) are still not run; the v4 proposal figures still use the old truth/binary baseline.
- Calibration is not evaluated under distribution shift.

## 9. Hypotheses / future work (not tested)
- A canonically ordered (equivariant) Φ and a retrained learner on all splits and OOD sets; investigate the residual 1.9% non-equivariance.
- Whether the gain survives real data (non-synthetic labels are unavailable; proxy evaluation needed).
- Equivariant set/graph models (explicitly not implemented here).

## Reproduce
`python/` scripts in `V61_CONFIG.json` (`commands`); tests: `python test_v61.py` (5 pass: pruning rule, projection acyclicity/tie-breaking, SEM extremal ⊇ direct, ML truth = extremal). Generation of all features ≈ 25 min on 2 cores, B40 baselines ≈ 25 min, learning ≈ 5 min.
