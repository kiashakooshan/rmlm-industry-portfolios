# EQUI-EXT financial transfer — fixed retrospective experiment

## Decision and scope
The financial transfer study is complete. It was executed by the main research agent, not a separate independent evaluator. The previously written protocol, outer handoff, data and frozen models were kept unchanged. This is a negative transfer result on a particular predictive association task. It does not refute synthetic directed graph recovery, establish that a DAG is false, or test intervention effects. No training, threshold changes, architecture changes, GitHub actions or final-lockbox access occurred.

## Data, execution and verification
- Kenneth French 30 industry value-weighted daily return table and daily Fama/French factors, original CRSP 202610 vintage. Both archives have 26,360 daily rows (1926-07-01 through 2026-10-30). The aligned 2000–2025 analysis sample contains 6,539 complete observations; 21 test years 2005–2025, 5 preceding calendar years minus 5 final training observations; 1,251–1,255 training and 250–253 test observations per year. The test calendar years are disjoint, training windows overlap. 5,283 test observations per mode. Raw negative returns and market-residual losses; market regression fitted on training only. Residual outcomes use observed contemporaneous test market, not an unconditional ex ante forecast of raw losses. Retrospective data vintage; no exact historical-paper replication.
- Both raw data archives match the handoff and user uploads. Outer manifest hash `7d3afc8bc42318bf73d10afdcc9ccc35301814087b9614b0b9ae5329a51c8b4c`; all 6 outer, 37 preparation, 21 nested frozen entries checked (see input_verification.log for authoritative counts). Frozen manifest hash `6e6c7d9b91e301892b1b3d9c2de2d5e90f840fec367a04839a17b6160eb9d82e`. No changes to original pipeline. Python 3.13.5; Torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, sklearn 1.8.0, NetworkX 3.6.1, pandas 2.2.3, joblib 1.5.3. BLAS and OMP set to 1; GNN module sets Torch threads to 2. Six included unit tests passed. Replayed smoke: 674/678 arrays exactly identical; remaining 4 CTS rank arrays max difference 2.22e-16, all within tolerance. The real output audit verified all 8 output hashes, 42 successful window/modes, 924 binary masked acyclic graphs, 1,596 rows of ranking/forecast arithmetic. This is a structural and arithmetic check, not independent causal verification. All 11 frozen models ran; measured sum of model/window evaluation times about 18 seconds on this runtime, excluding setup, saving and audit.
- Protocol uses past 95% marginal quantiles, joint exceedance rates in the test year, common 30 fractional pair-unit ranking budget for prediction and tie-aware top overlap. Predictions are pairwise co-exceedance rates, not graph classifier probabilities. Primary neural cohort is 44–46 averaged at metric level; old 42–43 and all-five cohorts retained separately. No significance testing on years or pair-days. Local hash records are not an independently witnessed preregistration timestamp.

## Primary ranking and stability results
Macro means over 21 years. Spearman below is rank correlation with future joint exceedance rates, not a causal metric. Raw variant means pre-decoder model score ranking.

| Method | Raw loss Spearman | Market residual Spearman | Raw top-30 overlap | Residual top-30 overlap | Raw weighted Jaccard | Residual weighted Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| Spearman correlation | .39346 | .37035 | 5.3904 | 8.3343 | .76127 | .75428 |
| CTS | .38610 | .36186 | 5.6039 | 7.7314 | .66170 | .73099 |
| Empirical joint tail | .35474 | .30092 | 4.5733 | 6.9568 | .44611 | .56990 |
| HGB raw | .14957 | .29761 | 4.1715 | 7.9748 | .40653 | .64204 |
| MLP raw | .17660 | .30425 | 4.2288 | 7.2790 | .55031 | .63121 |
| GNN raw | .20753 | .28955 | 4.5016 | 7.1089 | .57606 | .60953 |
| HGB conditional | .12868 | .29021 | 4.4090 | 7.9057 | .42968 | .66342 |
| MLP conditional | .15223 | .28799 | 4.3500 | 7.3869 | .53702 | .64112 |
| GNN conditional | .17931 | .28189 | 4.5971 | 7.1485 | .57792 | .61115 |

Raw GNN ranking beats MLP by .03093 and HGB by .05796 (16/21 years in each case), but trails CTS by .17858 and Spearman by .18594 (wins 6/21 for each). Residual GNN ranking trails MLP by .01470 and HGB by .00806; trails CTS by .07231 and Spearman by .08080, wins 0/21 for each of the latter. The conditional score ranking reduces average rank correlation relative to the direct DAG-priority rank in all three model families in both modes. GNN conditional-direct deltas −.02771 raw (5 wins / 16 losses) and −.00766 residual (9/12). Some top-30 overlaps and Brier scores improve slightly, so do not equate this with failure on every metric. Overlapping training windows make stability descriptive, not independent evidence.

## Forecast comparison
Brier is mean squared error for joint event indicators, averaged across pairs and test observations then years. Lower is better. All rank methods use the identical common forecast construction with 30 pair units. Unrestricted empirical uses all 435 pairs and is an explicit different-budget reference.

| Method | Raw | Residual |
|---|---:|---:|
| Independent all | .02812127 | .00889954 |
| Empirical all | .02754973 | .00887763 |
| Empirical rank | .02805166 | .00888946 |
| Spearman rank | .02805348 | .00888840 |
| CTS rank | .02805312 | .00888880 |
| HGB raw | .02807247 | .00888832 |
| MLP raw | .02807021 | .00888969 |
| GNN raw | .02806871 | .00888967 |
| GNN conditional | .02806828 | .00888962 |

Unrestricted empirical has best average Brier in each mode among these methods; it spends no pair budget and is not a matched sparsity comparison. Among matched rank policies no compelling learned advantage is established. Mean raw co-exceedance frequency .02825583 versus residual .00893833; event support 65,086 versus 20,590 pair-days, not independent samples. Annual raw rates range .0001655 (2012) to .1564672 (2008); residual .0003649 (2010) to .0461224 (2008). Forecasts assume constant past rate per year; market adjustment changes the outcome. Do not compare Brier across modes as if the outcomes were identical. Rare-event prevalence can dominate Brier, and no significance claims are made. See paired_annual.csv and paired_summary.csv for all predeclared contrasts and descriptive year comparisons.

## Post-run diagnostic perspective (not tuning)
1. Input support: metadata of the 108 Benchmark II training graphs (train partition only) shows n=15–240, while real windows n=1251–1255. The 44 features explicitly contain log(n) at zero-based index 23. Using the original scaler, financial log(n) is 3.208–3.212 training scaler SD above its mean. This confirms a sample-size support shift, not its causal effect on failure. Financial time dependence, common market factors, heteroskedasticity, changing regimes, direction ambiguity, and synthetic training target all provide other plausible sources of shift. Do not clip log(n), refit or optimize these data retrospectively.
2. Operating point: candidate masks all have 150 unordered pairs, yet raw direct GNN seed 44 averages 136.86 edges, seed 45 119.43, seed 46 38.33. Residual MLP seed 46 has an empty direct DAG in all 21 years, and 18/21 empty conditional DAGs. A stable metric-average need not be a stable deployed graph. The threshold-independent ranking comparison still favors simple controls, so output density alone cannot explain the failure.
3. Estimand mismatch: a direct causal edge score is not a marginal joint tail probability. For chain A→B→C, A and C may be strongly associated although A→C is not a direct edge. A common cause can yield strong association without any edge between children. Our symmetric score max(s_ij,s_ji) discards orientation and evaluates a different target from directed graph recovery. A perfectly correct causal DAG could lose this forecast contest. The result establishes lack of incremental value for this particular transfer task; it is not evidence that an unobserved financial DAG is incorrect. Conversely, success would not establish causality.
4. Market residualization may reduce a common component but cannot guarantee removal of hidden confounding and may itself change dependence. No trading or investment advice follows. This study is retrospective; factor data revisions and calendar windows are limitations. No point-in-time portfolio backtest.

## Decision
Do not promote EQUI-EXT as a superior real financial risk forecaster or causal financial network estimator. Keep this case study in the manuscript as an honest negative transfer boundary. Do not select a winning seed or year. No new development on consumed financial years. If later exploring large-n invariance or predicting tail associations through ancestor/closure features, use an explicitly separate hypothesis, independent synthetic designs, and genuinely fresh financial periods. Such a follow-up is not required to complete the present paper.

Source hierarchy: financial_results/manifest.json and per_year.csv, cohort_new_per_year.csv, predictions.npz and window_ledger.csv are original run outputs; analysis/ is a separate descriptive analysis; original handoff and hashes are preserved. Re-run instructions in REPLAY.md. The proposed final evaluation plan is not yet a finalized independently committed lockbox protocol.
