# V5 pilot report (PRELIMINARY: 10 paired seeds, B=30)
Branch `v5-pilot`. Old code and old results are untouched; old-truth V5 runs are kept in `results/v5/bench_OLDTRUTH_delta0/` (partial: c=4 had 7/10 seeds).
Reproduce: `python v5_audit.py; python v5_bench.py --reps 10 --cs 0,2,4; python v5_sem.py --reps 10; python baselines_bench_fixedtruth.py --reps 60 --cs 0,2,4 (+ --summarize); python v5_collect.py`.
Everything is in `results/v5/V5_RESULTS.csv` (long format: section, scenario, method, metric, mean, se, n, win_rate).

## 1. Audit findings (results/v5/audit/audit.txt)
| # | Item | Result |
|---|---|---|
| 1 | **Ground truth (BUG)** | `hard_threshold_dag(A, 0.0)` keeps on average **11.2 redundant edges per graph** (50.8 vs 40.5 edges; differs in 20/20 seeds). They are exactly equal to a two-step path up to floating point, so `A[i,j] > best + 0` is true by rounding noise. The corrected truth uses `delta=1e-9`: every remaining edge is a generating edge (`C[i,j]>0`, 0 of 1229 violations), and every removed edge was verified to equal a 2-step path within 1e-9. **All earlier simulation APs used the inflated truth** (about 20% spurious true edges), so absolute AP values were too low for every method. |
| 2 | Orientation | No truth edge points against the ancestor relation (0). Single run on clean data: 0 of 68 estimated edges reversed. Edge tuples are (parent, child) everywhere; `A[i,j]` means j is an ancestor of i. |
| 3 | Algorithm 1 / 2 sanity | On clean max-linear data Algorithm 1 orders 100% of ancestor pairs weakly correctly (97.5% strictly; 9 generations). Algorithm 2 with the true order: mean abs error 0.039 (mean A 0.055). Edge precision/recall at delta=0.1 with the true order only 0.52/0.79, so the threshold step is itself noisy. |
| 4 | Fréchet transform | Matches the theoretical quantiles (max 44.7 vs 44.7; median 1.201 vs 1.201). Real losses are 53% exact zeros; ties get distinct ranks by row order (bulk only). |
| 5 | Metric | AP: perfect 1.0; all edges reversed 0.054 directed but 1.0 skeleton; random 0.062 vs density 0.054. |
| 6 | Fairness / leakage | **Single-run was scored with a 0/1 score** (AP penalised by ties); a continuous score is now added (item below). Hyperparameters not tuned on V5 seeds; the factor proxy uses only the evaluated data; ranks are recomputed inside every bootstrap resample. Bootstrap RNG is shared across methods (common random numbers). |
| 7 | Reproduction of the paper | Not redone here: the earlier repository run (`run_pipeline.py`) already compares the order with the published order; the numeric paper graph is not available as a file. Not a new result. |

## 2. Fair benchmark, corrected truth (mean AP directed; 10 seeds; F1 and SHD of the thresholded graph)
Bagged methods use frequency >= 0.5 for F1/SHD; single-run methods use delta=0.1.
| Method | c=0 AP | c=2 AP | c=4 AP | c=0 F1 | c=2 F1 | c=4 F1 | c=0 SHD | c=4 SHD |
|---|---|---|---|---|---|---|---|---|
| Single run, binary score (published) | 0.39 | 0.21 | 0.12 | 0.59 | 0.42 | 0.28 | 44.6 | 64.6 |
| **Single run, continuous margin score (fair)** | 0.66 | 0.26 | 0.16 | 0.59 | 0.42 | 0.28 | 44.6 | 64.6 |
| Single run, continuous coefficient score | 0.49 | 0.20 | 0.13 | | | | | |
| FA only (continuous margin) | 0.67 | 0.60 | 0.61 | 0.60 | 0.56 | 0.59 | 41.2 | 41.7 |
| Bag only (L=20) | 0.81 | 0.52 | 0.36 | 0.75 | 0.50 | 0.37 | 21.8 | 41.7 |
| Bag, fixed order | 0.73 | 0.30 | 0.16 | 0.63 | 0.43 | 0.30 | 38.6 | 62.7 |
| **FA-RMLM-Bag (OLS, L=20)** | **0.80** | **0.76** | **0.76** | 0.77 | 0.74 | 0.72 | 18.4 | 22.4 |
Paired differences (FA-RMLM-Bag minus ...), mean +- s.e. [win rate]:
- vs single binary: +0.40 +- 0.02, +0.55 +- 0.04, +0.64 +- 0.06 [100%].
- **vs single continuous (fair): +0.13 +- 0.02, +0.50 +- 0.04, +0.60 +- 0.05 [100%].** The old headline gain without a factor (+0.40) was inflated by the 0/1 scoring; the fair gain is +0.13.
- vs FA-only continuous: +0.12 +- 0.02, +0.16 +- 0.03, +0.15 +- 0.01 [100%]: bagging adds value on top of factor removal.
- vs bag-only: -0.01 +- 0.02 (no factor; no cost), +0.24 +- 0.04, +0.39 +- 0.06 (c=2, 4) [90%].

## 2b. Corrected-truth rerun of the 60-replication baseline table (`results/baselines_fixedtruth/`, binary 0/1 single-run score as in the proposal)
| Method (directed AP) | c=0 | c=2 | c=4 |
|---|---|---|---|
| B1 single run (published) | 0.378 | 0.234 | 0.153 |
| B2 tail-coefficient order | 0.376 | 0.140 | 0.105 |
| B5 chi + tail-coef. order | 0.503 | 0.236 | 0.173 |
| B6 fixed-order bootstrap | 0.737 | 0.343 | 0.202 |
| A1 FA only (binary) | 0.423 | 0.399 | 0.410 |
| A2 bag only | 0.828 | 0.539 | 0.368 |
| **FA-RMLM-Bag** | **0.846** | **0.833** | **0.838** |
| Skeleton AP: rank correlation / FA-RMLM-Bag | 0.601 / 0.857 | 0.561 / 0.844 | 0.535 / 0.849 |
Same ordering of methods as the old table; absolute AP of every method is higher with the corrected truth (e.g. FA-RMLM-Bag 0.84 vs 0.74). The binary single-run column should be read together with the fair continuous baseline of Section 2 (0.66 / 0.26 / 0.16 on 10 seeds).

## 3. Ablations
- **Block length 5 / 20 / 40:** no measurable effect (FA-bag AP differences within +-0.014; all within about 2 s.e.).
- **Fixed vs re-estimated order (FA-bag):** re-estimating is better by +0.09 +- 0.02, +0.09 +- 0.03, +0.09 +- 0.01 [90-100%].
- **OLS vs PCA factor removal:** equivalent (FA-OLS minus FA-PCA: -0.003, +0.024, +0.003; none significant).
- **Oracle factor removal (diagnostic only):** gives 0.81 in every setting; practical OLS removal is within 0.01 (c=0), 0.05 (c=2) and 0.06 (c=4) of it, differences within about 1-1.3 s.e. (n=10), so OLS recovers most of the available gain.

## 4. Generalisation pilot: heavy-tailed additive SEM (not max-linear), 10 seeds
`results/v5/sem/`. Truth levels: direct edges (SEM DAG, 43 on average), ancestor pairs (97.5 on average), skeleton.
| Method | c=0 direct | c=0 ancestor | c=2 direct | c=2 ancestor | c=2 skeleton |
|---|---|---|---|---|---|
| Single binary | 0.36 | 0.32 | 0.34 | 0.30 | 0.39 |
| Single continuous | 0.66 | 0.50 | 0.37 | 0.35 | 0.42 |
| Bag only | 0.89 | 0.68 | 0.70 | 0.59 | 0.72 |
| **FA-RMLM-Bag** | **0.90** | 0.59 | **0.91** | **0.62** | **0.92** |
| Tail-coef. order single | 0.41 | 0.35 | 0.26 | 0.27 | 0.36 |
| chi oriented by tail-coef order | 0.65 | 0.62 | 0.28 | 0.32 | 0.38 |
| Rank correlation (skeleton only) | | | | | 0.76 (c=2), 0.81 (c=0) |
Findings: the method generalises to additive heavy-tailed data in direct-edge AP and skeleton AP; for ancestor relations bagging without adjustment is as good or better when there is no factor (0.68 vs 0.59), and chi+order is competitive (0.62). **Time-lagged links were not tested** (i.i.d. data).

## 5. River data and external methods: what actually worked
- **River-flow dataset with a reference graph: NOT run.** The Danube data ship only inside the R package graphicalExtremes (`data(danube)`), and the eSCM repository holds river data as `.RData`. No R is installed and `pip` cannot reach its index in this session (even `numpy` could not be downloaded), so `.RData` could not be read. Not substituted.
- **S3ME (official, R): blocked.** Needs R and R packages (MIT licence). Not installed (large dependency, no R).
- **tailSCM (official, Python): blocked.** `helper_util.py` imports `rpy2` (needs R), `tigramite`, `causaldag`, `mkl`; none available and pip is unreachable. The repository has no LICENSE file. Not run.
- **eSCM (official, R): blocked** for the same reason (R code and `.RData`); licence not checked.
- No substitute implementations were written. Local baselines in the benchmark (tail-coefficient order, chi, rank correlation) are our own simple versions and are labelled as such, not as these methods.

## 6. Limitations and unresolved
- 10 seeds, one dimension and density; results preliminary. Larger-seed rerun of the corrected-truth baseline table (60 reps) is in `results/baselines_fixedtruth/` when finished.
- **All earlier simulation numbers (headline, baselines, calibration, component sweep) used the inflated truth** and a binary single-run score; they must be regenerated before submission. The ranking of methods is expected to be unchanged, but absolute APs and the single-run gain are not.
- Ancestor-AP for FA-bag is lower than bag-only without a factor (0.59 vs 0.68); factor removal may remove true ancestral information when no factor exists.
- Real-data conclusions unaffected by the truth bug (no truth on real data) but real-data reproducibility used the binary single-run score in places (coefficient-valued versions were also reported).
- No external-method comparison and no river ground-truth test yet.
