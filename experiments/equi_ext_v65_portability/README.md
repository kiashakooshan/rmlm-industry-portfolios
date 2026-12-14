# EQUI-EXT | Cross-dataset development pilot, 14 Dec 2026

This standalone experiment does not change the original repo or qualify V6.4.
All cases here are consumed development data. No models trained. No reserved IDs.
Use Python 3.11+ with numpy 2.3.5, scipy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0.
Run from this directory. Omit the .rda argument for synthetic-only replay (overwrites CSVs).
For full replay download data/danube.rda from https://github.com/cran/graphicalExtremes
(Git blob ca2e86fa7d8786536b95d0a7324ef04150b3f979). No river data redistributed.
The reader is restricted to that binary, checks dimensions, and reads only
data_clustered and flow_edges. See man/danube.Rd. Source Bavarian Environmental Agency.

    sha256sum -c frozen.sha256
    python run.py danube.rda
    python controls.py danube.rda
    python stress.py danube.rda

For new data use scores(X) from score.py and conditional(X) from stress.py on
a complete numeric matrix with nonconstant columns and enough upper-tail events.
Larger values must represent more extreme outcomes. Drop IDs and timestamps.
Scores are [source,target]. Exclude diagonals. Scores are neither calibrated
probabilities nor a DAG. No direction should be inferred from physical adjacency.

## Reading the evidence
protocol.txt and score.py were hashed before the initial scoring, locally only.
The shared numerical seed prefix 20261214 with d and rep identifies each of 12
independent DAGs, paired with and without latent shocks. Inspired by the ER part of
https://github.com/MengranLi-git/S3ME/blob/main/R/generators.R
(blob 53e42712d0b3546dfdb4043e1bb14fbe36b2c772def), independent Python implementation,
no proxies, no execution of S3ME. All direct generating edges are targets even
if observationally redundant. This differs from minimal RMLM graph recovery.
Each CSV row is one graph condition, not an independent trial across conditions.
AP uses sklearn tie groups. All synthetic off-diagonal ordered pairs are included.
Danube uses 428 clustered observations, 31 stations, 30 physical connections
among 465 unordered pairs. Max across directions. One descriptive network only.

For q=.90,.95 compute within-column average ranks divided by n+1.
T denotes exceedance indicators. O is cosine overlap of T columns.
G_ij is the mean rank fraction of j where i exceeds q, a finite-threshold
causal tail coefficient style baseline (Gnecco et al., Causal discovery in
heavy-tailed models). Average O, O*(1+G-G.T), and G over thresholds to
obtain overlap, directional D, and conditional_only. Path = D_ij minus
max_k D_ik D_kj with diagonals excluded. This heuristic has no closure guarantee.
controls.csv adds G and reverse D after observing the primary run.
G led every cell mean, including Danube (0.703 vs 0.659 path).
stress.csv uses new namespace [20261215,d,rep], 16 DAGs paired across
max and additive positive Pareto(2) SEMs, no confounding, n=600.
G also led there. One joint row/column permutation per input checked for G,
and for original scores on initial cases. Tolerance 1e-12.
These small exploratory checks do not establish superiority or identifiability.
Do not compare with earlier MLP AP across different cohorts.

Next comparison: freeze G as a baseline. Evaluate weak edges, hubs, hidden
drivers and indirect-only errors on new development families. Compare official
S3ME with proxy access explicitly separated. Only consider learning residual
corrections if they beat G under held-out graph families with graph-level intervals.
