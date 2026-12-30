# Independent frozen neural evaluation | 48 synthetic OOD graphs

**Finding.** The two frozen GNN checkpoints averaged 0.59840 conditional directed F1, ahead of the MLP by 0.01324 and HGB by 0.02008. Each matched seed favored the GNN on mean F1. The advantage varies by mechanism. Spatial saturation accounts for approximately 77% of the aggregate GNN–MLP gap and 95% of the GNN–HGB gap, calculated as that family's mean difference divided by the sum of four equally weighted family differences. Absolute performance there is poor. These results support a modest advantage of the supplied GNN pipeline on this particular transfer panel. They do not establish a general advantage across training runs, mechanisms or real data.

## Integrity and execution

The external SHA-256 of SHA256SUMS was 09a0f50c15489c31f20e4b6925cdf3670a834d36fbeabc230c6818d9fc949a07. It matched. All 15 listed files passed before execution and again during scoring. The submitted joblib file is byte-identical to the previously evaluated HGB model archive member. The separate prior labels were not used. Checkpoint state counts are 5,169 GNN and 5,201 MLP parameters, a 32-parameter difference. The 44 features, checkpoints, weights, epochs, thresholds and code were used as supplied.

Only 48 opaque-named observation CSVs entered predict_frozen.py. Targets were written to a sibling directory. The supplied predictor ran once and saved 240 raw scores, 240 masks and 480 DAG matrices. The output manifest SHA-256 is 2f08d58684d1581b12139d8a10c0ff69a29bff272a4032a95419b1ad49d054f4. The manifest and every output were hashed before scoring. See receipts/frozen.sha256 and time records. Times are local execution records, not external timestamp attestations. No verification or inference failures, missing predictions, cycles, off-mask edges, budget discrepancies or empty estimates. No fitting, tuning, additional baseline runs or repository changes.

The compatible environment used Python 3.12.16 versus the producer's 3.13.5. Torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and NetworkX 3.6.1 matched the handoff. pandas 2.2.3 and joblib 1.5.3 were used. No approximate predictor was substituted.

## Design

Each mechanism crosses d=24 or 64 with d or 3d true edges, three independent replicates each. Each graph has 256 rows. Unlike the prior uniform forward-edge design, forward pairs were sampled without replacement with family-specific weights. Node order was independently permuted. Coefficient magnitudes were uniform from .45 to .90. Ground truth is the sampled observed directed graph, with signs ignored. Redundant max edges can be statistically indistinguishable. No minimal-DAG reinterpretation was used.

- **Hub Fréchet.** Source propensity is one plus a Pareto(1.1) excess. Independent Fréchet innovations of shape 1.3 compete with weighted parents by maximum. This retains a familiar structural form while changing topology and innovations.
- **Block L3.** Three shuffled blocks, 12-fold within-block sampling weight, lognormal shocks with log SD 1.1, and a cubic norm combining innovation and weighted parents.
- **Layered signed.** Four forward layers with adjacent-layer weight 1 and skip weight .15, Student t(3) innovations and random signed linear contributions scaled by inverse square root of indegree. Negative effects stress upper-tail features.
- **Spatial saturation.** Uniform planar positions, exponentially decaying link propensity at length .14, Gamma(1.4,1) innovations and saturating parent response x/(1+x/3), with inverse square-root indegree scaling.

Each mechanism changes several factors at once. OOD refers to these specified synthetic shifts relative to Benchmark II. Dimensions fall within the earlier size range. This panel has neither real observations nor a claim of exhaustive distributional novelty.

## Metrics and timing

Graph-level means give each graph equal weight. For neural models each graph's metrics were averaged over seeds 42 and 43 before aggregation and resampling. No scores or DAGs were ensembled. Raw directed AP uses all ordered off-diagonal pairs with score ties grouped. Screening recall measures true adjacencies available in the symmetric top-5d mask. Both are shared by direct and conditional outputs. The supplied program emits no separate post-refinement continuous ranking. F1, precision and recall use directed edges. SHD charges one edit for a reversal. The scorer independently cross-checks AP, SHD, containment, shape, binary validity, acyclicity and counts.

Time in milliseconds is the mean cost per checkpoint per graph for both DAGs together, including shared feature extraction once. The supplied logger combines scoring, both decoders and DAG checks. Direct-only and refinement-only times cannot be isolated. Mean shared feature time was about 42.37 ms. Joint time appears in both mode rows in the CSV and must be counted only once. Seed averaging reflects a typical individual run.

|Family|AP|Screen recall|Direct F1|Conditional F1|Conditional precision|Conditional recall|Conditional SHD|Joint ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|GNN|.68297|.79539|.58917|.59840|.87403|.54814|47.92|68.48|
|MLP|.67723|.78932|.57577|.58516|.91413|.53232|48.07|67.32|
|HGB|.67461|.79659|.56430|.57832|.89969|.53277|48.90|71.96|

|Checkpoint|Threshold|AP|Screen recall|Direct F1|Conditional F1|Precision|Recall|SHD|Joint ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|GNN 42|.4|.68246|.79456|.57739|.58656|.89433|.53707|48.00|68.24|
|GNN 43|.4|.68349|.79622|.60096|.61024|.85374|.55921|47.83|68.71|
|MLP 42|.4|.67780|.79130|.56759|.57674|.91846|.52619|48.33|67.48|
|MLP 43|.3|.67665|.78733|.58396|.59359|.90979|.53845|47.81|67.17|

Precision, recall and SHD in the checkpoint table are conditional. Both modes are detailed in tables/checkpoint_overall.csv. The GNN traded precision for recall. Different frozen validation thresholds confound pure architecture attribution. The common .4 threshold seed-42 comparison gives +.00982 F1 [.00431,.01545]. Seed 43 gives +.01665 [.01135,.02165]. GNN 42 scored below MLP 43. Only two trained seeds were available.

## Paired contrasts and uncertainty

|First minus second|Mean ΔF1|95% percentile interval|Win / tie / loss|
|---|---:|---:|---:|
|GNN − MLP conditional|+.01324|[.00931,.01707]|30 / 5 / 13|
|GNN − HGB conditional|+.02008|[.01410,.02618]|29 / 7 / 12|
|GNN − MLP direct|+.01340|[.00867,.01794]|33 / 5 / 10|
|GNN − HGB direct|+.02487|[.01938,.03040]|33 / 8 / 7|
|GNN conditional − direct|+.00923|[.00704,.01153]|32 / 12 / 4|
|MLP conditional − direct|+.00939|[.00697,.01191]|29 / 12 / 7|
|HGB conditional − direct|+.01402|[.00961,.01855]|26 / 18 / 4|

GNN minus MLP AP was +.00575 [.00428,.00726] and screen recall +.00608 [.00376,.00832]. GNN minus HGB AP was +.00836 [.00526,.01146], while screen recall was −.00119 [−.00620,.00421]. The conditional GNN–MLP SHD difference was −.156 [−.729,.417]. Refinement improved mean F1 across all three families. There is no evidence here of a uniquely GNN-specific refinement advantage.

Paired bootstrap draws used seed 284901715 and 10,000 resamples. Three graph IDs were sampled with replacement inside each of 16 fixed family × dimension × edge-count cells. The same weights apply to both methods and all metrics. Family-specific contrasts restrict draws to four cells. Intervals are pointwise, conditional on the frozen checkpoints and design, with only three independent replicates per cell. They omit retraining variability and carry no multiplicity correction.

|Mechanism, 12 graphs each|GNN conditional|MLP conditional|HGB conditional|GNN − MLP 95% interval|
|---|---:|---:|---:|---:|
|Block L3|.94905|.94783|.94439|[−.00716,.00899]|
|Hub Fréchet|.90160|.89832|.89321|[−.00692,.01376]|
|Layered signed|.36192|.35410|.37132|[.00086,.01639]|
|Spatial saturation|.18103|.14042|.10437|[.03595,.04541]|

On layered signed graphs HGB scored higher than GNN by .00940, with the paired GNN-minus-HGB interval spanning zero. Near-zero differences on the two highest-scoring families and low absolute scores on the other two limit claims of broad generalization.

## Package guide

- ledger.csv links each fresh seed, graph ID, design cell and two hashes. inputs/ and targets/ are separate. source/ preserves the supplied files. receipts/ contains verification records.
- predictions/ contains the original output manifest, environment, timings, input bindings and compressed arrays. tables/checkpoint_graphs.csv and family_mean_graphs.csv give all individual and seed-averaged results. Paired files give differences and intervals. Undefined columns for refinement-only contrasts concern shared quantities.
- Run python -B score.py in the extracted root to verify frozen hashes and recompute scores. For independent reproduction copy generate.py, protocol.md, source/, infer.sh, score.py and receipts/design.sha256 into an empty working directory retaining the same layout. Run python generate.py, bash infer.sh, then python -B score.py. Expect new timing hashes. The original freeze is retained in this archive.
