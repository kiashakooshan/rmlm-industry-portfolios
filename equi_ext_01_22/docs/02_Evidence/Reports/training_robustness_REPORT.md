# EQUI-EXT | Independent training robustness and reliability

**Paper decision.** A qualified claim about the supplied GNN versus the near-parameter-matched MLP is supported. Across three new matched training runs the GNN gained 1.44 percentage points in conditional directed F1 on fresh synthetic draws. Each pair favored the GNN. Excluding spatial saturation reduced the gain to 0.71 points. Evidence against HGB depends on the panel composition. The validation precision control was infeasible for every complete matched pair. General neural superiority, a gain at matched precision and real-world transfer remain unestablished. Keep HGB as a reference.

**Suggested wording.** “On 48 new draws from four previously studied synthetic transfer families, the GNN pipeline improved conditional directed F1 over a comparably sized MLP by 1.44 percentage points on average across three matched training seeds (paired stratified graph bootstrap 95% interval 1.03–1.86 points). The difference remained positive on average after excluding spatial saturation. The GNN traded precision for recall, and no matched seed pair met the prespecified validation precision requirement for both architectures.”

## Design and execution

The original 23-entry outer and 15-entry nested manifests matched their committed hashes. The public Benchmark II archive matched 67f8f2da4407ae6cf9535aa1f1651678fd65fcf23b2bfc1588a0cace40d1cafe. The unmodified runner filtered ledger metadata and loaded data only for 108 training and 108 validation graphs directly from the ZIP. No challenge labels, final lockbox, R experiments, GitHub operations or changes to original models. No implementation patch or incomplete training run. Original HGB and seed 42/43 primary settings and weights were checked after bundle construction and after inference. The new artifacts are isolated in retrain_run.

After the training freeze and its independent verification, generate_replication.py generated exactly 48 graphs. For each of block L3, hub Fréchet, signed layered and spatial saturation, dimensions 24 and 64 were crossed with d and 3d links and three independent replicates. Each graph has 256 observations. Node order is permuted. Only the seed namespace and docstring changed from the earlier generator. No overlap with the previous 48 IDs, seed values, observation or target digests. This is replication within familiar OOD families. It tests new random draws and initializations. The mechanisms were known to developers.

The predictor received only panel/inputs. The separate target files, ledger, analysis plan and input digests were committed before inference. Both output manifests were verified and hashed before scoring. The primary and auxiliary runs generated 1,056 and 672 DAGs, respectively. All 1,728 were binary, acyclic, within mask and matched logged counts. No execution failures. Seven primary and eleven auxiliary estimates were empty, including compatibility runs. Empty predictions receive zero precision. There were 864 model/graph score matrices and masks. Every mask matched the symmetric top-5d rule with boundary ties, and AP and SHD passed independent formula checks. Receipts are local integrity records, without independent time attestation.

## Primary results

Use the three new checkpoints per architecture. Metrics are computed separately for each model and graph, then averaged across the three seeds on the same graph before taking graph means. HGB is fixed. No combined score matrix or voted graph was constructed.

|Model|Directed AP|Screen recall|Mean candidate pairs|Direct F1|Conditional F1|Conditional precision|Conditional recall|Conditional SHD|Joint ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|GNN|.67792|.79199|220.00|.57836|.58791|.88412|.54166|48.896|69.34|
|MLP|.67240|.78658|220.00|.56037|.57349|.89608|.52452|48.889|67.73|
|HGB|.66940|.79018|220.02|.55782|.57658|.86570|.53440|48.542|73.03|

|Contrast|Mean ΔF1|95% paired graph interval|Positive / tied / negative|
|---|---:|---:|---:|
|GNN − MLP conditional|+.01441|[.01031, .01859]|33 / 4 / 11|
|GNN − HGB conditional|+.01133|[.00449, .01824]|27 / 4 / 17|
|GNN − MLP direct|+.01800|[.01323, .02281]|31 / 6 / 11|
|GNN − HGB direct|+.02054|[.01473, .02610]|31 / 2 / 15|
|GNN conditional − direct|+.00955|[.00751, .01160]|36 / 7 / 5|
|MLP conditional − direct|+.01313|[.01048, .01580]|37 / 10 / 1|
|HGB conditional − direct|+.01875|[.01433, .02346]|28 / 14 / 6|

Refinement improved mean F1 in all families of models and helped HGB most. The GNN–MLP gap narrowed after refinement. Conditional GNN recall rose by .01713 relative to MLP while precision fell by .01195. SHD differences were +.007 [−.604, .583] versus MLP and +.354 [−.465, 1.215] versus HGB. Lower SHD is better. There is no clear SHD benefit.

GNN − MLP raw directed AP was +.00552 [.00425, .00674] and screening recall +.00541 [.00262, .00807]. GNN − HGB AP was +.00852 [.00543, .01213] and screening recall +.00181 [−.00240, .00615]. The AP result gives threshold-independent evidence for a small ranking gain. The F1 comparison includes validation-selected thresholds and cannot isolate message passing alone.

## Training variability and convergence

|Seed|GNN F1|MLP F1|GNN − MLP [graph interval]|GNN − HGB [graph interval]|
|---|---:|---:|---|---|
|44|.58065|.57392|+.00673 [.00204, .01157]|+.00408 [−.00335, .01147]|
|45|.59755|.58221|+.01535 [.00884, .02162]|+.02098 [.01409, .02777]|
|46|.58552|.56436|+.02116 [.01430, .02806]|+.00894 [.00122, .01676]|

Values are conditional F1. The sample SD of the three paired graph-macro differences is .00726 versus MLP (range .00673 to .02116), and .00870 versus HGB (range .00408 to .02098). Across seeds the GNN mean was .58791, SD .00870, range .58065–.59755. The MLP mean was .57349, SD .00893, range .56436–.58221. These describe three specific training runs and include the effects of graph ordering, initialization and validation selection. They do not measure a large training population. The fixed HGB has no training-seed distribution in this study.

Seed 42/43 reference means on these fresh graphs were .59400 GNN and .58104 MLP. The secondary five-seed means were .59035 and .57651, difference +.01383 [.01025, .01733]. The original training schedule differed in stopping policy. These references are descriptive.

|Run|Parameters|Best epoch|Best validation AP|Last AP|Final BCE|Primary threshold|Maximum validation precision|
|---|---:|---:|---:|---:|---:|---:|---:|
|GNN 44|5169|24|.85456|.85444|.07663|.3|.89933|
|GNN 45|5169|24|.85807|.85802|.07652|.3|.90154|
|GNN 46|5169|25|.85763|.85763|.07635|.4|.88846|
|MLP 44|5201|25|.85045|.85045|.07930|.3|.91023|
|MLP 45|5201|25|.85166|.85166|.07993|.4|.87703|
|MLP 46|5201|25|.85096|.85096|.08049|.3|.91364|

The runner used the original train-fitted scaler, graph-balanced binary cross-entropy, gradient accumulation over four graphs, clipping at 5 and AdamW with weight decay .001. Epoch 11 restored the best first-stage AP state, reset the optimizer and lowered the learning rate from .002 to .001. All 150 epochs had finite loss and AP. All selected epochs were 24 or 25, with four maxima at the cap. The fixed budget was exhausted and asymptotic convergence remains uncertain. See training_curves.png and retrain_run/training.csv.

Training, feature preparation, validation and bundle construction took 137.30 seconds inside the runner. Timestamped stdout gives elapsed times from the end of epoch 1 to the end of epoch 25 of 15.71–15.78 s for GNN and 11.76–13.46 s for MLP. These exclude first epoch and threshold search. Full per-run timers were unavailable. CPU was AMD EPYC 9V74, nine available logical CPUs and two configured compute threads. Python 3.12.16 and the requested torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and NetworkX 3.6.1 were used.

## Precision target

**Zero of three matched pairs qualified.** On the prespecified .1 to .6 grid, only MLP 44, GNN 45 and MLP 46 reached .90 macro validation direct precision. HGB peaked at .89616. GNN 44 and GNN 46 missed the target, as did MLP 45. Their auxiliary predictions use compatibility thresholds and are flagged eligible=False. No matched precision contrast is estimable against MLP or HGB. Do not compare the three qualifying checkpoints as if paired.

|Eligible checkpoint at .6|AP|Direct precision / recall|Conditional precision / recall|Conditional F1|
|---|---:|---|---|---:|
|MLP 44|.66924|.91053 / .46694|.90095 / .48344|.54473|
|GNN 45|.68025|.92451 / .49505|.93886 / .50716|.57229|
|MLP 46|.67284|.91286 / .45620|.90208 / .47287|.53441|

## Mechanism sensitivity

|Mechanism|GNN|MLP|HGB|GNN − MLP|GNN − HGB|
|---|---:|---:|---:|---:|---:|
|Block L3|.93000|.93208|.93976|−.00208|−.00976|
|Hub Fréchet|.90572|.90977|.89996|−.00406|+.00576|
|Layered signed|.34779|.32048|.35115|+.02731|−.00335|
|Spatial saturation|.16812|.13164|.11544|+.03648|+.05268|

Each row covers 12 graphs. The GNN trails MLP on two families, with intervals crossing zero for those two differences. HGB leads GNN on block L3 by .00976 with a graph interval for GNN minus HGB of [−.01538, −.00431]. Absolute performance is low on signed and saturating mechanisms. Spatial saturation accounts for about 63% of the aggregate GNN–MLP difference and more than the entire net gain over HGB.

|Omitted family|GNN − MLP [95% graph interval]|GNN − HGB [95% graph interval]|
|---|---|---|
|Block L3|+.01991 [.01503, .02484]|+.01836 [.00938, .02738]|
|Hub Fréchet|+.02057 [.01537, .02598]|+.01319 [.00490, .02151]|
|Layered signed|+.01012 [.00541, .01518]|+.01623 [.00965, .02237]|
|Spatial saturation|+.00706 [.00324, .01117]|−.00245 [−.01029, .00555]|

The aggregate MLP comparison survives every single-family omission. Without spatial saturation the seed-level differences against MLP were −.00101, +.00540 and +.01679, respectively. Only the last of those three individual graph intervals excludes zero. The result against HGB does not survive the spatial omission.

## Statistics and checks

AP uses ordered off-diagonal scores with ties grouped. Screening recall counts true links present in the symmetric candidate mask divided by true links. AP and masks are upstream of decoding and are reported once conceptually. F1 uses generating directed edges. SHD counts a reversal once. Graph precision for empty estimates is zero. Runtime is one feature share plus the predictor's logged model time for scoring and both DAGs combined per checkpoint. Identical times in the two mode rows must not be added together. The predictor provides no separate direct and conditional timings.

There are 10,000 paired graph bootstrap draws with RNG seed 284901715. Each draw samples three IDs with replacement inside every mechanism × dimension × density cell. Shared weights preserve model and seed pairing. Subsets restrict weights to entire cells. The pointwise percentile intervals hold training runs and mechanisms fixed and exclude retraining uncertainty. Three graphs per cell limit within-cell resolution. No multiplicity adjustment. Differences are first minus second. Positive SHD differences favor the second method.

A single fixed permutation of one d=24, m=1, replicate-zero graph per family was evaluated for each of the six new primary checkpoints. After restoring node order all 24 masks, 24 direct and 24 conditional matrices matched exactly. All 12 MLP score matrices were bitwise identical. All 12 GNN scores differed numerically, maximum absolute error 8.94e−8. This limited check supports numerical stability on the tested permutations. It cannot certify exact equivariance on every input.

## Reproduction map

The supplied README and assignment are preserved verbatim. See REPLAY.md for commands. The package checksum list is PACKAGE.sha256. The original SHA256SUMS at the root covers the handoff only. The original full Benchmark II archive is an external dependency. The two inference bundles have copied historical documentation. Use their selection.json, training_freeze.json and receipts for the executed settings.

- receipts/ contains hash checks, timestamps, CPU settings, progress logs, validation grid and convergence table.
- retrain_run/ contains both isolated bundles, all six new checkpoints, histories and operating points.
- panel/ contains ledger, X-only inputs and separate targets. predictions_primary/ and predictions_precision/ contain the frozen scores, masks and DAGs. permutation/ is diagnostic only.
- tables/graphs.csv contains every checkpoint output with eligibility flags. seed_* files group those rows. cohort_* contains graphwise metric averages for new, old, five and individual runs. The HGB row is the same fixed comparator across cohorts. No precision-matched cohort was formed. intervals.csv includes individual mechanisms and all omissions. The two variation tables are training-seed dispersion summaries.
