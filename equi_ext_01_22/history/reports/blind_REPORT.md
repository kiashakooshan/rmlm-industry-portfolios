# EQUI-EXT | Independent blind challenge evaluation

**Benchmark II • 108 fresh same-family graphs • primary endpoint macro directed F1**

The frozen primary method conditional_max achieved **0.76604**. Both official X-only S3ME comparisons favor the primary. Most of the gap is already present in direct HGB predictions. Adding conditional Max-Plus evidence to the same learned mask yielded a smaller **+0.00571** F1 change. That increment changed sign across densities. The prespecified common-decoder comparison favored learned screening by **+0.06714** F1 over CTS.

## Scope and controls

The verification receipt documents a matching external digest, original freeze check before unsealing, 108 verified commitments and all input bindings. The evaluation covers independent hidden seeds from the same generator grid as Benchmark II training and development. These results establish performance under that design. Out-of-distribution transfer, real-world performance, identifiability and general equivariance remain open. The primary method uses a trained histogram gradient boosting scorer and a structural adjustment. This experiment provides no direct evidence for a neural network contribution.

R10 denotes upstream S3ME experiment-1 preset gamma 10. R3 uses gamma 3 selected previously on separate validation data. No parameter was selected on this challenge. The five submission methods use the frozen protocol in submission/config.json. direct_full uses no screening, direct_masked shares the learned mask with conditional_max, and learned_decoder and cts_decoder use the same solve routine with gamma 1. The supplied driver uses score threshold .3 for the direct and conditional methods and conditional weight 5. All inputs are X only. The comparison with R changes multiple stages and the availability of prior supervised training.

## Main outcomes

Each row averages 108 graphs, except minimal F1 over 90 max-linear cases. Seconds are mean per graph.

|Method|Directed F1|Minimal F1|Precision|Recall|SHD|Seconds|Empty|Failed|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|conditional_max|.76604|.78558|.75965|.79079|77.03|.210|0|0|
|direct_full|.76025|.77872|.76593|.77484|79.26|.148|0|0|
|direct_masked|.76033|.77927|.76775|.77148|78.98|.146|0|0|
|learned_decoder|.73041|.77064|.92558|.65021|68.46|.283|0|0|
|cts_decoder|.66327|.70032|.91000|.57477|87.36|.272|0|0|
|R10|.17296|.20961|.46337|.12556|130.35|1.816|57|0|
|R3|.44119|.50733|.90685|.34236|111.74|4.026|6|0|

The primary recovered more edges at a cost in precision. The lowest mean SHD and highest macro precision belong to learned_decoder. R3 exceeded the primary in precision and lost in recall. Valid empty DAGs count toward the means. Zero errors and zero invalid outputs occurred in 216 official runs and 540 submitted records. The upstream search does not expose an iteration counter. Successful return alone cannot certify global convergence.

## Paired contrasts

Differences are first minus second. Wins, ties and losses refer to directed F1, with all 108 pairs retained.

|Contrast|Mean ΔF1|95% paired interval|W / T / L|
|---|---:|---:|---:|
|conditional_max − R10|+.59308|[.58295, .60343]|107 / 0 / 1|
|conditional_max − R3|+.32485|[.31680, .33283]|101 / 0 / 7|
|conditional_max − direct_full|+.00579|[.00323, .00840]|65 / 15 / 28|
|conditional_max − direct_masked|+.00571|[.00321, .00822]|65 / 17 / 26|
|learned_decoder − cts_decoder|+.06714|[.06246, .07150]|73 / 31 / 4|

The primary versus direct_masked gained .01931 recall and lost .00810 precision. Its mean SHD fell by 1.95. At density m=1, F1 fell by .00664 [−.01088, −.00227]. At m=4 it rose by .01806 [.01565, .02050]. Learned versus CTS F1 rose by .01015 [.00770, .01259] for m=1 and .12412 [.11521, .13246] for m=4. These conditional contrasts are descriptive. No post-challenge switching of methods is part of the evaluation.

## Screening and decoding

|Method|Mean candidates|Macro screen recall|Macro conditional recovery|Excluded|Dropped|Reversed|Correct|Spurious pairs|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|conditional_max|283.33|.86514|.90877|3576|1122|59|10543|3562|
|direct_masked|283.33|.86514|.88308|3576|1563|55|10106|3336|
|direct_full|2121.67|1.00000|.77484|0|5109|56|10135|3395|
|learned_decoder|283.33|.86514|.72338|3576|3288|37|8399|493|
|cts_decoder|285.14|.71637|.77236|7232|1637|42|6389|524|
|R10|65.58|.47500|.21830|10845|3184|6|1265|43|
|R3|65.58|.47500|.65099|10845|1096|12|3347|115|

Counts pool all 15,300 true edges. Excluded + dropped + reversed + correct equals that total for each method. Spurious pairs are predicted links outside the true skeleton. For direct_full the complete off-diagonal mask is a bookkeeping convention. Screen recall is the fraction of true links available before decoding. Conditional recovery is correctly directed links divided by available true links, averaged per graph. Different screens expose different difficulty levels.

With the identical learned mask the conditional adjustment recovered 437 additional correct links, introduced 226 additional spurious pairs and reversed four more true links relative to direct_masked. Under the shared decoder, learned screening increased screen recall by .14877 [.14350, .15401] while conditional recovery fell by .04898. The learner exposed 3,656 additional true links and yielded 2,010 more correct directed links. Both masks follow the same 5d rule with boundary ties retained within 1e−12. CTS exceeded the nominal count on 51 graphs by 195 pairs in total, at most 23 per graph. The learned mask always had 5d candidates. This comparison shares a budget rule, with differing realized counts. R has a much smaller candidate set on average.

## Subgroups

Each scenario has 18 graphs. Each dimension × density row has 18. Full precision, recall, SHD, runtime, screening and failure tables are included at each resolution.

|scenario|conditional_max|direct_full|direct_masked|learned_decoder|cts_decoder|R10|R3|
|---|---:|---:|---:|---:|---:|---:|---:|
|additive|0.6749|0.6712|0.6712|0.5542|0.5000|0.0000|0.1273|
|noisy|0.7947|0.7964|0.7966|0.8013|0.7333|0.0014|0.4755|
|reference|0.8564|0.8435|0.8435|0.8704|0.7693|0.5651|0.7035|
|shocks|0.7675|0.7538|0.7550|0.8234|0.7327|0.4455|0.6566|
|small|0.5870|0.5884|0.5874|0.4467|0.4180|0.0068|0.1439|
|weak|0.9158|0.9082|0.9082|0.8865|0.8262|0.0189|0.5403|

|d|m|conditional_max|direct_full|direct_masked|learned_decoder|cts_decoder|R10|R3|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|20|1|0.7923|0.7984|0.7984|0.8189|0.8173|0.2672|0.6415|
|20|4|0.7301|0.7227|0.7232|0.5601|0.5001|0.1205|0.3217|
|50|1|0.8630|0.8697|0.8697|0.8894|0.8809|0.2319|0.6093|
|50|4|0.6777|0.6584|0.6584|0.5921|0.4611|0.1198|0.2754|
|100|1|0.8743|0.8814|0.8814|0.9112|0.8908|0.2072|0.5844|
|100|4|0.6589|0.6309|0.6309|0.6109|0.4295|0.0912|0.2149|

The primary fell slightly below both direct controls in noisy and small-sample cases. It also trailed learned_decoder in the clean reference, shocks and noisy scenarios. It led the displayed methods on average in the dense rows and trailed learned_decoder on each sparse row. The additive family violates the structural max mechanism. R10 gave zero additive F1. This is a specification stress and a statistical outcome. Scenarios bundle changes in sample size, noise, weights and tail index, so a subgroup difference cannot isolate a single mechanism.

## Estimands and uncertainty

Edges are row source to column target. Directed F1 is 2TP / (predicted + true) on the generating DAG. SHD counts a missing pair, additional pair or reversal as one edit each. Precision for an empty prediction is zero. Minimal F1 uses the observed-node max-linear graph after excluding dominated paths, before measurement noise. Additive minimal F1 is undefined and omitted. No claim is made that the generating graph is identifiable from X under hidden shocks.

Bootstrap intervals use 10,000 paired draws with NumPy seed 907122306511, matching the development bootstrap convention. In each of 36 scenario × dimension × m cells, sample three graph IDs with replacement from its three replicates. The same counts apply to both methods and all metrics. Percentile endpoints are 2.5% and 97.5%. Subgroups restrict the same draws to whole cells, and minimal scores use 30 eligible cells. Results condition on the trained model, selected settings and fixed grid. Three replicates per cell limit uncertainty estimation. Intervals are pointwise with no multiplicity correction. Sparse means d edges and dense means 4d. Equal m implies a changing fraction of possible forward edges across dimensions.

## Runtime and files

Official times include preprocessing and screening charged to each gamma, plus its own search. The challenge batch used eight R workers and took about 79 seconds wall time. The frozen submission recorded four Python workers, shared input/model/feature time, decoder preparation and individual method times. We charged the full shared time to each method, prep to the two common decoders, and direct_masked inference to conditional_max as an input dependency. CTS therefore carries shared learned-feature overhead. Submission times are reported measurements from another environment. Relative speedups cannot be inferred. No submitted model inference was rerun.

- tables/per_graph.csv contains all 756 rows with timing components and error decompositions. tables/paired_graphs.csv contains the 540 paired differences. tables/paired_overall.csv and paired_intervals.csv give means, endpoints and sign counts. For SHD and runtime a negative change favors the first method.
- tables/overall.csv, scenario.csv, dimension.csv, density.csv, dimension_density.csv and cell.csv give all outcomes. totals.csv gives pooled counts. The original scorer outputs remain in the root. The word “chosen” in logs/scores.log refers to the previously fixed R3.
- runs/ contains R logs, masks, DAGs and timings per ID. logs/ contains session details. receipts/ contains verification records. submission/ contains the original manifest, configuration, timestamp, environment and runtime records. Original prediction files and custodian data are external to this report.
- code/ contains the benchmark scripts used and analysis.py. With the verified submission, original benchmark and custodian paths, use the commands in REPLAY.md. SHA256SUMS covers the evaluation files.
