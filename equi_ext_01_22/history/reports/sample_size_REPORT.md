# EQUI-EXT | Independent sample-size and positive-rescaling audit

**Decision.** The frozen GNN shows a practically relevant large-sample decline on the prespecified endpoint. MLP and HGB improve on that endpoint. No positive-rescaling failure was observed. The GNN result warrants a separate diagnostic of sample-count dependence, including log(n). These results give no comparable reason to prioritize further testing of this particular unit transformation. They do not establish why financial transfer failed.

## Primary result

For clean positive max-linear systems, conditional GNN directed F1 against the weighted minimal DAG fell from **0.92268 at 240 to 0.87244 at 2048** on the original scale. The mean paired difference was **−0.05024** with descriptive 95% interval **[−0.06337, −0.03613]**. Across eight independent graphs there were **0 wins, 0 ties and 8 losses**. The mean decline exceeded the prespecified 0.02 relevance threshold. The individual changes ranged from −0.09027 to −0.00131. APPENDIX.md identifies every graph.

Ranking and graph recovery moved in opposite directions. Directed AP rose from 0.97689 to 0.98615 and candidate recall from 0.99823 to 1.00000. At 2048 the masks retained every minimal-target edge. With the frozen decision rules the graphs grew from 71.50 to 85.75 predicted edges on average. Recall improved from 0.93783 to 0.97809, but precision fell from 0.90869 to 0.79453 and SHD increased from 10.54 to 19.46. The excess edges explain the metric decline at this operating point. The experiment cannot isolate which feature or computation made the decisions change.

## Conditional directed F1 by sample size

Original scale. Rescaled results are identical. Each row averages eight bases. Neural rows average metrics for seeds 44–46 within each base. The last column gives the paired 2048 minus 240 change and 95% bootstrap interval. Only the first row is primary.

| Mechanism and target | Model | 128 | 240 | 1024 | 2048 | Change [interval] |
|---|---|---:|---:|---:|---:|---|
| Positive minimal | GNN | .8901 | .9227 | .9045 | .8724 | −.0502 [−.0634, −.0361] |
| Positive minimal | MLP | .8839 | .9281 | .9584 | .9543 | +.0262 [.0165, .0358] |
| Positive minimal | HGB | .8550 | .9153 | .9458 | .9476 | +.0324 [.0126, .0515] |
| Positive generating | GNN | .8720 | .9035 | .8998 | .8734 | −.0301 [−.0376, −.0226] |
| Positive generating | MLP | .8661 | .9084 | .9366 | .9324 | +.0240 [.0147, .0333] |
| Positive generating | HGB | .8425 | .9000 | .9278 | .9323 | +.0323 [.0159, .0487] |
| Shared shocks generating | GNN | .6990 | .6942 | .6705 | .6412 | −.0530 [−.0730, −.0327] |
| Shared shocks generating | MLP | .6860 | .7034 | .7751 | .7863 | +.0829 [.0757, .0901] |
| Shared shocks generating | HGB | .6688 | .6971 | .7161 | .7160 | +.0189 [−.0079, .0483] |
| Signed saturation generating | GNN | .0470 | .0432 | .0246 | .0213 | −.0219 [−.0316, −.0123] |
| Signed saturation generating | MLP | .0504 | .0310 | .0034 | .0009 | −.0302 [−.0376, −.0228] |
| Signed saturation generating | HGB | .0608 | .0447 | .0103 | .0052 | −.0396 [−.0592, −.0200] |

The generating sensitivity on clean systems preserves the direction of all three changes. Under three hidden shocks the GNN again adds edges (117.83 to 145.21), losing precision (.5632 to .4905) despite higher AP (.8632 to .9051). MLP gains on all eight bases. HGB's interval spans zero.

Signed saturation presents a different failure. All three models recover very few edges even at 240. At 2048 the conditional outputs were empty for 9/24 primary GNN runs, 23/24 MLP runs and 6/8 HGB runs. AP increased by .1824, .1621 and .1750 respectively. Stronger ranking alone did not translate into useful graphs. These counts describe correlated runs. Both signed and shared-shock targets are simulation references only. No causal identification follows.

## Model and decoder comparisons

At 2048, conditional GNN minus matched MLP was −.08182 on positive minimal, −.14509 under shared shocks and +.02041 on signed saturation. The last advantage occurs near zero recovery. Against HGB, GNN also trails in both max-linear settings at 2048. No general neural advantage emerges.

| Training seed | GNN change | MLP change |
|---|---:|---:|
| 44 | −.07762 | +.03857 |
| 45 | +.00284 | +.02651 |
| 46 | −.07594 | +.01339 |
| 42, earlier | +.01383 | +.03920 |
| 43, earlier | −.17403 | +.03904 |

These are 2048 minus 240 conditional minimal F1 changes. The decline is consistent across bases after averaging the primary seeds, but seed 45 does not decline. Earlier seeds also disagree. The descriptive five-seed changes are −.06218 for GNN and +.03134 for MLP. No seed selection or prediction ensembling was used.

Conditional Max-Plus improves mean F1 over direct decoding at every tested size for all three models on both max-linear mechanisms. At 2048, gains for GNN, MLP and HGB respectively are .0066, .0082 and .0137 on clean minimal graphs and .0170, .0267 and .0476 with shocks. Refinement cannot offset the GNN decline. Signed saturation gains at 2048 are .0033, .0009 and zero. HGB loses .0012 there at 128. Full contrasts including ties are in tables/paired_summary.csv.

## Positive variable rescaling

Within each base the same positive diagonal transformation was applied to each prefix, with log-uniform multipliers from 0.1 to 10. Across all three families and all five neural seeds per architecture, every one of 1,056 paired score matrices had zero off-diagonal mean and maximum absolute change. All 1,056 candidate masks and 2,112 directed DAG pairs matched exactly. Mask and directed Jaccards were uniformly 1, including empty pairs. No metric changed. This is evidence against sensitivity to these changes of units on this panel. It cannot rule out other generator-specific shortcuts or establish universal invariance.

## Design, uncertainty and provenance

The supplied design crosses three mechanisms, dimensions 24 and 48, uniform and out-hub topologies, and two replicates per cell. Each generating graph has 2d edges. Each 2048-row draw supplies exact nested prefixes. We evaluated 192 matrices once with 11 frozen models and both decoders. No data or threshold selection followed evaluation. Sample count changes statistical estimation and the explicit log(n) input together. Neither log(n) dependence alone nor generator shortcuts have been demonstrated. No financial observations were tested here.

The unchanged scorer uses 10,000 paired bootstrap draws with RNG seed 814031, resampling two bases with replacement per dimension-by-topology cell within mechanism. The intervals estimate graph-draw variation conditional on this design and frozen runs. Two bases per cell yield unstable intervals and low power. They do not measure training uncertainty or generalization to new mechanisms. Secondary intervals are exploratory without formal rejection claims. No pooling across targets was used.

All 29 handoff members passed archive and content checks. The frozen bundle also matched the original training archive byte for byte. Python 3.12.16 replaced the reference 3.13.5. Torch 2.10.0+cpu and the named scientific library versions matched. Initial package checks found missing Torch and NetworkX. Installation completed before generation and no scientific code changed. Cross-interpreter bit parity was not tested.

The protocol and fresh salt hashes were recorded before generation. Only observations went to inference. Custodian permissions prevented ordinary reads until the prediction hash was recorded and communicated. This was independent execution of a supplied design with local timestamps. No cryptographic guarantee of blinding is claimed. See logs/commitment, logs/freeze and logs/unseal. The predictions manifest SHA-256 is 0d3632a394d0d68b34c44ee20d1664c3d87ddc89ed00ddcc46d702c9950bb3b7.

The batch took 100.052 seconds wall time. Zero input or model failures occurred. All 4,224 graphs passed acyclicity and mask checks. Scoring produced 5,632 rows because positive systems have two targets. REPLAY.md maps the complete package, including separate individual seed, dimension, topology, paired and timing tables.
