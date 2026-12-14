# EQUI-EXT: real river transfer benchmark

## Results and decision
The frozen 54-feature logistic scorer trained only on synthetic graphs (external benchmark checkpoint) does not transfer well to the five bundled real physical networks. No river labels were used for fitting, selection or calibration. All methods in the primary comparison see identical complete-case rows. The learned scorer and statistical scores are decoded to an inward, sink-directed tree. Official QTree fixed uses the authors' actual QTree.fit, q=.8 and smallR=.05, with default weights.

                      direct_ap  skeleton_ap  direct_f1  skeleton_f1  ancestor_f1
method                                                                           
CTS                      0.3994       0.5993     0.5306       0.7221       0.4582
EQUI_EXT_frozen          0.3348       0.4613     0.3379       0.4777       0.4812
QTree_official_fixed     0.4774       0.6572     0.7821       0.8588       0.7767
Spearman                 0.2931       0.5754     0.5356       0.6456       0.5419
tail_overlap             0.2586       0.5172     0.3144       0.5709       0.3317

QTree fixed beats the frozen model in directed tree F1 on all five networks; CTS also beats it on four of five. This is a negative transfer result, not evidence of failure of every possible EQUI-EXT model. The physical reference is not a proven extremal causal DAG. Lower Colorado variants overlap. No independent-network confidence interval or significance claim. Complete-case selection removes many records and can bias tail dependence. The frozen scorer lacks native missing-value support and these inputs differ from training, including short record lengths, river structure, log-scale noisy extremes and missingness. Causes of failure are hypotheses, not established.

## Reproducibility and scope
All 29 primary/native fixed result rows have valid sink-directed trees (check tree_valid). All 15 coupled label permutations of frozen scores and decoded graphs agree (maximum score discrepancy about 1.4e-14). The original auto-selection driver exceeded runtime; fast adaptation substitutes the validated dense arborescence for the authors' spanning-tree routine. All nine fixed input/parameter runs agree exactly with original tree and objective, but this does not prove identical results for all subsample ties. The accelerated 10-subsample auto-selection was also time-limited: 4 of 9 input cases completed (3 complete-case, one original). Results in auto_results.csv are partial and not used in five-network means. Original driver uses 1000 repetitions. No final lockbox accessed. No third-party code or data redistributed.

## Correction to prior synthetic benchmark scope
Previous QTree independent comparator used a fixed unconditioned dispersion and outward trees. It is a limited adaptation, not equivalent to the official default quantile-biased sink-directed estimator used here. Do not advertise previous results as defeating the official method.

## Next step
First test a missing-data aware feature representation and simulated noisy inward river-like structures. Retain QTree and CTS controls; do not tune on these five reference labels and report them as fresh tests. Seek another independent river dataset or held-out river system. Consider native QTree dispersion as a new evidence channel, not a claimed novelty. Compare a frozen ranker, missingness-aware ranker and tree decoder at matched inputs.
