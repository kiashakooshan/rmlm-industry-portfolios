# Supplement to the second review | A light-tail example

Reconstruction of a post-review chat derivation. This note is a mathematical example to be independently checked. It is not a new experiment or a claim of priority.

Let A,U,Z be independent unit exponentials. Set X=max(.8A,.05U,Z), with observed parents A and U but proposed list {A}. With exact observation the population lower ratio for A is .8. Equality occurs with positive probability, so the sample minimum eventually equals it almost surely. Let M=max(.05U,Z) and R=M 1{M>.8A}. Both roots have the same Exp(1) distribution. For x ≥ 0,

    Pr(R>x) − exp(−x)
      = exp(−20x)(1−exp(−x)) − ∫[x,∞) exp(−1.25s) f_M(s) ds.

The density is exp(−s)(1−exp(−20s)) + 20 exp(−20s)(1−exp(−s)). The integral is at least exp(−2.25x)/2.25 − exp(−22.25x)/22.25, hence at least 0.3995 exp(−2.25x). The positive term is at most x exp(−20x), bounded by exp(−2.25x)/(17.75e). The difference is strictly negative for every finite x ≥ 0. Its supremum is zero. Thus the S20 positive population separation argument can fail in a light-tailed example even with an essential parent missing. This does not establish a general finite-sample rejection probability or a universal result for light tails. It does not refute S20's regular-variation argument.

For the exact model and a fixed rule, the finite-sample coverage argument and missing-edge power are distinct questions. The example concerns the latter.
