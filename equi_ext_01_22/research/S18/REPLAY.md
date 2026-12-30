# Session 18 reproduction
From inside the extracted S18 directory on Linux with Python 3.12.16 and the pinned dependencies, run

    sha256sum -c SHA256SUMS
    python verify.py results
    bash repeat.sh

Use a clean rerun directory, trusted serialized files only and assertions enabled. core.py pins the historical model and the model is unchanged. Ephemeral pickles are produced by generate.py and are not distributed. Fit uses S15 training samples only. The previous ledgers check graph disjointness. The study is exploratory and the 128 graphs are now spent. Both runs matched in this environment. Floating point differences may occur elsewhere.

Plan SHA256 c376d62d08c899a61d4c1090a1f932c39deb681c675f3c82815ca56511f94f7c
Pretest training choices SHA256 00be855c6124049f38af48f0e77d92353c438e34a128234d94840a0163508e7a
No external timestamp. The 96 training graphs are reused to estimate scores and select parameters by graph-level out-of-fold predictions. The constant mixture and second thresholds are selected using these predictions. Test graphs are independent of these training graphs.

# Design
Adjacency is source by destination. base is the gamma=1 search and pen uses S16 gamma values 0.125 and 0.375 at n=64 and 192. one adds at most one parent per child above or at 0.5. Second choices consider only children with a first accepted edge and only originally eligible candidates still legal after that first pass. Their scores are updated in the envelope, retaining the first edge in the output, including in the static arm. The best attempt per destination is final even when another move has since made it cyclic. The implementation checks every optimized path against the original greedy proposer. The equal prefix eq uses the same second count per graph. op uses thresholds chosen by training size. fixed uses 0.5. The training-optimal constant equals the half control. mean is the mean OOF first score at eligible children. shuffle permutes those graphs' test first scores within graph without labels. All arms use the same predicted first edges. Scores are heuristic, not calibrated posterior probabilities. Local multi comparisons involve pair-specific hypotheses and have no corresponding global DAG result.

# Results
Graphs, options, second and destinations contain graph, candidate, accepted-second and destination records, respectively. Rates in macro and local are fractions. Directed F1, precision and recall in contrasts and local differences in local_pairs are percentage points. Other differences are counts per graph. LR and gain indicate the logistic score and raw-gain ordering at a common destination. Mixed-child summaries average within graph then within cell, then over eight cells. Local alternatives exclude both members of the compared pair. Hit and AUC are before the second global threshold and feasibility checks. ln ratio gain ordering is monotone in absolute error reduction for fixed incumbent and child. No truth label influences candidate choice, weights or path. The diagnostics in leverage, errors and availability were added after outcomes. The independent verification uses only NumPy with CSVs, verifies target and input digests, graph metrics and accepted second edge labels, and recomputes affine envelope feasibility via breakpoints. It does not reimplement the entire search.
