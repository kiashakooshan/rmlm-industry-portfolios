# V6.3 reference-estimator repair

**11 December 2026 — independent execution of the current handoff**

## Verdict

**The reference implementation is restored and validated. The research-estimator promotion gate fails. Do not retrain the learner yet.**

The new, explicitly named **R-compatible sequential estimator** reproduces the pinned author functions and the declared clipping/normalization workflow on all **49 main cases**: **869/869 stage and discrete comparisons pass**, including six matching error cases. Two additional authentic R executions confirm an actual node-label counterexample, and the port reproduces both. The portable fixture archive validates without R, network access, or the project checkout.

The separately named **canonical-observation R-safe** and **canonical-observation group-cut-safe** research estimators both pass **80/80 coupled node-permutation checks**. Their measured direct-edge accuracy does not meet the frozen continuation criterion. One original R fit has no defined graph; this does not create an escape from the gate. Even the most favorable possible completion of that missing F1 cannot satisfy the required mean difference.

| Requirement | Verdict | Evidence |
|---|---|---|
| Authentic source and executable R environment | **PASS** | Author and vendored R bytes match; R 4.5.0 and matrixStats 1.5.0 execute |
| Portable numerical reference | **PASS on tested inputs** | 49 main cases; 869 checks; two additional coupled R cases also reproduced |
| Scalar, angular, radial and population checks | **PASS** | 11,499 scalar/stage checks; 31 population checks; 14 threshold-boundary checks |
| Historical Fast-Phi node-label stability | **FAIL** | 0/80 complete checks; 1/80 edge-only matches |
| Authentic reference node-label stability | **FAIL** | Direct R counterexample changes two selected edges; port test passes 67/80 complete checks |
| Both proposed safe research variants: node-label stability | **PASS on specified checks** | 80/80 each; 28/28 hand pairs each, including known/inferred groups |
| Research accuracy promotion | **FAIL** | Upper bound on the 20-root mean difference: −0.02077 for canonical-safe and −0.06253 for group-cut-safe; the frozen requirement is at least −0.01 |
| Exact all-20 R-comparator mean difference and CI | **UNVERIFIED / undefined** | R cannot extract a graph for root 10004; no failure score was assigned |
| Learner retraining | **Not justified** | An invariant but less accurate estimator has not cleared the gate |

These are implementation and development-cohort findings. The experiment uses previously consumed graphs and contains no new held-out efficacy result, financial causal-accuracy claim, GNN training, or large simulation search.

## 1. What was actually available and executed

The requested reading order was followed: READ_FIRST.txt, then the complete V6.3 assignment. The original paper, V4/V5 proposals, supplied audit and V6.1/V6.2 reports were treated as background evidence. The three nested delta archives were applied chronologically to a separate local checkout. Their contents were preserved; all **306 distinct overlaid paths** retained their original hashes.

The package said the earlier executable audit was missing. Its exact saved ZIP was recoverable from the earlier delivery and was obtained without asking for another upload. Its 347 recorded member hashes verified. Its R driver conventions and dependency receipts were reused, while all new outputs in this report were executed afresh.

| Item | Verified identity |
|---|---|
| Research repository base | cc9af8530ec2228783f56c8d869d9d4aedb99d41, audit-update-nov19 |
| Observed remote main | 76fa24cfaa591a0fb4b55bced983de46633843cf; not used as the base |
| Author repository | 71cdee6196126be2a1244504aec0a35756d383b2 |
| Official/vendored R function SHA-256 | 34dd8a01a5d838e46a07d148b4c8b31d926fb58469219c271c8ff24ee803ec83 |
| Final Python reference SHA-256 | 1786de3de2a496d9c320136fb12be3855e001d7968f665969d65d227594a319f |
| Local overlay import commit | 76ebfb9ad9ad1c294458ed4c3d1c40d1120dc48b |
| Local repair commit | 3b0180bf2dd5ce32963c510ed6bc66e1e117daa1, branch v63-reference-repair |
| Runtime | Python 3.12.16; NumPy 2.3.5; SciPy 1.17.0; pandas 2.2.3; sklearn 1.8.0; R 4.5.0; matrixStats 1.5.0 |

The supplied V6.1/V6.2 short commit names remain reported provenance; the overlays do not prove that those unpublished Git commits can be reconstructed byte-for-byte. The local import commit is explicitly a new import. No remote branch was modified.

### Input reconstruction and reservations

The overlays contain neither the original V6.1 feature packs for pool_10000–pool_10019 nor their raw observations. Their recipes were reconstructed using the unchanged v61_gen.specs("pool"), and only those twenty datasets were regenerated with gen_ml. Array/file hashes are supplied. Without the absent original hashes, byte-identical recovery of the original packs is unverified.

All twenty have \(d=30,n=2285,a=1.3,\varepsilon=.1,\delta=.1\), with **\(k_{\rm order}=251\), \(k_{\rm coefficient}=91\)**. These are the actual V6.2 diagnosis counts, distinct from the paper application's 250/92. The cohort has five clean graphs and 15 factor-contaminated graphs: factor counts 5/8/4/3 at \(c=0/1/2/4\), and topology counts 5 ER/10 hub/5 layered. The main result is therefore a mixed-nuisance engineering comparison. Five clean graphs are insufficient for a broad clean-model conclusion.

The old manifest's generated=false flags are stale: its scanner ignores motif fixture columns. An additive consumption ledger records the used V6.2 fixtures and motifs. The final ranges **40000–40999, 41000–41999 and 42000–42499 were not generated, inspected, or evaluated**. New permutation/bootstrap streams use the existing structural root and separate V63 names; the old motif-root alias is not reused.

## 2. Attribution: paper, author functions, drivers and research changes

The paper and an executable finite-sample routine are separate sources of specification. In particular, the available author file does not supply the complete historical financial-analysis driver.

| Stage | Authentic behavior | Attribution / precise source |
|---|---|---|
| Marginal transform | Equal losses receive their common empirical-CDF upper rank; \(U=\frac{n}{n+1}\frac{r_{\max}}n\), then Fréchet-2 transform | Paper v2 §7, eq. (29); R lines 4–12 |
| Coefficient angular sample | Local unweighted radii of the requested subvector; include **all** observations at the kth cutoff | R omega_A, lines 19–29 |
| Coefficient scaling normalization | Subvector dimension times the mean over the **actual selected count** | R sigma_M_I, lines 33–44 |
| Initial order comparison | Separate unweighted and weighted local radial selections; weighted mass adjustment \(1+a^2\) | R lines 124–145 |
| Later order comparison | One **weighted** local sample and denominator for all three terms, mass \(1+a^2(1+|O|)\); sums divided by nominal \(k\) | R lines 153–178 |
| Generations and their internal ordering | Relative eligibility band; selected nodes sorted by ascending score; ties can inherit index order | R lines 183–242, especially 196–199 and 223–228 |
| Squared coefficients | Signed sequential recursion in a sink-first permutation; same-generation entries reset during recursion | R A_generations, lines 52–91 |
| Clip, square root, row normalization | Apply after the signed recursion | Paper §7.1; reused prior-audit reference.R driver convention |
| Pruning | Compare direct coefficient with maximum two-factor coefficient product divided by the intermediate diagonal, plus \(\delta\) | R mwp_gr_eps, lines 96–115 |
| Canonicalization, numerical floors and abstention | Added, separately named finite-sample research choices | New v63_reference.py; not attributed to the paper or author R |

Primary source: [pinned author functions](https://github.com/MarioKrali/Causal-analysis-of-extreme-risk-in-a-network-of-industry-portfolios/blob/71cdee6196126be2a1244504aec0a35756d383b2/CJS_functions_code.R). The [pinned project copy](https://github.com/kiashakooshan/rmlm-industry-portfolios/blob/cc9af8530ec2228783f56c8d869d9d4aedb99d41/R/original/CJS_functions_code.R) is byte-identical. Historical Fast-Phi is in [the frozen fast implementation](https://github.com/kiashakooshan/rmlm-industry-portfolios/blob/cc9af8530ec2228783f56c8d869d9d4aedb99d41/python/rmlm/fast_lib.py).

### Weighted radii are not a cosmetic change

For a later comparison of candidate \(j\), competitor \(i\), and already identified nodes \(O\), the R implementation forms

\[
Y_\ell=(F_{\ell i},aF_{\ell j},aF_{\ell O}),\quad
R_\ell^2=\|Y_\ell\|^2,\quad
I=\{\ell:R_\ell^2\ge R_{(k)}^2\},
\]

with mass \(m=1+a^2(1+|O|)\). It evaluates the three max-function terms on the **same \(I\) and same weighted denominator**, undoing the relevant coordinate weights inside the latter terms. Initial comparisons have a separately defined two-sample construction.

V6.2 instead uses unweighted radii and, for the third term, a separately selected subvector tail (v62_phi.py:23–25,59–62). Replacing that calculation is a change to the finite-sample ordering statistic. Calling both routines “local-radius Algorithm 1” obscures the difference.

When radii tie, the author order routine includes the entire tied group but still divides by nominal \(k\). Its coefficient routine divides by the actual selected count. The portable traces expose both counts and both conventions; neither was silently standardized into the other.

## 3. A valid population identity can still change the fitted estimator

V6.2's group-cut identity is population-correct under its required assumptions: the groups must be complete valid causal generations, and the coefficient matrix must be the nonnegative standardized RMLM coefficient matrix with positive innovation diagonals and column-diagonal dominance. Earlier generations form an ancestor-closed set; their own diagonal entries dominate the corresponding innovation columns. Adding a child to an appropriate cut leaves the contribution of the candidate innovation and later unaccounted innovations. Subtracting the latter true squared coefficients recovers the desired entry.

That argument does not imply equality between two estimates constructed from different empirical subvector tails. The scalar cut estimates need not satisfy the exact population additivity identities. V6.2 additionally clips negative squared estimates before adding them to the accumulated mass; R retains the signed values until the recursion finishes.

**Executed six-row counterexample.** With the same observations, ranks, local scales and generation blocks, the R sequential routine gives the first signed row

\[
(0.527565755897186,\;0.070553690907059,\;0.401880553195755).
\]

The peer-cut calculation gives

\[
(0.527565755897186,\;0.070553690907059,\;-0.005014903447278).
\]

V6.2 clips the last value to zero and renormalizes. This isolates an actual finite-sample difference without consulting synthetic accuracy. The tiny input, executed R output and derivation are in the fixture archive's counterexample material.

The separate population suite checks ten fixed oracle matrices with signed peer cuts, reversed peer enumeration and sequential recurrence: the valid cases have maximum squared error \(4.44\times10^{-16}\). An intentionally invalid all-in-one generation for a chain has error 0.445553. That negative regression demonstrates the role of the assumptions; it is not counted as successful recovery.

## 4. Quantitative diagnosis on the twenty existing development graphs

Sixteen configurations were fixed before comparison. The table below reports means over successful fits, with the denominator explicit. Every graph's TP/FP/FN, AP, order violations, coefficient discrepancy, runtime and error state is in COMPONENT_ABLATION.csv.

| Configuration | Defined fits | Direct F1 | Coefficient-score AP | Meaning |
|---|---:|---:|---:|---|
| Historical Fast-Phi | 20/20 | 0.4201 | 0.3001 | Frozen approximate baseline |
| Unmodified V6.2 candidate | 20/20 | 0.2155 | 0.1986 | Reproduces the reported accuracy loss |
| Authentic R / corrected Python reference | 19/20 | 0.2648 | 0.2445 | Same graph outputs on successful cases; root 10004 errors |
| Canonical-observation R-safe | 20/20 | 0.2307 | 0.2414 | Defined partial output with explicit abstention |
| Canonical-observation group-cut-safe | 20/20 | 0.1890 | 0.1862 | Signed group cuts and the same safety policy |

These coefficient AP values are rankings of estimated \(A_{ij}\), **not bootstrap AP, neural-model AP, or calibrated edge probabilities**. Margin AP is separately named in the CSV. Abstained margin scores are ranked last for the full-pair metric, while coefficient AP is explicitly measured before abstention. F1 uses the fixed \(\delta=.1\); no threshold was optimized.

### Paired component changes

| Held-fixed stage and changed component | Defined fits | Direct F1 |
|---|---:|---:|
| Authentic R order + historical Fast coefficients | 20/20 | **0.4437** |
| Historical Fast order + reference coefficients | 20/20 | 0.2419 |
| V6.2 order + reference coefficients | 20/20 | 0.1828 |
| Authentic R order + V6.2 local group-cut coefficients | 20/20 | 0.2413 |
| Same preceding routine, coefficient radius changed to global | 20/20 | 0.3955 |
| Reference sequential coefficients, coefficient radius changed to global | 20/20 | 0.4122 |
| Reference, negative entries clipped during accumulation | 19/20 | 0.2848 |
| Reference, same-generation exclusions omitted | 20/20 | 0.2148 |
| Reference, final row normalization omitted | 20/20 | 0.2547 |
| Reference order formula, unweighted radius/selection only | 18/20 | 0.2485 |

The ordering formula matters: V6.2 returns 19.6 generations on average, versus 10.8 for authentic R when all twenty successfully obtained order outputs are counted. The coefficient stage is also decisive. With R order fixed, changing only the V6.2 coefficient radius from local to global raises F1 from .2413 to .3955. Replacing only the reference coefficient radius yields .4122. These are diagnostic variants, not promoted estimators.

The raw twenty datasets have no within-column loss ties. A clean rank-only control preserves Fast-Phi's floating arithmetic and replaces only its ordinal ranking by maximum ranks: all twenty transformed input arrays are exactly identical, so the control reproduces Fast-Phi. Equal-loss handling is still necessary for clipped financial losses and bootstrap duplicates; the hand fixtures test those states.

### Why local empirical scalings can be incoherent

For one common angular sample, the global empirical functional has the form

\[
\widehat s_G(S)=\frac{d}{k}\sum_{\ell\in I}
 \max_{j\in S}\frac{F_{\ell j}^2}{R_\ell^2}.
\]

It satisfies \(\widehat s_G(S)\le\widehat s_G(T)\) whenever \(S\subseteq T\), because the weights, sample and denominator are shared. The local routine changes the selected observations, denominator and angular mass with \(S\). Its separate estimates need not preserve that finite-sample inequality.

**Observed:** across the twenty authentic R coefficient fits there are **2,901 signed coefficient entries below \(-10^{-12}\), including 78 diagonal entries**. The global-radius sequential coefficient control has zero entries or diagonals below that threshold. One local R row becomes entirely zero after clipping. **Inference:** the lack of common-sample coherence is a plausible contributor to the large local coefficient error and normalization failure. This does not prove that a global estimator is superior in general, or that its selected graph is identified under factor contamination.

The clean five-graph subset points in the same direction but remains descriptive: Fast .4442, R .2837, R-order/Fast-coefficient .4921, and reference global-radius coefficients .4613. It cannot replace the frozen overall decision.

## 5. Numerical fidelity and genuine label dependence

An initially source-faithful Python translation matched 47/49 cases. The failures were late generation decisions whose relative tolerance approached zero. Two source-level numerical corrections repaired them:

1. Preserve R line 177's multiplication/division association in the third term.
2. Use scalar libc log and pow through a rank lookup for the same empirical Fréchet formula.

The second changes some transformed values by at most \(1.78\times10^{-15}\). That is enough to change a discrete generation near a zero-width relative band. The corrections were made against frozen R stages without looking at truth F1/AP, and no scientific parameter or acceptance threshold changed. Both old and corrected source and results are retained.

The final port passes every fixed stage and discrete check, including raw positive support and sink order. This remains a tested-platform result. Inferred-order replay must start from the supplied raw input: substituting the rounded expected F.csv can itself alter a boundary decision.

### Coupled permutation outcomes

All tests use identical observed rows before and after relabeling, including three identical moving-block draws per root. Ordered sequences of generation sets are compared, rather than the older unordered set-of-sets test.

| Estimator | Complete checks passed | Edge sets identical | Interpretation |
|---|---:|---:|---|
| Historical Fast-Phi | 0/80 | 1/80 | Substantial label dependence |
| Unmodified V6.2 candidate | 80/80 | 80/80 | Stable on this cohort, but inaccurate |
| Corrected R-compatible Python | 67/80 | 70/80 | Source fidelity does not imply equivariance; one pair has both fits error |
| Canonical-observation R-safe | 80/80 | 80/80 | Zero mapped coefficient and margin differences |
| Canonical-observation group-cut-safe | 80/80 | 80/80 | Zero mapped coefficient and margin differences |

**Authentic R confirmation.** For root 10009, bootstrap draw 0, the two actual R calls have the same ordered generation sets and 84 selected edges each. Undoing the labels changes coefficient entries by up to **0.2959497** and replaces **12→3 with 6→3**. The symmetric edge difference is two. Both calls match the corrected Python port. This is a finite-sample reference counterexample, not merely an inference from the Python implementation.

### What the canonical wrapper guarantees and changes

The research wrapper orders columns by their complete observed rank-column vectors before invoking the deterministic core. With distinct keys, relabeling yields exactly the same canonical numeric array. Duplicate-column coefficient orbits are averaged, and ambiguous incident/path decisions abstain. This supports a node-name equivariance argument independent of the empirical pass count.

The construction deliberately uses the observation-row sequence in its key. It is not a generally row-order-invariant i.i.d. estimator. Averaging duplicate coefficient orbits also does not prove that the result is a valid closed max-linear coefficient matrix. Merged duplicate intervals are uncertainty blocks, not certified causal generations.

The frozen safeguards are a row-scaled \(10^{-12}\) squared-coefficient snapping band, a \(10^{-6}\) positive-diagonal requirement for path ratios, a \(5\times10^{-12}\) scale-aware generation band, and a \(10^{-10}\) edge-boundary ambiguity band. Unknown/tiny-denominator paths produce abstention; they are not silently omitted to certify an edge. Coverage across all ordered pairs is **71.68%** for canonical R-safe and **76.58%** for group-cut-safe. The missing coverage is reported alongside the lost accuracy.

## 6. The frozen accuracy gate fails without imputing an R failure

Before any new fits, continuation required

\[
\overline{F1_{\rm candidate}-F1_R}\ge-0.01,\qquad
\mathrm{CI}_{.025}\ge-0.02,
\]

using 5,000 paired whole-root bootstrap draws, seed 630001. These are declared engineering margins, not an application-derived cost function. The frozen protocol justifies their scale using the archived typical graph: with a median predicted-plus-true edge count of 99.5, replacing one true positive by one false positive at fixed graph size reduces F1 by about 0.02. The mean limit permits approximately half that loss. The original protocol and its hash are included in the package.

R's root 10004 has no final graph: one signed coefficient row is nonpositive, clipping makes it zero, normalization produces NaNs, and mwp_gr_eps raises an error. Therefore the exact all-twenty R mean difference and bootstrap interval are undefined under the frozen protocol. No value was silently substituted.

A bound is nevertheless decisive. Let \(u\in[0,1]\) denote any possible completion of the undefined R F1. Then

\[
\Delta_{20}(u)=
\frac{\sum_{g=1}^{20}F1_{{\rm candidate},g}
      -\sum_{g:\,R\ {\rm defined}}F1_{R,g}-u}{20}.
\]

For canonical-safe, this ranges from **−0.07077 to −0.02077**. For group-cut-safe it ranges from **−0.11253 to −0.06253**. Even the upper bound is below −0.01. Thus **neither can satisfy the mandatory mean condition for any admissible completion**; no confidence-interval completion could rescue the conjunction.

For transparency, the nineteen complete-case comparisons, conditional on R returning a graph, are:

| Candidate minus authentic R | Mean F1 difference | Paired 95% interval | Wins / ties / losses |
|---|---:|---:|---:|
| Canonical R-safe | −0.02928 | [−0.04428, −0.01739] | 0 / 2 / 17 |
| Group-cut-safe | −0.07674 | [−0.10975, −0.04311] | 1 / 0 / 18 |

These are separately labeled conditional summaries; they are not presented as the missing twenty-case primary analysis. The failure bound applies the original decision threshold and does not tune a new rule after seeing results.

## 7. Secondary motif repair

The reported defect is real. v62_motifs.py:155 returns \(10^9\) when fewer than three finite bootstrap gaps exist. The deletion condition at lines 99–101 can then treat missing uncertainty as a very permissive band.

An exact three-node counterexample has an indispensable direct coefficient .68 competing with an indirect path of .60. With only two finite draws, the archived rule deletes that direct edge. The new separately named guard returns NaN for an unavailable band and explicitly abstains before either comparison. It also recognizes the legacy sentinel.

The original path test considers two retained arcs (v62_motifs.py:68–76). Coefficient closure entries are not automatically structural edge weights. In a separate exact example, the product along retained structural edges is .18, while the old coefficient calculation returns .729 because the closure includes influence from an omitted route. A diagnostic that requires explicit structural weights handles longer retained paths; it is not substituted into the old pilot.

All **12 deterministic motif tests pass**, including the negative examples. No motif cohorts or learner scores were rerun. The guard does not validate coverage or convert \(g\le r\,sd\) into an equivalence test; that original inequality becomes easier to satisfy as uncertainty grows. The V6.2 negative result remains intact and remains a coefficient-only pilot, not a general refutation of neuro-symbolic learning.

## 8. Deliverables, limits and recommended next step

The additive patch introduces four files: the named reference/research implementations, a portable fixture comparator, the motif guard, and its tests. It modifies no historical estimator, result, proposal or model. The patch was applied to a fresh directory and every added file matched byte-for-byte. The portable archive was separately extracted and validated from another working directory without R or network.

The final comparison remains bounded: twenty previously consumed graph roots, sixteen fixed configurations, fourteen hand inputs in known/inferred modes, one dated five-node financial subset, coupled permutations of existing data, and the explicit reference counterexample. The financial subset uses the pinned repository's CRSP 202608 data over the paper dates. It is neither a latest-data claim nor a reproduction of the published 30-node Figure 4.

Runtime and fit counts are recorded by experiment in the accompanying receipts. The main traced R batch takes 361.1 seconds; tracing makes it unsuitable for a raw speed comparison. The final sixteen-variant execution takes about 85 seconds with two workers, followed by twenty rank-only isolation calls. The final permutation evidence uses 703 pipeline attempts and 97 cached full-data originals, plus 112 hand pipeline attempts (56 coupled hand pairs) and 14 row-order diagnostic calls. Earlier source-debug executions and interrupted orchestration logs are retained separately; their values are not new statistical replicates. No learner was fitted.

**Recommendation to the coding agent:** adopt the new R-compatible port and immutable fixtures as the reference oracle. Keep historical Fast-Phi as a separately named approximate baseline with its demonstrated label limitation. Do not promote either safe research wrapper, automatically switch all feature generation to it, or retrain existing models against it.

The remaining scientific choice is the finite-sample coefficient estimator. The evidence supports a small, explicitly scoped comparison of coherent global angular estimates against local estimates under fixed, validated ordering, with zero-row handling and the cost of abstention specified in advance. The global-radius controls are promising development diagnostics, but they have not themselves passed a complete promotion gate. That decision should precede further learning or a larger symbolic model.
