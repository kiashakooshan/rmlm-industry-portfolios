**A controlled study of graph density, sample size and structural refinement**

When several variables experience extreme events together, a direct link, an indirect path and a shared shock can produce similar observations. A graph recovery method must first decide which pairs deserve closer examination. A missed pair cannot be recovered by any later search restricted to that list.

## **Research question**

Does a learned screen improve recovery of the minimum max-linear graph over a fixed tail statistic when both supply candidates to the same structural search? How much does that advantage change with graph density?

## **What the existing evidence supports**

<table>
<colgroup>
<col style="width: 23%" />
<col style="width: 35%" />
<col style="width: 40%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>Study</strong></th>
<th><strong>Result</strong></th>
<th><strong>Interpretation</strong></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><strong>Blind challenge<br />
108 graphs</strong></td>
<td>73.04% versus 66.33% directed F1 with a common decoder.</td>
<td>Learning improved the candidate list on the tested simulation families.</td>
</tr>
<tr class="even">
<td><strong>Density analysis<br />
54 graphs per group</strong></td>
<td>The gain was 1.02 points at d edges and 12.41 points at 4d edges.</td>
<td>The difference motivates a fresh test with equal density weights.</td>
</tr>
<tr class="odd">
<td><strong>Sample-size audit<br />
8 clean base graphs</strong></td>
<td>GNN F1 fell from 92.27% to 87.24% as n rose from 240 to 2,048.</td>
<td>Ranking improved while the model accepted more false edges.</td>
</tr>
</tbody>
</table>

The first two rows use generating edges. The third uses the weighted minimum graph. Density results are post hoc. Sources \[7–9\].

## **Proposed study**

We propose a separately administered test on 144 fresh graphs. The primary comparison fixes the structural decoder and changes only the candidate selection rule. A paired analysis will estimate the mean difference in directed F1 and report the sparse and dense results separately.

The study will deliver a reproducible estimate of when screening helps and an account of where recovery fails. Neural message passing and conditional Max-Plus refinement remain secondary analyses. The financial experiment tests prediction of joint losses and cannot validate causal directions.

## **Decision requested**

Approve the primary target, comparison and evaluation design for prospective registration. The legacy final test set remains sealed. No algorithm or result in this proposal depends on access to it.

# **1. What counts as a recovered edge?**

Let X contain n observations of d variables. A directed acyclic graph (DAG) specifies which variables can directly influence each node. In a positive recursive max-linear model, a node takes the maximum of its own innovation and the weighted values of its parents \[1, 2\].

## **The generating graph can contain invisible edges**

Suppose A influences B with weight 0.8, and B influences C with the same weight. The path from A through B transmits 0.64 times A. Adding a direct edge from A to C with weight 0.5 leaves C unchanged for every positive realization. An estimator observing only X cannot distinguish the two generating graphs.

For clean positive systems we retain a direct edge only when its weight strictly exceeds the strongest product along an alternative path between its endpoints. This weighted minimum DAG is the primary target for the proposed study. A graph with all generating links remains a useful simulation reference.

| **Setting**                                  | **Scoring target**                                                 | **Limit on interpretation**                                                    |
|----------------------------------------------|--------------------------------------------------------------------|--------------------------------------------------------------------------------|
| **Clean positive max-linear**                | Weighted minimum DAG, with generating DAG as sensitivity analysis. | Alternative paths can make a generating edge redundant.                        |
| **Shared shocks or measurement noise**       | Generating edges between observed variables.                       | A common cause can induce dependence. The latent structure remains unobserved. |
| **Signed saturation or additive mechanisms** | Generating edges for simulation diagnostics.                       | The positive max-linear reduction has no assumed validity here.                |
| **Financial portfolios**                     | Future joint exceedance rates.                                     | The data provide no reference DAG for causal scoring.                          |

## **What remains to be tested**

Tail coefficients offer a statistical route to directionality under specific model assumptions \[3\]. S3ME first screens pairs and then searches for a directed structure \[4\]. Learning from simulations can exploit recurring patterns across graphs \[5\], including incidental properties of the generator \[6\].

EQUI-EXT isolates one question within that literature. When a fixed search procedure can inspect only a small fraction of possible pairs, how many correct directed edges does a learned shortlist make available? Holding the search fixed lets us compare the two selection rules directly.

## **Evidence for the target definition**

An independent code audit reconstructed 324 public graphs. On the 270 max-linear graphs, removing each edge in turn confirmed 715 redundant edges among 38,250 generating edges. The resulting labels agreed with the public minimum graphs. Private challenge labels were unavailable for this check \[8\].

# **2. How the comparison isolates screening**

## **Two screens, one search procedure**

**CTS.** This statistical screen ranks a directed pair by the target’s average normalized rank when the source rank exceeds 0.85. It adds 2 to the rank sum and 4 to the count to stabilize small samples. This is the project’s fixed comparator inspired by tail asymmetry \[3\].

**Learned screen.** A histogram gradient boosting classifier (HGB) scores every ordered pair from 44 features. These include co-exceedances, rank and partial correlations, estimated Max-Plus gains, indirect paths, shared sources and three count descriptors. Training uses the generating edges of 108 simulated graphs and equal total weight per graph.

**Common decoder.** For each unordered pair we keep the higher directional score. Both methods retain the leading 5d pairs, including scores within 10⁻¹² of the cutoff. The same greedy search starts from an empty DAG, permits edge additions, removals and reversals, enforces acyclicity and limits each node to ten parents. The search uses the same Max-Plus prediction error and complexity penalty in both arms.

**Training check.** A replay on the public training split reproduced all 70 fitted trees and the scores on 216 validation and development graphs. The serialized files differed. This check supports reproducibility of the fit while leaving the historical training record incomplete \[8\].

## **How much recovery does the mask permit?**

Let T be the number of target edges, H the number whose pairs survive screening, A the number predicted and t the number predicted correctly. With a nonempty target, directed F1 equals 2t/(T + A). Because t cannot exceed H or A, the best possible F1 under the mask is bounded by the following quantity.

**F1 ≤ 2H / (T + H)**

The retained true edges themselves form a DAG, so this bound is attainable under a mask and acyclicity alone. With the parent cap, replace H with the sum of the retained true incoming counts capped at ten per node. A greedy search can still fall short.

## **Where the neural and structural models enter**

The graph neural network (GNN) combines each ordered pair with summaries of incoming and outgoing edges and messages through intermediate nodes. A comparable multilayer perceptron (MLP) uses the same features without message passing. Shared functions and symmetric aggregation make the score computation equivariant to node relabeling in exact arithmetic. Ties and floating-point effects require separate output checks.

In the neural comparison, direct decoding accepts high scores subject to acyclicity. Conditional refinement updates scores once using the change in prediction error given the initial parents. This differs from the common search used in the primary screening comparison.

# **3. What the blind challenge established**

Benchmark II used 108 graphs each for training, validation, development and a one-time blind challenge. The challenge crossed six scenarios, three dimensions and two densities with three graphs per cell. All methods received only X at inference. The table reports graph-level means for the historical generating-edge target \[7\].

| **Pipeline**                       | **Directed F1** | **What varies**                  |
|------------------------------------|-----------------|----------------------------------|
| **Learned screen + shared search** | 73.04%          | HGB ranks the candidate pairs.   |
| **CTS + shared search**            | 66.33%          | CTS ranks the candidate pairs.   |
| **HGB + conditional refinement**   | 76.60%          | A separate score-based pipeline. |
| **HGB + masked direct decoding**   | 76.03%          | Control for the refinement step. |
| **S3ME, validation choice γ = 3**  | 44.12%          | End-to-end R comparator.         |
| **S3ME, experiment preset γ = 10** | 17.30%          | End-to-end R comparator.         |

R results use the archived implementation. They differ in screening, budget, penalty and search. Only the first two rows isolate the screening rule.

## **A larger gain on dense graphs**

With the shared search, learned screening gained 6.71 percentage points in directed F1. The stratified paired 95% bootstrap interval was 6.25 to 7.15 points. The learned screen won on 73 graphs, tied on 31 and lost on 4. CTS admitted 195 additional candidate pairs across 51 graphs under the common boundary rule.

| **Generating edges** | **Graphs** | **Learned F1** | **CTS F1** | **F1 gain** | **Screen recall gain** |
|----------------------|------------|----------------|------------|-------------|------------------------|
| **d**                | 54         | 87.31%         | 86.30%     | +1.02 pp    | +4.72 pp               |
| **4d**               | 54         | 58.77%         | 46.36%     | +12.41 pp   | +25.03 pp              |

pp = percentage points. Gaps use unrounded scores. The sparse reference scenario favored CTS by 0.48 points. This density analysis followed the original evaluation \[8\].

## **What changed in the candidate sets**

The mean mask-only F1 ceiling rose from 80.74% to 91.97%. Of the 2,010 net additional correct directed edges, at least 1,929 are accounted for by pairs available to only one method. This count bound uses the frozen masks, predictions and evaluator-reported counts. Its denominator differs from macro F1 \[8\].

On the 54 clean graphs with minimum-DAG labels, the learned screen scored 73.81% versus 67.43% for CTS. The overall 6.39-point gap compressed to 0.15 points in sparse cases and grew to 12.62 in dense cases. This exploratory result motivates the balanced prospective design.

# **4. Better ranking, more false edges**

The sample-size audit used 24 base graphs from three mechanisms. Each supplied four nested sample sizes and two unit scales. The primary endpoint used the eight clean positive graphs and the weighted minimum target. Neural results average seeds 44–46 within each graph. HGB uses one frozen fit \[9\].

| **Conditional F1** | **128 rows** | **240 rows** | **1,024 rows** | **2,048 rows** | **Δ vs 240¹** |
|--------------------|--------------|--------------|----------------|----------------|---------------|
| **GNN**            | 89.01%       | 92.27%       | 90.45%         | 87.24%         | −5.02 pp      |
| **MLP**            | 88.39%       | 92.81%       | 95.84%         | 95.43%         | +2.62 pp      |
| **HGB**            | 85.50%       | 91.53%       | 94.58%         | 94.76%         | +3.24 pp      |

¹ Last column compares 2,048 with 240 rows using unrounded means. The evaluator’s 95% descriptive interval for GNN was −6.34 to −3.61 points. There were two base graphs per design cell.

## **The GNN admitted more false edges**

All eight base graphs lost F1 after averaging the primary seeds. The changes for seeds 44, 45 and 46 were −7.76, +0.28 and −7.59 points. Directed average precision rose from 97.69% to 98.62%, and candidate recall reached 100%. The mean number of false positives rose from 6.46 to 18.04. Precision fell from 90.87% to 79.45%.

## **An exploratory test of the two count features**

We kept all 2,048 observations, the decoder, weights and thresholds fixed. We substituted the sample count n and the number k of retained rows from each graph’s 240-row prefix in the indicated log features. All 80 unmodified neural score matrices matched the archive exactly before intervention \[10\].

| **Feature inputs at 2,048 rows** | **GNN F1** | **GNN false edges** | **MLP F1** |
|----------------------------------|------------|---------------------|------------|
| **Observed values**              | 87.24%     | 18.04               | 95.43%     |
| **Replace log(n) only**          | 91.09%     | 10.67               | 95.64%     |
| **Replace log(k) only**          | 89.37%     | 13.79               | 96.25%     |
| **Replace both**                 | 92.52%     | 7.96                | 94.87%     |

Conditional minimal-DAG means over the same eight graphs and seeds 44–46. False edges are mean counts per graph and seed. All five seeds are retained in the analysis files.

Substituting both values raised mean GNN F1 on each base graph. These artificial inputs can be inconsistent with the other 42 features. This post hoc test shows sensitivity to the count descriptors. It provides no independent evidence for deploying the substitution or for attributing the financial result to sample size.

Positive column rescaling left all 1,056 score and mask pairs and 2,112 DAG pairs identical. Rank-based inputs predict this behavior. It leaves other simulation shortcuts possible.

# **5. Proposed independent evaluation**

The new study tests one primary contrast on fresh draws from specified clean mechanisms. The existing challenge and sample-size panel have already informed the design. Neither can serve as a new confirmation set.

## **Design and primary endpoint**

| **Design choice**    | **Proposed specification**                                                                                                                              |
|----------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Graph population** | Positive max-linear systems with independent Pareto innovations of index 1. Randomize node order after sampling edges above the diagonal.               |
| **Three regimes**    | Reference uses n = 240 and weights 0.60–0.90. Small samples use floor(0.75d) and the same weights. Weak edges use n = 180 and weights 0.12–0.38.        |
| **Allocation**       | Cross 3 regimes, d of 20, 50 or 100 and densities d or 4d. Draw 8 independent graphs per cell for 144 total. Each cell has weight 1/18.                 |
| **Comparison**       | Freeze HGB and CTS, the 5d rule with boundary tolerance, and common Max-Plus search with γ = 1. Each method sees identical observations.                |
| **Primary outcome**  | Within each graph, subtract CTS directed F1 from learned directed F1 against the weighted minimum DAG. Average paired differences equally across cells. |

## **Precision and decision rule**

Use a two-sided 95% interval with the stratified paired standard error and a Satterthwaite degrees-of-freedom approximation. A lower endpoint above zero supports a positive effect. A lower endpoint above two percentage points supports a gain beyond the proposed practical threshold. Report all estimates and intervals if either criterion fails.

Two points is a proposed threshold for a gain worth the added training cost. With 144 graphs, a true two-point gain and a within-cell paired standard deviation of eight points, a normal approximation gives 85% power against zero. At ten points of variation, power falls to 67%. These planning assumptions require agreement before registration \[10\].

## **Safeguards and reporting**

An independent evaluator will commit the generator, seed hashes and target definitions before inference. Freeze and hash predictions before scoring. Record invalid, cyclic or missing predictions as zero F1 for the affected method, retain the paired row and report failure rates. Any integrity failure pauses scoring for review.

Report sparse and dense effects, their difference, actual budgets, generating-edge F1, screening recall, precision and runtime as secondary descriptive outcomes. Preserve negative results and avoid selecting a density or seed after scoring. The proposed panel is separate from the legacy lockbox.

# **6. Scope, work plan and references**

## **Limits of the evidence**

In the training robustness study on 48 new graphs, conditional GNN exceeded a comparable MLP by 1.44 F1 points. No seed pair met the precision-matching requirement, so the two models operated at different precision levels. Under signed saturation at 2,048 observations, conditional F1 was at most 2.13% for the three model averages. These experiments place the neural contribution in context \[9\].

In a retrospective study of 30 industry portfolios over 21 test years, the mean rank correlation with future joint exceedances was 0.208 for raw GNN scores and 0.393 for a Spearman baseline. A shared shock can produce joint losses without a direct edge. This outcome limits claims about financial prediction \[11\].

## **Proposed four-week work plan**

| **Period** | **Deliverable and decision**                                                                                                                             |
|------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Week 1** | Agree on the estimand and two-point threshold. Verify model hashes, time limits, custodian separation and minimum-graph fixtures. Register the protocol. |
| **Week 2** | Generate the independent panel, freeze the two prediction sets and validate masks and DAGs. Release outcomes only after the integrity checks pass.       |
| **Week 3** | Compute the paired estimate, density summaries, uncertainty and failure analysis. Report any protocol deviation and archive every run.                   |
| **Week 4** | Deliver the manuscript draft, reproducibility package and a decision on whether the count-feature sensitivity merits a separate study.                   |

## **Selected literature**

**\[1\]** Gissibl, N., and C. Klüppelberg. “Max-linear models on directed acyclic graphs.” [arXiv 1512.07522](https://arxiv.org/abs/1512.07522)

**\[2\]** Gissibl, N., C. Klüppelberg, and S. Lauritzen. “Identifiability and estimation of recursive max-linear models.” [arXiv 1901.03556](https://arxiv.org/abs/1901.03556)

**\[3\]** Gnecco, N., N. Meinshausen, J. Peters, and S. Engelke. “Causal discovery in heavy-tailed models.” [arXiv 1908.05097](https://arxiv.org/abs/1908.05097)

**\[4\]** Li, M., and D. Castro-Camilo. “Causal Discovery in Multivariate Extremes via Tail Asymmetry.” Version 2, December 2026. [arXiv 2604.21620v2](https://arxiv.org/abs/2604.21620v2)

**\[5\]** Lorch, L., et al. “Amortized Inference for Causal Structure Learning.” [arXiv 2205.12934](https://arxiv.org/abs/2205.12934)

**\[6\]** Montagna, F., et al. “Shortcuts for causal discovery of nonlinear models by score matching.” [arXiv 2310.14246](https://arxiv.org/abs/2310.14246)

## **Project evidence**

\[7\] Benchmark II Blind Challenge Evaluation, per-graph results and paired intervals. The archived R source snapshot begins 78324624. It is tracked separately from the theoretical paper \[4\].

\[8\] Independent Target and Screening Audit, sections 1–5. HGB Replay and Screening Bounds, density metrics and exclusive-pair bounds.

\[9\] Training Robustness Evaluation and Independent Sample Size and Rescaling Audit, primary results, per-input metrics and the rescaling checks.

\[10\] Version 7 analysis supplement, verification, count-feature intervention and sample-size planning scripts.

\[11\] Financial Transfer and Consolidation, fixed retrospective study, 2005–2025.
