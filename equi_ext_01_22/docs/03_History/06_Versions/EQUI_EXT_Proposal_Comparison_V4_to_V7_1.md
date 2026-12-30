EQUI-EXT / A comparative research proposal across versions 4–7.1

## **Which proposal should move forward?**

Use V7.1 for discussion and keep V7’s primary experiment. It asks whether a learned shortlist improves directed graph recovery when both methods use the same search. Retain the sampling checks from V4, the factor diagnostic from V5 and the validity checks from V6. Each addresses a different way a convincing graph can mislead.

| **Version**            | **Question**                                         | **Most useful contribution**                                                        |
|------------------------|------------------------------------------------------|-------------------------------------------------------------------------------------|
| **V4 · Audit**         | Which financial arrows recur under resampling?       | Separates instability in node ordering from instability in edge estimation.         |
| **V5 · Controls**      | Can preprocessing manufacture apparent dependence?   | Shows a constraint induced by estimating the market factor internally.              |
| **V6 · Framework**     | Can a graph learner respect extreme-value structure? | Defines architectural tests and explicit reasons to withhold a prediction.          |
| **V7 · Experiment**    | Which pairs should reach a fixed graph search?       | Compares two candidate rules on the same observations and proposes a fresh test.    |
| **V7.1 · Explanation** | Which kinds of pairs occupy the available slots?     | Reconnects the study to its source article and tests screening across five budgets. |

## **The result that changes the decision**

Across 108 historical challenge graphs, learned screening gained 6.71 percentage points of directed F1 over a fixed statistical screen. On 54 clean graphs scored against the minimum DAG, the gain was 6.39 points. Splitting those same 54 graphs by density revealed a gap of 0.15 points in sparse cases and 12.62 in dense cases. That contrast motivates the next study.

## **Reading guide**

Pages 2–6 trace the revisions. Pages 7–10 define the current proposal and its measures. Pages 11–16 assess the results and failure cases. Pages 17–20 give the proposed protocol, decision rules and references.

Comparative edition for review • 17 December 2026 • Historical estimates and proposed tests are labeled separately. The five source proposals remain unchanged.

# **How the research question changed**

**The unit of evidence shifts from a recurring arrow in one market to a paired performance difference across independent graphs.**

| **Decision**          | **V4 and V5**                                                                     | **V6 and V7**                                                                                                                |
|-----------------------|-----------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------|
| **Scientific target** | Stability of selected arrows and ranking accuracy when simulation truth is known. | V6 targets direct edges in a structured model. V7 restricts its primary test to the minimum graph of clean positive systems. |
| **Role of learning**  | V4 uses resampling. V5 sketches optional language-model preferences.              | V6 proposes equivariant neural inference. V7 tests a fitted tree ensemble and studies neural effects separately.             |
| **Role of structure** | The base estimator returns a graph. V5 studies cycles after aggregation.          | V6 proposes a constrained closure solver. V7 shares a greedy search across two screens.                                      |
| **Uncertainty**       | A frequency describes repeated selection in resampled data.                       | V6 seeks calibrated abstention. V7 quantifies uncertainty in an average paired effect.                                       |
| **Real data**         | Financial loss networks motivate the method.                                      | A financial transfer test checks prediction. It cannot validate edge directions.                                             |
| **Next decision**     | Which arrows deserve further investigation?                                       | Does the additional training cost buy a measurable gain in graph recovery?                                                   |

## **Why the distinction matters**

A method can select the same wrong arrow repeatedly. Another method can rank real edges near the top and still accept many false positives. A third can estimate a useful dependence pattern without identifying a causal network. These are separate outcomes, and the proposed report preserves all three.

## **Version labels**

V6.1 through V6.4 in the research record identify experiments and code revisions. The proposal labeled V6 summarizes these results. The same numbers should never be counted twice simply because they appear in successive documents.

Source guide / RMLM-Audit FINAL v4 (8 pp.), RMLM Research Proposal V5 (8 pp.), EQUI-EXT Research Proposal V6 (16 pp.), V7 (7 pp.) and V7.1 (8 pp.). References to V6 follow the 16-page research edition. Pages 7–9, 11, 15, 17 and 20 adapt V7. Pages 13–14 and 19 assess V7.1.

# **V4 / Diagnosing unstable arrows**

**The original study asks whether a financial network would look similar if the same period were observed again.**

## **How the audit works**

The starting data contain 2,285 daily observations on 30 US industry portfolios from June 1989 to June 1998. A moving-block bootstrap resamples consecutive days. One analysis estimates the causal order again in every draw. A second holds the original order fixed. The contrast locates sensitivity to that ordering step.

| **Data representation**  | **Edges** | **Full order** | **Fixed order** | **Fit statistic** | **95th percentile** |
|--------------------------|-----------|----------------|-----------------|-------------------|---------------------|
| **Raw losses**           | 136       | 4              | 44              | 0.187             | 0.116               |
| **Market removed**       | 91        | 1              | 30              | 0.082             | 0.118               |
| **With GARCH filtering** | 84        | 2              | 24              | 0.076             | 0.149               |

Representative run from V4, Table 5. The two order columns count edges selected in at least 70% of resamples. Other settings in V4 yielded up to 142 raw edges and 57 stable edges under a fixed order.

## **What the contrast establishes**

For the raw data, holding the order fixed increases the stable count from four to 44. That gives a useful diagnosis of the procedure. It does not show that the extra 40 arrows would recur if the order itself had to be estimated from a new sample. A fixed-order analysis conditions away a major source of variation.

## **How to read the fit test**

The raw statistic exceeds its reported reference cutoff. After market removal it falls below the cutoff. The adjusted analysis also has fewer edges and may have lower power. Passing this check cannot establish a market factor as the sole explanation for the original rejection.

## **What should survive in V7**

Keep the distinction between changing observations and changing an internal decision. In V7 the equivalent control holds a decoder fixed and changes the shortlist. The estimand changes, but the logic of isolating one stage carries over.

Source guide / V4 pp. 1, 5–6, especially Tables 5 and 7. V5 pp. 1 and 5.

# **V5 / When adjustment creates dependence**

**V5 retains the original benchmark and adds a mathematical reason to test the market adjustment itself.**

## **Why an internal market factor is special**

Let m be the equal-weight mean of d return series. Regress each centered series on the centered m over the same dates. The slopes sum to d because the sum of the returns equals d times m. The fitted residuals therefore sum to zero on every date. This is a deterministic constraint even if the original series were independent.

| **Factor strength** | **Raw correlation** | **OLS correlation** | **Raw tail rate** | **OLS tail rate** |
|---------------------|---------------------|---------------------|-------------------|-------------------|
| **0**               | 0.0002              | −0.0339             | 0.0500            | 0.0445            |
| **2**               | 0.7690              | −0.0336             | 0.5675            | 0.0447            |
| **4**               | 0.9258              | −0.0336             | 0.7741            | 0.0447            |

V5 Table 5. Means over 60 paired seeds per scenario. The tail measure is a conditional co-exceedance rate. The oracle-adjusted rate was 0.0500 in each scenario.

## **Why this is a genuine addition**

The original simulation table reappears in V5. This residual experiment contributes separate evidence. It shows how estimating a common factor from the same variables alters their dependence. It does not estimate an edge-recovery score. Any claim about improved graph recovery requires a separate labeled comparison.

## **A second result on cycles**

If every bootstrap graph is acyclic, a directed cycle of length L contributes at most L − 1 selected arrows in each draw. Their average frequencies therefore sum to at most L − 1. At a cutoff of 0.7, three selected arrows would sum to at least 2.1, ruling out a three-cycle. Four could sum to 2.8, below the limit of three. A full cycle check remains necessary.

## **Consequence for the current study**

Keep a separate acyclicity check after decoding and retain unadjusted financial controls. V5’s optional language-model preference term was a proposed experiment. No performance number in V7 depends on it.

Source guide / V5 pp. 4, 6 and 8. V4 p. 5, Table 4.

# **V6 / The five-stage research programme**

**V6 broadens the project into a framework for learning, graph constraints and selective prediction. V7 implements a narrower comparison.**

| **Stage**              | **V6 design**                                                                                  | **Position in V7**                                                                          |
|------------------------|------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| **1 Evidence**         | Combine tail statistics, angular observations, coefficient evidence and bootstrap diagnostics. | A fixed 44-feature representation combines ranks, tail summaries, context and counts.       |
| **2 Prediction**       | Learn precedence, direct edges and uncertainty with an equivariant pairwise network.           | HGB supplies the main screen. GNN and MLP comparisons investigate the architecture.         |
| **3 Coefficients**     | Estimate coherent pair increments for supported generation sets.                               | The shared search uses a prediction objective. The V6 coefficient pilot remains separate.   |
| **4 Structural rules** | Optimize sparse max-times closure under graph and coefficient constraints.                     | A greedy DAG search tests candidate lists. A separate path updates scores conditionally.    |
| **5 Reliability**      | Use resampling, calibration and selective output to withhold uncertain edges.                  | Paired intervals summarize graph performance. Edge-level reliability requires its own test. |

## **What the V6 pilots actually showed**

The V6.3 reference repair matched 869 of 869 supplied comparisons across 49 case contracts, including six matching failures. The V6.4 coefficient stage passed 204 permutation checks with generation sets held fixed. Neither exercise validates the entire proposed system.

## **Why the coefficient claim stays open**

On 20 used roots, reported coverage rose from 0.769 to 0.953 as the tuning count increased from 91 to 360. Mean raw edge count rose from 66.8 to 94.6. Missing truth labels prevented an accuracy comparison. A larger graph can explain greater coverage without improving edge quality.

Source guide / V6 pp. 8–10 and 12–13. V7 pp. 2–3. The proposal number and the pilot identifiers refer to different artifacts.

# **Which V6 hypotheses survived?**

**An unanswered question remains on the research agenda even when the new study uses a different outcome.**

| **V6 question**           | **Available evidence**                                                                                      | **Decision for V7**                                                                      |
|---------------------------|-------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| **RQ1 Equivariance**      | V6 checked one coefficient stage. The new audit checks positive rescaling, a different transformation.      | Keep a complete permutation test as an engineering check. Leave the full guarantee open. |
| **RQ2 Learned ranking**   | The V6 pilot improved average precision. The V7 comparison measures F1 after shared search.                 | Keep learning as the central question and identify the new endpoint explicitly.          |
| **RQ3 Symbolic decoding** | Conditional refinement produced a small historical gain. The full V6 closure solver was a different design. | Retain a paired ablation. Avoid attributing its result to every symbolic constraint.     |
| **RQ4 Common factors**    | V5 established a residual constraint. V6 showed benefits depended on factor strength.                       | Defer factor-model superiority. Scope the primary test to clean systems.                 |
| **RQ5 Abstention**        | A graph-level confidence interval cannot measure the correctness of individual arrows.                      | Keep edge calibration and risk–coverage curves as separate deliverables.                 |
| **RQ6 Transfer**          | Synthetic stress tests and industry portfolios reveal sharp differences by mechanism.                       | Publish failures and identify the population for every positive claim.                   |

## **The trade-off**

V6 is stronger as a long-term agenda for neuro-symbolic research. V7 gives a reviewer a concrete answer to a narrower question about screening. A successful V7 result would establish evidence for that component under the specified design. It would leave the full V6 architecture, factor separation and calibrated abstention unresolved.

## **What to preserve in the manuscript**

Use the V6 questions as a checklist in the appendix. Assign each a test, a result or an explicit open status. This makes the reduction in scope visible and prevents later readers from interpreting a missing table as a successful test.

Source guide / V6 pp. 6, 10 and 12–14. V7 pp. 3–7.

**Learned candidate screening for  
extreme-value graph recovery**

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

# **What counts as a recovered edge?**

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

# **How the comparison isolates screening**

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

# **What the numbers can establish**

**Average precision evaluates a ranking. Directed F1 evaluates the graph that remains after edge selection and orientation.**

| **Earlier experiment**      | **No factor** | **Moderate factor** | **Strong factor** |
|-----------------------------|---------------|---------------------|-------------------|
| **Single run**              | 0.344         | 0.234               | 0.164             |
| **Adjustment only**         | 0.368         | 0.359               | 0.369             |
| **Bagging only**            | 0.746         | 0.519               | 0.370             |
| **Adjustment plus bagging** | 0.744         | 0.744               | 0.750             |

Directed average precision (AP) as originally reported in V4 Table 4 and carried into V5 Table 2. Each condition used 60 paired replications. The two tables describe one experiment.

## **V4 and V5 compared components**

Under a strong factor, the combination gained 0.380 AP over bagging alone. Without a factor it scored 0.002 lower. The early evidence supports a conditional benefit. It also explains why the factor-free comparison belongs in every later adjustment study.

## **V6 changed the scoring procedure**

The learned MLP reached tie-aware directed AP of 0.858 against 0.781 for factor-adjusted bagging with 40 draws on 120 synthetic test graphs. The reported paired gap was 0.0769 with interval \[0.067, 0.087\]. These results condition on saved fits. Different data and tie conventions preclude subtracting a V4 value to estimate progress.

## **V7 changes the decision being scored**

A model can place every true edge ahead of every false one and still accept twice as many edges as it should. For ten true edges followed by ten false edges, perfect ranking gives AP of one. Accepting all twenty gives F1 of 20/30, or 0.667. The example explains why the later graph score can be lower than an earlier ranking score.

Source guide / V4 p. 5. V5 p. 4. V6 pp. 12–13. V7 pp. 4–5. The ten-edge example is illustrative.

# **What the blind challenge established**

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

# **Density changes the size of the gain**

**The learned screen gained more in the dense condition in each of the six historical simulation scenarios.**

| **Scenario**         | **Sparse gain** | **Dense gain** | **Dense minus sparse** |
|----------------------|-----------------|----------------|------------------------|
| **Reference**        | -0.48           | +20.70         | +21.18                 |
| **Small sample**     | +0.24           | +5.49          | +5.24                  |
| **Weak edges**       | +0.70           | +11.36         | +10.66                 |
| **Multiple shocks**  | +1.57           | +16.57         | +15.00                 |
| **Noisy max-linear** | +1.52           | +12.07         | +10.55                 |
| **Additive**         | +2.54           | +8.29          | +5.75                  |

Historical generating-edge directed F1 in percentage points, HGB screen minus CTS with shared search. Nine graphs per density and scenario. Differences use unrounded values.

## **Why a fixed shortlist can become restrictive**

At d = 100 there are 4,950 unordered pairs. A nominal 5d shortlist keeps 500. With 100 true edges, it has room for 400 irrelevant pairs while still retaining every true link. With 400 true edges, that allowance falls to 100. The calculation illustrates pressure on the shortlist. It does not predict which pairs a particular method will miss.

## **What the clean subset adds**

With the minimum target on 27 sparse graphs, the two scores were 85.55% and 85.39%. On 27 dense graphs they were 62.08% and 49.46%. The larger relative advantage occurs where both methods have more room for improvement. The sparse reference case even favored the statistical screen on the generating target.

## **How to test this prospectively**

Estimate the mean paired difference in each density and subtract the sparse estimate from the dense estimate. Preserve both groups regardless of the result. The historical split inspired the hypothesis, so only a new experiment can provide a fresh check.

Source guide / V7 p. 4. Historical evaluator tables \[7–8\]. Percentages and differences are rounded separately.

# **V7.1 / The budget changes the answer**

**The new development analysis shows why a claim about density needs to specify the number of candidate pairs.**

## **Two ways to handle a tie**

For each of 54 clean development graphs, we recomputed both screens at five budgets. The historical rule retains every pair within 10⁻¹² of the boundary. The exact-budget diagnostic allocates only the remaining slots uniformly across the tied group. It computes expected inclusion weights analytically. Neither analysis orients edges.

| **Slots** | **Sparse, ties** | **Dense, ties** | **Sparse, exact** | **Dense, exact** |
|-----------|------------------|-----------------|-------------------|------------------|
| **d**     | +16.74           | +5.02           | +17.89            | +7.20            |
| **2d**    | +7.04            | +14.52          | +7.33             | +16.64           |
| **4d**    | +3.30            | +26.34          | +3.82             | +27.67           |
| **5d**    | +2.32            | +26.71          | +2.69             | +27.90           |
| **8d**    | +0.69            | +22.19          | +0.73             | +22.57           |

Learned minus CTS minimum-graph screening recall, in percentage points. Each column averages 27 graphs reused at every budget. The last two columns extend the equal-slot diagnostic to all budgets. These are development results, separate from the historical challenge.

## **Where V7.1 improves the argument**

At d slots the sparse advantage is larger. At 5d the dense advantage dominates, even after removing excess slots due to ties. The fixed rule allows five slots per generating edge at sparse density and only 1.25 in dense cases. It covers 52.6% of all pairs at d = 20 and 10.1% at d = 100. Both size and density change the selection task.

## **A wording change before submission**

Call the primary rule a nominal 5d budget with inclusive ties. In the 27 dense development graphs CTS retained 287.70 pairs on average and HGB retained 283.33. Reserve the phrase “exactly 5d slots” for the fractional diagnostic. Keep the primary decoder at its original operating point.

Source guide / V7.1 sections 02, 04 and 05. Recomputed with frozen HGB and CTS on public development inputs. See verify71.py and paired.csv.

# **Does HGB avoid common ancestors?**

**The shortlist contains fewer pairs that share an observed ancestor but have no directed path between their endpoints.**

| **Pairs at exactly 5d slots**        | **HGB** | **CTS** | **Difference** |
|--------------------------------------|---------|---------|----------------|
| **Direct in the minimum DAG**        | 170.81  | 100.07  | +70.74         |
| **Indirect path, no direct link**    | 65.07   | 69.10   | −4.03          |
| **Shared ancestor, no path**         | 43.63   | 113.97  | −70.34         |
| **Neither path nor shared ancestor** | 3.81    | 0.19    | +3.63          |

Mean expected counts over 27 dense development graphs. A directed path takes priority over shared ancestry. The four counts sum to the same budget before rounding.

## **Why the counts alone are insufficient**

At a fixed budget, adding correct links must remove an equal number of nonedges. A decline in one error category can follow mechanically. We therefore computed scores from X first, then removed all true minimum-graph pairs for evaluation only. Within the remaining pairs we compared each method’s highest-ranked d, 2d or 3d pairs. Each method now contributes exactly the same number of nonedges per graph in expectation.

| **Nonedges examined** | **HGB share** | **CTS share** | **Difference** | **Lower for HGB** |
|-----------------------|---------------|---------------|----------------|-------------------|
| **d**                 | 34.93%        | 56.61%        | −21.69 pp      | 26 of 27          |
| **2d**                | 31.78%        | 54.34%        | −22.56 pp      | 26 of 27          |
| **3d**                | 30.48%        | 53.01%        | −22.53 pp      | 27 of 27          |

Share with a common ancestor and no path. At 2d the remaining graph tied. The other graph at d favored CTS. This new control uses labels only after scoring and is unsuitable for deployment.

## **What the new control adds**

At d, the indirect-path share rises from 43.39% for CTS to 62.19% for HGB. The mix of false candidates changes even at equal counts. A stronger mechanism test would compare a full and a reduced learner trained on the same training graphs, holding features and settings constant except for the common-source summaries. Confirm on fresh graphs before attributing the pattern to a feature.

Source guide / V7.1 section 04, reproduced here. New exploratory control in nonedges.csv. Observed ancestors and hidden common causes are distinct cases.

# **Better ranking, more false edges**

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

# **Finance remains a demanding test**

**The early papers asked which arrows recur. The later study asked whether scores predict future joint losses. The two tests have different denominators.**

| **V4 and V5, top 30 pairs**   | **Directed overlap** | **Skeleton overlap** | **Rank agreement** |
|-------------------------------|----------------------|----------------------|--------------------|
| **Single run**                | 2.7                  | 3.8                  | 0.12               |
| **Raw bagging**               | 5.0                  | 5.8                  | 0.43               |
| **Adjusted bagging**          | 3.3                  | 5.0                  | 0.19               |
| **Empirical tail dependence** | —                    | 9.4                  | 0.68               |
| **Rank correlation**          | —                    | 11.8                 | 0.75               |

Ten comparisons among five disjoint nine-year periods. Overlap is a count of shared pairs. A dash identifies a method that does not output directions. The period pairs share windows.

## **The original warning**

Raw bagging increased directed overlap from 2.7 to 5.0. Factor-adjusted bagging reached 3.3. On the undirected task, rank correlation produced 11.8 shared pairs. Persistent market dependence may be valuable for reproducibility even if removing it helps recover a synthetic graph under specific factor assumptions.

## **The later transfer experiment**

Across 21 test years from 2005 through 2025, the mean correlation of raw GNN scores with future joint exceedances was 0.208. The Spearman baseline reached 0.393. The observed deficit is 0.185 correlation units. A forecast of simultaneous losses has no information about which industry caused the other to move.

## **What cannot be inferred**

A negative result in finance may reflect shared shocks, changing regimes, signed effects, an ill-matched prediction target or other features of the data. The sample-count intervention studied clean synthetic graphs. It cannot determine which of these explanations applies to industry returns. Keep the financial result visible as a limit on transfer.

Source guide / V4 pp. 5–7. V5 p. 5. V6 p. 11. V7 p. 7 and financial study \[11\].

# **Proposed independent evaluation**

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

# **How the decision rules differ**

**The number 0.02 appears in both V6 and V7. It describes opposite sides of the comparison.**

| **Decision**            | **V6 proposal**                                                                       | **V7 proposal**                                                                                       |
|-------------------------|---------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|
| **Accuracy**            | Require a positive lower bound for AP improvement and F1 non-inferiority within 0.02. | Use minimum-DAG directed F1 as primary. A lower bound above zero supports improvement.                |
| **Practical value**     | The margin allows a limited F1 loss if ranking improves.                              | A lower bound above +0.02 would support a gain beyond a proposed cost threshold.                      |
| **Coverage**            | Target 90% accepted-pair coverage with a risk–coverage curve.                         | A fixed candidate budget controls search. Coverage of abstaining predictions is a different quantity. |
| **Structural validity** | Check cycles, unresolved values, closure and normalization.                           | Check graph validity and mask containment. Preserve failures and paired rows.                         |
| **Uncertainty**         | Resample independent graph roots and separate training variation.                     | Use a stratified paired interval for a fixed fitted screen on new independent graphs.                 |

## **How a reviewer would interpret the same result**

Suppose the estimated gain were three points and the interval ran from one to five. This would support a positive effect, while the lower endpoint would fall short of the proposed two-point benefit. If the interval ran from minus one to seven, the test would remain inconclusive even though the point estimate was unchanged.

## **What must be settled before prediction**

Commit the target construction, numerical tolerance for equal paths, graph generator, time limits, software versions and custody procedure. Specify how to handle zero estimated variance and any integrity failure. Preserve the historical decision rules in the archived documents. The prospective design awaits review.

Source guide / V6 p. 12, section 9.1. V7 p. 6. The intervals above are worked examples, separate from experimental results.

# **V7.1 / Returning to the source article**

**V7.1 is the stronger discussion draft because it explains how screening relates to the original industry-portfolio estimator.**

## **The distinction that matters**

Klüppelberg and Krali first estimate an order, then squared max-linear coefficients. A threshold tests whether direct evidence exceeds an indirect explanation. EQUI-EXT screens unordered pairs before a separate search assigns directions. The original article was absent from V7’s bibliography. V7.1 restores it and proposes a separate comparison between whole procedures.

| **Study**                | **What remains fixed**                                                                                       | **What it can establish**                                                                                 |
|--------------------------|--------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| **144 graphs, primary**  | Same input, 5d rule with boundary ties, shared Max-Plus search and weighted minimum target.                  | Average effect of changing the candidate rule in the balanced design.                                     |
| **24 graphs, proposed**  | 30 nodes, 2,285 observations, two densities and 12 graphs per density. Same inputs and targets in every arm. | Descriptive comparison of full procedures at the article’s dimensions. This is a separate synthetic test. |
| **Financial portfolios** | Matched dates and preprocessing. No known directed truth.                                                    | Stability or joint-loss prediction. Neither confirms the simulated graph results.                         |

## **What to freeze before the 24-graph comparison**

In the article, order estimation uses a = 1.3, ε = 0.1 and 250 exceedances. Equation (32) selects a graph by normalized structural Hamming distance among neighbors in a five-value grid. The portfolio application selected δ = 0.1 and r = 92. Reproduce the selection procedure for new inputs. Fix tie handling, the grid and failure rules before scoring. Validate the reference against fixtures first.

## **Recommendation**

Use V7.1’s introduction, feature table and comparison plan. Keep V7’s single primary endpoint. Label the common-ancestor pattern exploratory. Defer the 24-graph study if the reference fails validation. Matching d and n alone cannot reproduce financial dynamics.

Source guide / Klüppelberg, C. and M. Krali. Causal analysis of extreme risk in a network of industry portfolios. arXiv 2504.00523v2, sections 7.1–7.2 and equation (32). V7.1 sections 01 and 06.

# **Work plan and references**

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
