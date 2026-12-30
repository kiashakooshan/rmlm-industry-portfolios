# Technical handoff from sessions 08 and 09

This reconstructs chat-only reasoning. Session 07 is the prior definition of the physical experiment. The claims below are candidates for independent scrutiny. None is an empirical improvement in the formal proposal's graph F1.

## What one observation means

An episode has two rounds. In each round exactly two of m parallel mediators have a large local shock, giving hidden sets S and W in rounds one and two. An episode has one fixed direct coefficient c. For each input x in (1,2,4,14,15,16), the unobserved output is

    Y(x) = max(c*x, 0.1, max_i rho_i * max(0.54*x, H_i)).
    (1-e)*Y(x) <= Z(x) <= (1+e)*Y(x).

Only Z, x and the design are seen. Active shocks lie in [18,20], other shocks equal 0.1, each constant within a round. Weak c is in [0,.45], strong c in [.50,.54]. The gap is an assumption. Residual transmissions obey 0 <= rho_i <= 5/6. The cap on sum(1-rho_i) applies separately in each round. The four-path illustration uses e=.02 and cap 1.60. The five-path example below uses e=.02 and cap 2.

For a diagnostic first round randomly assign strictly ordered distinguishable levels, allowing a tie in the last two positions. The largest residual among the two active paths reveals the first active rank at x=1. Thus the possible initial pairs form a group G comprising the first active path and any one later path. Denote its size by K. Round two chooses one target pair T uniformly within G. The policy's binary signal B=1 means that the prescribed verifier obtained a conclusive answer in round two. In the stated numerical construction B=1 exactly when W=T. A miss is an abstention. Neither an arbitrary confidence score nor the correctness of an unknown graph is observed.

For identification we pool independent episodes from a common joint law of S and W. Crucially, this law is invariant to the randomized order and applied designs. All required assignment probabilities are positive, known and independent of hidden states conditional on recorded information. Useful signals are probabilities across episodes, not a full transition table obtained from one trial.

## Session 08 — what is lost when only B is stored?

Let m=4. Start with uniform S. Write p for the probability of staying, a for changing exactly one member, and b for replacing both. Each single replacement has probability a/4 conditional on S. Then b=1-p-a. Research 07 had the more restrictive a=4(1-p)/5. The following values refer to a correct answer on a preassigned question.

    D = P(B=1) = p/2 + a/8
    J = P(B=1 and K=1) = p/6
    F_overlap = 1/3 - a/24 = 1/3 - D/3 + J.

F_overlap is the value of a predetermined two-round policy targeting two distinct pairs with one common member. It is not automatically the best policy. The other two fixed-policy values are 1/3-p/6 and 1/3-b/6. Derive this by subtracting the probability of a double hit from 2/6. The formula for D follows by conditioning on K=1,2,3 with probabilities K/6. In a group of size K, each other possible pair shares one member with S. Only the K=1 signal unambiguously tells us that S=W on a hit.

| p | a | b | D | F_overlap | Preferred of these two |
|---|---|---|---|---|---|
| .57 | .32 | .11 | .325 | .320 | D |
| .64 | .04 | .32 | .325 | .331666… | F_overlap |

The Bernoulli success sequence alone cannot separate these independent environments under the diagnostic logger. Additional information is present in the raw observations. Test whether computing K explicitly helps over a learner with the same raw data. The per-episode quantity (1-B)/3 + 1{B=1,K=1} has expectation F_overlap under these assumptions. It estimates a population value, not the missing counterfactual outcome of that particular episode.

An exploratory calculation for two other equally weighted groups (.50,.32,.18) and (.71,.04,.25) compared an equal split of direct trials between D and F_overlap against applying the identity to all D trials. At n=500 independent training episodes per group, the reported expected test success was approximately 33.29% and 33.66% respectively. This is a small, model-dependent difference. It does not show a general learning advantage. The supplied script checks the underlying population identities, not that finite-sample table. To reconstruct it, compare independent binomial successes for the split design. For all-D logging let L~Bin(n,D) and U|L~Bin(L,J/D). Pick D if 4L>n+3U. Break ties toward the fixed policy in both arms.

## Session 09 — remove exchangeability of pair identities

Use an arbitrary joint probability table P[S,W]. With m=5 there are ten pairs and 100 entries, including normalization. The target of the rank claim is this probability table, not causal adjacency, path weights or the full graph. A fixed first target A followed by C succeeds with probability P(S=A)+P(W=C)-P(S=A,W=C) under invariant transitions and exact hit detection.

### Constructed failure of the restricted policy

In either world choose the initial row uniformly. Both have identical first and second marginals.

| S | W in world A | W in world B |
|---|---|---|
| 12 | 45 | 35 |
| 13 | 25 | 45 |
| 14 | 35 | 25 |

The notation 12 means the unordered pair {1,2}. Every candidate in G shares an item with S. Here W is always disjoint from S. Hence the second action T in G never hits. With active shock amplitude 20, zero measurement error, and equal residuals .75 outside T, all six second-round readings are 15. Match first-round data and c between worlds. The entire restricted history can then be identical, even retaining raw readings. The values of fixed plans 12 then 35 and 12 then 45 are respectively (2/3,1/3) in A and (1/3,2/3) in B. These plans are compared only to each other.

### Equal-cost modification

Randomize the labels assigned to first-round levels (5/6,.71,.61,.525,.525). The last two can tie because exactly two paths are active. First-round cost is about 1.797. In the second round keep T at 3/8 each. The baseline uses .75 on all three remaining paths. The modified schedule chooses an extra random pair R disjoint from T, gives its two paths 17/24 each, and assigns the remaining path 5/6. Both second designs cost exactly 2.

At x=1 the modified output lies in [6.615,7.65] for a hit, [12.495,14.45] for a miss without the high path, and [14.70,17] when the high path is active. On a hit, x=16 separates weak from strong by an upper weak reading of 7.65 and lower strong reading of 7.84. The new bit is whether W is a subset of T union R. The modification preserves which episodes yield an immediate answer under the contract. It changes the observation on certain misses. The five-path numerical example is not a general physical feasibility proof.

### Exact rank check and proof idea to challenge

There is one column per ordered latent transition (S,W). For every feasible G and T in G use indicator rows for S in G, and for S in G with W=T. For singleton G only, add rows for S in G and W contained in T union R for each permitted R. Assignment probabilities can be divided out under the randomized protocol. The baseline has only the first two types of rows. Results from rational elimination are

| m | columns | baseline rank | enriched rank |
|---|---|---|---|
| 4 | 36 | 36 | 36 |
| 5 | 100 | 80 | 100 |
| 6 | 225 | 150 | 225 |
| 7 | 441 | 252 | 441 |

A proposed explanation is that singleton groups identify each row sum and diagonal entry. For distinct S and T sharing one path, a two-element group {S,T} and target T reveal P[S,T]+P[T,T]. Subtraction identifies P[S,T]. With binary feedback only, disjoint entries in each row appear only through their sum. For singleton G={S}, target S, and R disjoint from S, the enriched event sums entries over all pairs in S union R. All except P[S,R] are already known. Check whether this argument is valid for the stated observation model and distinguish symbolic availability of all groups from experimentally feasible orders. The rank table covers ideal signal maps. It says nothing about numerical conditioning, sample complexity or neural utility.

A necessary control is to allow T outside G. With singleton G, randomized unrestricted targeting can itself identify off-diagonal terms given enough data. Test whether the new schedule preserves useful current answers or reduces future cost compared with this stronger control.

### Unresolved failure mode and multi-output limit

If the first design changes W, the common table P[S,W] may not exist. Varying the second-round encoding cannot by itself reveal how W would have responded to an untried first design. An audit should distinguish untestable invariance from situations where randomized overlap or sensitivity bounds allow valid statements.

A separate two-output toy example used a mixture of two target policies for one shared action. With known probabilities and overlap, weighting the hit for output j by pi_j(T|history)/mu(T|history) reproduced each separate policy's expected hit rate. This was an expectation identity, not an experiment demonstrating lower sample cost, complete recovery or benefit from a neural model. That illustration is not part of the supplied checks.

## Primary reading leads for independent verification

- [Identifiability and estimation of recursive max-linear models](https://arxiv.org/abs/1901.03556)
- [A Stronger Calculus of Intervention for Max-Linear Bayesian Networks](https://proceedings.mlr.press/v337/sierau26a.html)
- [Amortized Active Causal Induction with Deep Reinforcement Learning](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4e2c6423d724370b36c3a7612f25b78c-Abstract-Conference.html)
- [Linear Partial Monitoring](https://www.jmlr.org/papers/volume24/22-1248/22-1248.pdf)
- [Off-policy Evaluation Beyond Overlap](https://proceedings.mlr.press/v235/khan24b.html)
- [Tropical Group Testing](https://arxiv.org/abs/2201.05440)
- [Active Model Discrimination for Piecewise Affine Inclusion Systems](https://www.sciencedirect.com/science/article/pii/S2405896323005906)
- [ABCD-Strategy](https://proceedings.mlr.press/v89/agrawal19b.html)

These leads do not establish novelty. Assess existing theorems and assumptions before assigning priority.
