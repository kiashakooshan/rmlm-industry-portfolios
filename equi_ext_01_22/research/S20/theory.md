# Session 20 | Technical note for independent scrutiny

This is a research draft, not a priority claim. Statements below are derivations for this project. The references file distinguishes older results from proposed arguments. The calculations concern positive raw observations and the minimum max-linear DAG.

## 1. Setup and uniform finite-sample guarantee

Fix a finite DAG with d ≥ 2. At row t let X_tj = max(Z_tj, max over i in S_j of c_ij X_ti), with positive innovations, unit self coefficients and positive edge weights. S_j is the parent set in the minimum representation. Write b_ij for the maximum path product from i to j, b_ii = 1 and zero for unreachable ordered pairs. Thus X_tj = max_h b_hj Z_th. For i in S_j, c_ij=b_ij > max over k outside {i,j} of b_ik b_kj. This characterization is established in Gissibl & Klüppelberg, Theorems 5.3–5.4. Use this same orientation throughout. All vertices are observed.

Assume recorded Y satisfies X_ti / ρ ≤ Y_ti ≤ ρ X_ti pointwise for a known deterministic ρ ≥ 1. No independence of recording errors is needed. This is a measurement bound on node values after structural propagation. It is not a bound on recursively propagated errors. Exact data have ρ=1.

For every i distinct from j, use u_ij = min_t Y_tj/Y_ti. For every set P excluding j, define

    B_tj(P) = max_{i in P} u_ij Y_ti,     B_tj(empty) = 0
    R_tj(P) = (Y_tj/ρ) 1{Y_tj > ρ^4 B_tj(P)}.

**Lemma.** On each data array, simultaneously for every t,j and P containing S_j, R_tj(P) ≤ Z_tj. Also R_tj(P) is nonincreasing under enlargement of P.

**Proof.** For i in S_j, u_ij ≥ c_ij/ρ² and u_ij Y_ti ≥ c_ij X_ti/ρ³. If a parent realizes the maximum defining X_tj, then ρ^4 B_tj(P) ≥ ρ X_tj ≥ Y_tj. A positive residual is possible under coverage only when the innovation realizes X_tj. Then Y_tj/ρ ≤ Z_tj. Additional candidates can only increase B. This includes arbitrary nonparents, descendants and candidates selected using the same sample. No probabilistic selection step enters this inequality.

**Known tail law.** Let q_j be a fixed threshold and p_j a known upper bound on Pr(Z_tj>q_j). For independent identically distributed rows, take the smallest integer c_j with Pr(Bin(n,p_j) ≥ c_j) ≤ α/d, allowing n+1. Reject coverage of P at j if N_j(P)=sum_t 1{R_tj(P)>q_j} ≥ c_j. For ρ=1, q_j=4 and standard Pareto(1) this is the earlier count test. No independence across nodes is needed here.

**Simultaneous statement.** The event that any j and any P containing S_j is rejected is contained in the union over j of the d events that the latent count for j reaches c_j. Hence the probability of at least one such error is at most α. The index over P is free because of a common dominating random variable for each target, even under adaptive queries, multiple screening methods and repeated revisions on the same fixed data. The correction suggested in Session 19 for two lists with the very same rule was unnecessarily conservative. No conditional guarantee given the selected P follows. A new threshold chosen from outcomes, multiple calibration rules, new sample sizes, or repeated datasets need their own justification. Budget splitting is still needed if one uses rejection by either of two distinct tests without joint calibration.

## 2. Unknown common innovation distribution

Now require the Z_tj to be iid over both t and j from an arbitrary continuous positive common distribution F. Comparable scales and known unit self coefficients matter. Set W_tk = ρY_tk, k distinct from j. With empirical CDFs define

    D_jk(P) = sup_x [Fhat_Wk(x) - Fhat_Rj(P)(x)].

Under coverage, simultaneously D_jk(P) ≤ sup_x [Fhat_Zk(x) - Fhat_Zj(x)] by coordinatewise ordering. The RHS has the ordinary one-sided two-sample KS null distribution. The observed samples can be dependent and contain ties. Independence and continuity are used for the latent reference only. Compute the maximum at CDF steps, resolving equal values in the conservative order R then W in a running W-minus-R count.

For samples of equal size n, the null tail at h/n, 1 ≤ h ≤ n, equals C(2n,n-h)/C(2n,n). Indeed, ordering the two independent continuous samples produces equally likely balanced label walks. Reflecting the suffix after the first visit to h maps balanced walks reaching h bijectively to walks ending at 2h. Use h=n+1 if no critical value exists. Reject if some k≠j gives n D_jk(P) ≥ h, with the tail at h at most α/[d(d−1)]. The union bound is over ordered reference pairs, with no factor for P. A single fixed reference per j permits α/d, but an arbitrary reference may be poor for power. Using all k allows an unknown root to serve as a reference. There is no assumption that the X columns have equal distributions. No general validity claim is made for estimated marginal transformations or dependent time series.

## 3. Logic of alarms

Fix one simultaneously valid test. Define U_j=V minus {j}. Every rejected list P implies, on the joint coverage event,

    OR_{i in U_j minus P} (i belongs to S_j).

In particular, rejecting U_j minus {i} certifies i→j with familywise error at most α across all such reported edges. More generally, rejection after adding a proposed repair to P still excludes completion by that repair alone. When the complement is empty the clause is unsatisfiable and signals a discrepancy, not an edge. Failure to reject never certifies completion. The joint event includes every data-dependent subset of the reported clauses.

For the known law, let H_tj={i≠j: ρ^4 u_ij Y_ti ≥ Y_tj} on rows with Y_tj/ρ>q_j. The count equals the number of these sets not hit by P. On the joint event S_j leaves at most c_j−1 such rows unhit. Thus the minimum number of additional indices needed to hit all but c_j−1 of the rows left unhit by P gives a simultaneous lower bound on |S_j minus P|. Infeasibility should be flagged as model or calibration conflict. This is an elementary partial set-cover reduction, not a new covering algorithm. For any proposed edges A_j, a simultaneous lower bound on the number of correct selections is the minimum of |S intersect A_j| over nonrejected sets S. This inferential logic has precedents in invariant causal prediction and simultaneous true-discovery bounds. The contribution under review is the particular domination and calibration for these max-linear observations.

## 4. Draft pointwise power argument for the KS rule

Assume exact arithmetic, ρ=1, fixed finite graph and coefficients, independent common positive continuous innovations with regularly varying upper tail of index −β, β>0. The mathematical statistic uses strict inequalities with no fixed machine tolerance. For an essential h→j test the largest list P=V minus {h,j}. Let c=b_hj>0 and let r be any root other than j, which exists because j is not a root. Then X_r=Z_r.

First u_ij tends almost surely to b_ij for every pair. The lower bound follows from path concatenation. For b_ij>0 there is positive probability that Z_i is large and every other innovation is bounded so that X_i=Z_i and X_j=b_ij Z_i. For b_ij=0 the same event with Z_i arbitrarily large makes X_j/X_i arbitrarily small. Sample minima converge to these infima. Related minimum-ratio and atom arguments are classical, see Gissibl et al.

For s in {h,j}, put c_s=b_sj (so c_j here is 1, unrelated to the count cutoff). For every i in P, b_si b_ij < c_s. For s=h this is essentiality and for s=j it follows by acyclicity. Since the graph is finite, one can choose fixed δ,ε>0 small enough that, with M=max b_ki,

    (b_ij+δ) max(b_si, M ε) < c_s   for all i in P, s in {h,j}.

For all sufficiently large n almost surely u_ij≤b_ij+δ. For fixed x sufficiently large set E_s(x)={Z_s>x/c_s, max_{l≠s} Z_l≤ ε Z_s}, with ε<1. The events are disjoint. On them X_i≤max(b_si,M ε) Z_s and X_j≥c_s Z_s>x. Thus every such row is counted in R_j(P)>x once the sample ratios are close enough. The events E_s depend only on a single innovation row. This avoids applying an iid law of large numbers to the fitted residuals themselves.

By independence, Pr(E_s(x)) lies between F(ε x/c_s)^(d−1) times the survival probability at x/c_s and that survival probability itself. The sum of the two event probabilities divided by the survival at x tends to 1+c^β>1. Choose one fixed large x giving a positive gap. By the strong law on the two row events and on root exceedances, liminf D_jr(P)>0 almost surely. The KS threshold divided by n tends to zero for fixed α, also for α_n=n^−2 at n≥2 by the reflection formula (the tail at h is at most exp(−h²/(2n))). Hence every missing-parent list is eventually rejected by monotonicity and finiteness, almost surely. Fixed α controls false positives without asserting vanishing false positives. With summable α_n=n^−2, Borel–Cantelli also rules out infinitely many false positives. This yields eventual recovery of the minimum edge set by leave-one-out tests under these assumptions.

This is a proposed proof, not an independently reviewed theorem or a finite-n power bound. No uniformity over near-redundant edges, shrinking weights, increasing dimension, nonzero noise or marginal rank transforms. Consistency alone is already known under other assumptions. This argument should be reviewed for incremental value and compared to established estimators before any priority or practical claim.

## 5. Two counterexamples

**An arbitrarily small recording perturbation.** Let A,U,Z be iid standard Pareto(1), X=max(0.8A,Z), P={A}. Record all nodes with independent continuous multipliers in [1/ρ,ρ]. For fixed ρ>1 arbitrarily near one, the minimum of Y_j/Y_A is attained exactly once almost surely. If noise is ignored, the exact rule treats all other rows as unexplained. Pr(X>4)=0.4. For ρ near one the recorded exceedance probability remains above 0.25, so the naive count rejection probability tends to one as n increases. This refers to the strict theoretical rule. The tiny numerical tolerance in the code can change behavior if perturbations approach machine precision. With a valid bound ρ the lemma applies again. Overstating ρ can sacrifice power, understating it can void validity.

**An omitted weak parent.** For X=max(bA,aU,Z) with b=0.8, a in (0,1), P={A}, the true minimum ratio b is hit eventually almost surely. Let M=max(aU,Z). For t≥1,

    Pr(M>max(t,bA))=(1+a)/t − [2a+b(1+a)]/(2t²) + 2ab/(3t³).

Integrate the density of M times 1−b/x on [t,∞). At a=0.05,t=4 this equals 0.2335417, strictly below 0.25. Thus this fixed-threshold count test has power tending to zero even with an essential missing parent. At t=20 the same expression exceeds 0.05. This illustrates the KS power argument without selecting a new count threshold for the experiment.
