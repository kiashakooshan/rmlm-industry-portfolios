# V6.3 coding-agent handoff

**11 December 2026. Decision: adopt the validated reference oracle; do not promote the research candidates or retrain learning models.**

Read REFERENCE_REPAIR_REPORT.md first. This file gives exact commands, the intended interfaces, and the boundaries of what is justified by the evidence. All commands below are local. None pushes a branch or accesses a reserved graph root.

## 1. Decision and evidence to preserve

| Item | Status | Operational consequence |
|---|---|---|
| R-compatible sequential Python reference | PASS on the supplied 49 cases and recorded platform | Use as the source-fidelity oracle; keep its reference failures explicit |
| Canonical-observation R-safe | Label stability PASS; accuracy promotion FAIL | Keep experimental; do not switch feature generation to it |
| Canonical-observation group-cut-safe | Label stability PASS; accuracy promotion FAIL | Keep experimental; do not switch feature generation to it |
| Historical Fast-Phi | Reproduced; label stability FAIL | Preserve as a separately named approximate baseline |
| Existing learner results | Previously consumed development evidence | Preserve their values and attribution; this repair does not rerun or certify them |
| Missing-uncertainty motif guard | PASS for 12 deterministic tests | Available as an additive availability guard; no new efficacy claim |

The final reference matches 49 case contracts, consisting of 43 successful graph outputs and six matching failures. It does not claim that 49 useful graphs were returned. There are 869 reference comparisons, 11,499 scalar/radial comparisons, 31 population tests and 14 threshold-boundary tests. These assertions are not independent datasets.

Both safe research variants pass all 80 coupled graph-run checks and all 28 hand pairs each. The accuracy gate still fails: even assigning the failed authentic-R case its best possible value for the candidate leaves the completed mean F1 difference at most −0.02077275 for canonical-safe and −0.06253369 for group-cut-safe. The frozen required mean is at least −0.01. No R failure F1 has been imputed.

## 2. Package layout

The complete RMLM_V63_Reference_Repair.zip contains the following material:

| Path | Purpose |
|---|---|
| REFERENCE_REPAIR_REPORT.md | Scientific verdict, attribution and numerical diagnosis |
| CODING_AGENT_HANDOFF.md | This operational handoff |
| COMPONENT_ABLATION.csv | All 20 roots × 17 rows: 16 fixed Python configurations plus authentic R |
| PERMUTATION_CHECKS.csv | All 400 final coupled comparisons, with stage and discrete outcomes |
| V63_REFERENCE_REPAIR.patch | Additive four-file patch; no historical file changes |
| R_REFERENCE_FIXTURES.zip | Standalone validated reference archive; no R/network/checkout needed for Python replay |
| protocol/ | Frozen protocol, fixed variants, development recipes and consumption ledger |
| evidence/results/ | Final summaries, cached coefficient outputs, journals and execution receipts |
| evidence/debug/ | Earlier numerical/debug summaries and source versions, explicitly superseded |
| evidence/supplemental_R_permutation/ | Two authentic R calls that demonstrate label dependence |
| evidence/provenance/ | Hashes, local branch identities, preservation check and execution ledger |
| evidence/motif_guard/ | Secondary review and original test log |
| code/ | The four additive source/test files represented by the patch |
| replay/repair/ | Original component/permutation harnesses and the final reference module |
| replay/repo/python/ | Minimal legacy source fixtures and a clearly marked pure-function loader |
| replay/legacy_sources/ | Unchanged legacy files used as source evidence |
| replay/fixtures/inputs/ | The 20 existing development NPZ inputs with truth, fixed row draws and permutations |
| verify_package.py | Check every manifest entry without executing any estimator |

The replay source folder is not a full project checkout. It contains unchanged Fast-Phi and V6.2 source files. A small, explicitly labeled loader extracts only the archived pure margin_matrix definition from the unchanged v5_bench.py, avoiding imports of unrelated simulations, plotting and learners. The component and permutation harnesses themselves remain byte-identical to their final audited versions. The support manifest records this packaging choice.

The master package keeps accepted evidence under evidence/. Optional replay outputs go under replay/results/. The standalone reference ZIP has its own complete manifests and validation records.

## 3. Environment and package integrity

The executed Python environment was Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, and scikit-learn 1.8.0. Reference-only replay does not require scikit-learn; component and permutation replay does. The environment also had R 4.5.0 and matrixStats 1.5.0 for authentic execution. No R binary or dependency installer is bundled.

Dependencies must already be installed in an offline environment. The validators do not download packages. A different platform must run the fixtures before claiming equivalence: scalar libm and reduction details can affect discrete choices near zero-width generation boundaries.

After extracting the master ZIP, change into its root and run:

~~~bash
python verify_package.py
~~~

This checks the archived content and confirms the required source and protocol hashes. It performs no estimator fit.

Critical identities:

| Item | Identity |
|---|---|
| Project historical base | cc9af8530ec2228783f56c8d869d9d4aedb99d41 |
| Author source commit | 71cdee6196126be2a1244504aec0a35756d383b2 |
| Official R functions SHA-256 | 34dd8a01a5d838e46a07d148b4c8b31d926fb58469219c271c8ff24ee803ec83 |
| Final Python reference SHA-256 | 1786de3de2a496d9c320136fb12be3855e001d7968f665969d65d227594a319f |
| Frozen protocol SHA-256 | f26f25a4e6a7b40bc97a08283f6d35585f386d8c1849aff25618e79b7cc5b6de |
| Standalone reference ZIP SHA-256 | 4ac244563098c3deb88ccc46c13d7d817f67228dc35f50c8501c830cdadf511d |

## 4. First action: run the standalone offline reference validation

From the master package root:

~~~bash
python -m zipfile -e R_REFERENCE_FIXTURES.zip reference_fixtures
python reference_fixtures/code/offline_validate.py --output reference_replay
~~~

Use a fresh output directory. This single command checks the reference ZIP's contents and runs all four validation suites. Expected results are:

- 49 case contracts, including six matching error cases; 869/869 reference checks.
- 11,499/11,499 scalar/angular/radial checks, including exact tail-index membership.
- 31/31 population checks, including the deliberately invalid-group counterexample.
- 14/14 threshold-boundary and safety checks.
- 49 new Python pipeline attempts, zero new R executions.

The command was already verified after extraction to another directory and execution from a different working directory. Repeating it on the coding agent's machine is a platform validation, not a new scientific experiment.

Individual suite commands, run from the extracted reference_fixtures directory, are:

~~~bash
python code/compare_reference_fixtures.py . --out ../reference_replay_individual/reference
python code/test_v63_scalar_stages.py --fixtures . --module code/v63_reference.py --output ../reference_replay_individual/scalars
python code/test_v63_population.py --fixtures . --module code/v63_reference.py --output ../reference_replay_individual/population
python code/test_v63_threshold_boundaries.py --fixtures . --module code/v63_reference.py --expected threshold_expected_R --output ../reference_replay_individual/thresholds
~~~

Use the raw input referenced by inputs/cases.csv. The expected F.csv files are rounded stage outputs, not interchangeable substitute inputs for an inferred-order rerun. Respect already_frechet and known-group metadata.

## 5. Apply the minimal repair in a separate local branch

The tested patch adds exactly four files:

- python/v63_reference.py
- python/test_v63_reference_fixtures.py
- python/v63_motif_guard.py
- python/test_v63_motif_guard.py

It does not change Fast-Phi, v62_phi.py, v62_motifs.py, trained models, old CSVs or proposals.

The audited local work used the historical base plus the three supplied overlays in chronological order. The recorded local overlay-import commit is 76ebfb9ad9ad1c294458ed4c3d1c40d1120dc48b; the local repair commit is 3b0180bf2dd5ce32963c510ed6bc66e1e117daa1. These are local provenance, not remote branch promises. The supplied V6.1/V6.2 unpublished short hashes remain reported identities.

On an existing local checkout with the supplied overlays, choose unused local branch/worktree names:

~~~bash
git worktree add ../rmlm-v63-reference-repair -b v63-reference-repair-local HEAD
cd ../rmlm-v63-reference-repair
git apply --check /absolute/path/to/package/V63_REFERENCE_REPAIR.patch
git apply /absolute/path/to/package/V63_REFERENCE_REPAIR.patch
python python/test_v63_reference_fixtures.py /absolute/path/to/reference_fixtures --out /absolute/path/to/new_patch_replay
python python/test_v63_motif_guard.py --legacy python/v62_motifs.py
~~~

The patch was independently applied to a fresh directory, and the four resulting files matched the reviewed source bytes. Do not apply it a second time if those files already exist. Inspect and compare their hashes instead. No push is part of this handoff.

Without any checkout, the motif test can run directly from the master archive:

~~~bash
python code/test_v63_motif_guard.py --legacy replay/legacy_sources/v62_motifs.py
~~~

Expected result: 12 deterministic tests pass. The test extracts only three pure legacy definitions by AST; it never runs the legacy simulator or motif pilot.

## 6. Interfaces and semantic contracts

The matrix convention is child row, source column: A[i,j] is innovation j's influence on variable i. Edge tuples are source first: (j,i). Generations are source-first blocks; internal sink-order bookkeeping is separately returned.

With the module on the Python path:

~~~python
from v63_reference import reference_pipeline, research_pipeline

reference = reference_pipeline(
    X, a=1.3, eps=0.1, k1=251, k2=91, delta=0.1
)

experimental_sequential = research_pipeline(
    X, a=1.3, eps=0.1, k1=251, k2=91, delta=0.1,
    coefficient_mode="sequential"
)

experimental_groupcut = research_pipeline(
    X, a=1.3, eps=0.1, k1=251, k2=91, delta=0.1,
    coefficient_mode="groupcut"
)
~~~

The explicit 251/91 tail counts are the actual V6.2 development diagnosis counts. The paper's historical financial application uses 250/92. Do not silently substitute one setting for the other or rely on function defaults.

The faithful reference returns transform, order/generations, signed and clipped squared coefficients, normalized coefficients and graph diagnostics. It intentionally retains source behavior, including possible negative intermediate estimates and an exception when a zero row makes normalization/thresholding undefined. It is not a universally total function that always returns a graph. Catch and record failures; do not turn an exception into an empty predicted graph.

The research wrappers add canonical observed-column ordering, tiny-diagonal guards and explicit abstention. Read abstention_mask and the uncertainty/status fields before interpreting scores. A zero exported row can be a sentinel for an unresolved estimate, not evidence that the variable has no parents. Coefficient AP before abstention and margin AP with abstentions ranked last are separately named metrics.

Canonical keys use the sequence of observed rank values. Column relabeling is handled; observation-row permutation invariance is not generally guaranteed. Duplicate-orbit averaging does not prove that the exported matrix remains a closed max-linear coefficient matrix. Same-generation membership supplies no causal total order.

The motif wrapper only fixes availability handling. It does not calibrate the original uncertainty inequality or estimate structural edge weights. Its optional full-path diagnostic requires explicit structural weights and refuses missing weights or cycles.

## 7. Optional exact component and permutation replay

The accepted CSVs and cached outputs are already supplied. A replay is useful to reproduce them on another machine; it is not required to invent another search or train a model.

First populate the replay fixture directory from the standalone archive:

~~~bash
python -m zipfile -e R_REFERENCE_FIXTURES.zip replay/fixtures
~~~

The twenty NPZ inputs already in replay/fixtures/inputs contain the same observed X, graph truth, row draws and permutations used in the audit. Extraction adds the raw CSV fixtures and expected R outputs. No generator is needed. The missing original V6.2 feature-pack hashes remain a provenance limitation; these regenerated inputs are fixed and hashed for the current audit.

Run the frozen component plan with a fresh replay/results directory:

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python replay/repair/run_component_ablation.py --workers 2
~~~

The command evaluates 16 predefined configurations on the same 20 roots: 320 Python attempts and 20 reads of stored authentic R results. It writes replay/results/COMPONENT_ABLATION.csv, COMPONENT_SUMMARY.csv, per-attempt journals and new caches. Four Python configuration/root combinations fail; their graph metrics remain missing. The final rank-only isolate preserves historical floating arithmetic; it should exactly reproduce Fast-Phi on these no-tie raw inputs.

Do not rerun that command into a populated replay/results directory if the prior replay needs preservation. Extract another copy of the master package or archive the previous replay directory first. The accepted evidence/results directory is separate.

To replay the five core estimators' coupled permutations, using the supplied accepted caches:

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python replay/repair/run_permutation_checks.py --workers 2 --estimators historical_fast v62_candidate reference_python canonical_safe groupcut_safe --output-tag validation_repeat_01 --expected-source-sha 1786de3de2a496d9c320136fb12be3855e001d7968f665969d65d227594a319f --cache-dir evidence/results/component_arrays_verified
~~~

Choose a fresh output tag. The script refuses an existing output directory and checks the final source hash. It uses exactly the archived full sample and three moving-block samples per root, with the same column permutation in each original/permuted pair. Expected final table: 400 rows; full-pass counts Fast 0, V6.2 80, reference 67, canonical-safe 80, group-cut-safe 80. The faithful reference's one both-failed pair is not an invariance pass.

The replay's actual cache-hit count or elapsed time can differ from the original concurrent execution. Its receipt records what was actually called; do not copy the audit's fit count into a new receipt. The final audit table combines 160 unchanged baseline rows with 240 rows rerun after the arithmetic correction, and records that lineage explicitly.

Optional authentic-R recreation is documented inside R_REFERENCE_FIXTURES.zip. It requires an already available R/matrixStats installation. It is unnecessary for offline comparison and is not part of the commands above.

## 8. Required limits and next research step

The following limitations remain active:

1. All twenty development graphs have already been examined. The five clean cases and fifteen contaminated cases cannot establish a fresh out-of-sample or financial-causal claim.
2. The authentic R implementation itself is label-dependent in finite samples. The supplemental two-call R counterexample replaces 12→3 with 6→3 after undoing relabeling. Both fits have 84 edges and the same generation sets.
3. The R failure on root 10004 makes its exact all-twenty mean and interval undefined. The robust bound proves promotion failure without supplying that score.
4. The small financial fixture is from the pinned repository's CRSP 202608 data over the paper dates. It is neither the latest data nor an exact Figure 4 reproduction.
5. The global-radius diagnostic variants have not passed a full promotion gate. Higher F1 in this development analysis is not sufficient for adoption.
6. Population-correct group cuts do not imply finite-sample equivalence to sequential R. Keep their tests separate.
7. No learner, GNN or large motif search was run or authorized by this repair.

**Recommended next research question:** under a fixed validated ordering stage, can a coherent common angular sample produce stable coefficient estimates while retaining acceptable accuracy, positive-diagonal behavior and a declared abstention cost? Write a bounded development protocol before evaluating a new candidate. The existing controls motivate that question; they do not answer it generally.

Until that question has an acceptable answer, use the faithful port for source checking and retain historical Fast-Phi only with its named limitations. Preserve the earlier MLP and motif results as development evidence. Do not automatically regenerate their features or replace their tables.

Final, OOD and final-motif ranges 40000–40999, 41000–41999 and 42000–42499 remain untouched. Recheck the additive consumption ledger before any separately authorized future design. No remote mutation, proposal rewrite or new architecture follows from this handoff.

