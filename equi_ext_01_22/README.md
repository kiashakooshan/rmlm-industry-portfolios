# EQUI-EXT | Read-only research snapshot, sessions 01–22

This directory contains the project documents, source code and selected saved evidence. The repository's existing entry points remain unchanged. Earlier plans and replay instructions record past work. They do not authorize new training or evaluation.

## Start here

1. Read the [17 December proposal](docs/01_Send_First/EQUI_EXT_Final_Proposal.pdf) and [original article](docs/01_Send_First/2504.00523v2.pdf). The [executive summary](docs/03_History/01_Proposal/EQUI_EXT_Executive_Summary.pdf) is a shorter entry point.
2. Compare the [S22 design draft](guide/S22_Design_FA.md) with the [professors’ and reviewers’ feedback](docs/01_Send_First/FEEDBACK_FA.md). Read the [scientific brief](guide/SCIENTIFIC_BRIEF.md) and [session index](guide/00_SESSIONS_FA.md). Sessions 10–12 are summarized retrospectively.
3. Consult the [evidence packet](docs/02_Evidence), [past proposals and talks](docs/03_History) and the [code review guide](guide/CODE_REVIEW.md). The pre-code prompt in the archived document packet describes a previous stage. Once the owner shares this branch for review, the code is available here.
4. Links within earlier reports may refer to a separate private handoff. For code, use the paths below.

## Question and status

Under a fixed global budget of 5d unordered candidate pairs and a common Max-Plus search, does supervised pair ranking improve directed minimum-DAG F1 over signed log-Pareto partial correlation? See [proposal source](proposal/proposal.tex), [research history](guide/00_SESSIONS_FA.md) and [proposed revision](guide/S22_Design_FA.md). The December 17 proposal is the baseline. The later design is a draft.

## Reading path for the next researcher

| Evidence | Primary files |
|---|---|
| Baseline features, historical model training and search | [pilot](history/baseline/source/pilot.py), [decoder](history/baseline/source/decoder.py), [audit](history/baseline/source/run_decoder_audit.py), [reference port](history/baseline/reference/v63_reference.py) |
| S02 ambiguity, S05–09 interventions, S10–12 reconstructed notes | [S02](research/S02), [early scripts](research/S01-14/archive/S01-09/checks), [history](research/S01-14/history_FA.md) |
| S13–18 observational diagnostics | [fixed-state audit](research/S01-14/checks/audit.py), [S15](research/S15), [S16](research/S16), [S17](research/S17), [S18](research/S18) |
| S19 features and model comparison | [local plan](research/S19/pilot_plan.md), [features](research/S19/prepare.py), [models](research/S19/study.py), [core](research/S19/core.py), [stored contrasts](research/S19/results/pilot/paired.csv) |
| S20 simultaneous coverage alarm | [draft proof](research/S20/theory.md), [checks](research/S20/checks.py), [recorded toy results](research/S20/results/motif.csv) |
| S21 ceiling | [audit](research/S21/checks.py), [interpretation](research/S21/README_FA.md) |
| S22 post hoc paired differences | [calculation](research/S22/check.py), [data](research/S19/results/pilot/graphs.csv), [saved output](research/S22/check_output.txt), [light-tail example](research/S22/Light_tail_note.md) |

Use the **pilot** subdirectory for S19's 128 consumed pilot graphs. The other S19 results concern 96 training graphs. Both rerankers know about the provisional graph. The incremental six features improve mean mask recall by 0.683 percentage points but improve directed F1 by 0.030 pp with an interval spanning zero. The continuation criterion failed. Among 68 cases with higher coverage, F1 improved in 14, tied in 47 and fell in seven. This subgroup was identified after inspection. The statistical alarm never supplied training labels. Preserve negative findings.

## Small read-only verification

From this directory use Python 3.10+ without optimization.

    python verify_snapshot.py
    python research/S22/check.py research/S19/results/pilot/graphs.csv

No other scripts need to be run. The two commands use standard Python and saved tables. Do not run automatic benchmark, training or archive scripts. No tuning on the consumed panels, protected 144/24 graphs, Final Lockbox access, frozen-model changes or external writes. Avoid interpreting archived instructions as active requests.

## Scope of the snapshot

This is a research reading copy with selected saved outputs. It is not a full benchmark distribution. The owner holds EQUI_EXT_Handoff_01_22_Full.zip privately. The directory research/ maps to its 02_Research/, including the expanded S02 from the older inner ZIP. S22 maps to 03_Design/. The proposal directory is the December 17 LaTeX source. The draft is separate. history/ contains selected earlier group scripts and reports extracted from prior analysis and reproducibility archives. Archived test filenames are prefixed with archived_ to prevent accidental default pytest discovery. See [file digest inventory](FILES.tsv).

Raw benchmark matrices, model binaries, large row-level exports, original caches and third-party distribution bundles are omitted. The original article and presentation PDFs are included under docs/. The original article is by Klüppelberg and Krali and retains its own terms. See [arXiv 2504.00523v2](https://arxiv.org/abs/2504.00523v2). Old replay instructions require their original full directory structures, including model binaries. The archived training/decoder code is for inspection. Historical source comments may use different orientations or targets. Use the proposal's source-row convention and inspect each adapter. This is unpublished research. Keep the snapshot private unless publication rights and permission have been established.
