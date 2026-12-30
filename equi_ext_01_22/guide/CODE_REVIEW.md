# EQUI-EXT | Read-only review after code delivery

Record the branch and exact commit reviewed. Start with the [snapshot overview](../README.md). State which results you actually checked. Keep separate what was reported, what you independently calculated from saved tables, and what would require rerunning experiments.

## Three questions

1. Does the [December proposal](../proposal/proposal.tex) match the historical [screening and decoder code](../history/baseline/source) and [equal-budget analyses](../history/exact_budget)? Check the target, child-row versus source-row orientation, ties, pair budget, input transformations and failure policy. Older studies can legitimately have different protocols.
2. Read the [S19 local plan](../research/S19/pilot_plan.md), [feature calculations](../research/S19/prepare.py), [models](../research/S19/study.py) and [paired results](../research/S19/results/pilot/paired.csv). Which comparison isolates the additional features? Compare the [S22 analysis](../research/S22/check.py) with the [saved graph rows](../research/S19/results/pilot/graphs.csv). Equal F1 values need not imply identical graphs.
3. Compare the [alarm assumptions](../research/S20/theory.md) with the [ceiling calculations](../research/S21/checks.py). Did the alarm actually feed into training? Distinguish an error guarantee under assumptions from power and utility.

Report the finding most likely to change the proposal. Give file paths and line references. Explain any change in your recommendation after inspecting the source. Keep all work read-only. Do not access protected studies, retrain models or execute historical experiment scripts.
