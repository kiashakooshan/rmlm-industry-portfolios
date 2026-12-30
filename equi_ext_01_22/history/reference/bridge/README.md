# EQUI-EXT | Final retrospective analysis
17 December 2026. All cases had been used previously. This package is self-contained for the new computation apart from the Python environment. The inner historical documents retain their original dates and limitations. Any earlier statement that R fixtures were missing is superseded by this replay.

## Identity and provenance
The supplied EQUI_EXT_Final_Closeout_Handoff.zip had SHA256 d21306e02cd3dd542defcaf4e6267ef3bd3b998cf021c2d882dc43f475ce5475. Its SHA256SUMS digest was ec9227c792754c04664558f37eea55119f08b31c3907b4e991d52f858236e508. All 95 listed members passed. The nested experimental and legacy manifests passed 142 and 40 entries. Included intact in inputs/ is that original ZIP, which contains the article, reference fixtures, provenance, HGB, prior research and all eight X/target pairs. The additional blind_scored.csv is the unchanged frozen_predictions_scored.csv from EQUI_EXT_Blind_Challenge_Evaluation(1).zip (archive SHA256 720c2eb5bcbb4d7b7523fd571da56a5d91708cbfa38ce89613deee116529bec7). Only historical scores were read from this latter source.

Read-only source check at https://github.com/MarioKrali/Causal-analysis-of-extreme-risk-in-a-network-of-industry-portfolios/tree/71cdee6196126be2a1244504aec0a35756d383b2 . See git.json, contents.json and commit.json. The inspected tree contains README.md and CJS_functions_code.R. Git blob 417f4deda89cada1f854a15e057231287e96a7e7 matches the supplied R source. Neither the inspection nor a bounded public search authenticated the authors' historical Eq. (32) driver. The portable fixture driver is for auditing. Python implementation in infer.py reconstructs the selection in §7.1 of arXiv:2504.00523v2, using the numerical grid of the paper and interpreting the printed 0.0.05 as 0.05. The original article PDF is under close/reference after unpacking.
- R function SHA256 34dd8a01a5d838e46a07d148b4c8b31d926fb58469219c271c8ff24ee803ec83
- V6.3 port SHA256 1786de3de2a496d9c320136fb12be3855e001d7968f665969d65d227594a319f
- HGB/LR artifact SHA256 a7abffb4363fa4aa973c9874c9734fcf626d406419848ba3d3942b0b8549d4d7
- SHA256 of prediction manifest before scoring 404ba73b337bf64b372ee10656d567bb8472d75660add3c0552af1492dbf0844. Local hashes capture file integrity. They are not third-party timestamps.

## Reproduce
Run from the extracted root in Linux with Bash and Python 3.12.16 (x86_64, glibc 2.41 here). Keep original directories intact. Joblib inputs require trust. Verify before loading. Use a clean virtual environment and ensure the listed pinned dependencies are available. Do not use python -O. Scripts use assertions.
```sh
sha256sum -c SHA256SUMS
python -m venv env
. env/bin/activate
python -m pip install -r bridge/requirements.txt
python bridge/unpack.py
(cd bridge && sha256sum -c prescore.sha256)
python -IB bridge/validate.py
python -IB bridge/score.py close/public_reference_pilot bridge/frozen rescore
python -IB fixtures/code/offline_validate.py --output fresh_replay
python -IB bridge/infer.py fixtures legacy close/public_reference_pilot new_frozen 6
python -IB bridge/score.py close/public_reference_pilot new_frozen new_analysis
python -IB bridge/compare.py new_frozen new_analysis
```
Each new run needs fresh output paths. The validator above checks the delivered tables and original fresh replay logs. The separately rerun offline suite supplies its own receipts. The 13-arm benchmark is not invoked. compare.py checks arrays, settings and metrics, omitting wall times and ZIP metadata. No simulation, retraining, generated seed or optimization on truth is involved. Original sample seeds remain in the supplied ledger. For just a fast verification, stop after rescore. The original 13-arm documentation is in final_repro and the previous historical evidence in legacy/evidence.

## Method, units and failures
PLAN.md and infer.py were locally hashed before scoring. Inference reads input files, IDs, dimensions and checksums only. The reference uses a single inferred order per input, 25 coefficient fits and four margins. Normalized directed SHD counts a reversal once. Double-empty costs zero. Fraction arithmetic avoids floating-point ties in the centroid criterion. Minimum settings are sorted by group base, r and delta. A failed candidate invalidates the grid. The old default and the financial optimum are not imposed. Reference coefficients have child rows. The returned edge tuples already use source then child. Exact HGB uses the pinned salt-zero rule and the shared gamma-one solver with no prior. Historical direct and conditional HGB scores come from stored DAGs, with the historical inclusive screening rule.

No pilot errors, invalid DAGs, grid losses from missing values or global ties occurred. infer.py preserves candidate errors and exceptions in JSON. score.py deliberately halts on incomplete runs to prevent reporting a successful subset as the full panel. The six expected errors in offline fixtures are documented in replay/reference/REFERENCE_EXECUTION_STATUS.csv. No R process was launched. Inference ran six worker processes with numerical thread limits of one. Timing covers each computational path after input read and model loading, including the DAG check. It excludes output serialization. Timing values are diagnostic only and should not be compared against other hardware or archived methods.

## Inspect
- replay.log and replay/ contain the new offline receipts. The original handoff's earlier replay remains separate.
- infer.log and frozen/ contain the tests, predictions, every grid array, local and global choices, tie lists, and per-input execution records. The retained grid contains no evaluation labels.
- score.py verifies the frozen outputs, recomputes every centroid via unordered dyad disagreements, recomputes the minimum target by maximum products in topological order and compares 176 archived DAGs against both targets. errors.csv contains absolute discrepancies. The maximum metric error was 1.11e-16, with exact SHD agreement.
- analysis/runs.csv identifies graph, replicate, tuning, count, timing and failure status. graphs.csv gives 32 method-by-graph rows. macro.csv averages graphs equally. A table note in the paper rounds totals to three decimals. Consult these files for full precision.
- validate.py and table_checks.log check empirical tables 4–13 and 18 plus planning Table 15. Tables 1–3 were checked against the historical dossier, primary article and pilot.py (12+5+6+3+18). Tables 14, 16 and 17 describe design, evidence status and scheduling. They were reviewed against the proposed grid, project reports and unexecuted status. These checks do not independently replicate historical model fitting, financial evaluation or the original author analysis.
