set -eu
export OUTPUT=rerun
python prepare.py
python study.py
python analyze.py rerun >rerun/summary.txt
python pilot.py
python analyze.py rerun/pilot >rerun/pilot/summary.txt
python stress.py rerun/pilot >rerun/pilot/stress.txt
python verify.py rerun >rerun/verify.txt
python audit.py rerun/pilot >rerun/pilot/posthoc.txt
diff -qr results rerun -x cache
