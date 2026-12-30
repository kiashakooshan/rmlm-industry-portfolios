set -eu
export OUTPUT=rerun
python generate.py 0
python experiment.py
python generate.py 1
python score.py
python analyze.py rerun >rerun/summary.txt
python leverage.py rerun >rerun/leverage.txt
python errors.py >rerun/errors.txt
python verify.py rerun >rerun/verify.txt
python availability.py >rerun/availability.txt
diff -qr results rerun -x 'cache*'
