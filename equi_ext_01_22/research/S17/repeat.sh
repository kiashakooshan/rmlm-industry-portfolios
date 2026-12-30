set -eu
export OUTPUT=rerun
python generate.py 0
python experiment.py choose
python generate.py 1
python experiment.py score
python analyze.py rerun >rerun/summary.txt
for name in bounds capacity interaction paired_first; do
 python "$name.py" >"rerun/$name.txt"
done
python verify.py rerun >rerun/verify.txt
diff -qr results rerun -x 'cache*'
