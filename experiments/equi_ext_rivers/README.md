# Replay
Requires the previous robust and external benchmark directories, plus separately downloaded qtree-main.zip extracted to qtree-main. Use the uploaded archive with commit comment 8462ffce028fd31270bf49fb4777e58a442f75d8. Only load the pickled datasets from a trusted copy of the authors' archive. No third-party source/data in this update. From this folder:

```bash
python run_rivers.py /path/to/qtree-main ../equi_ext_robust ../equi_ext_benchmark
python auto_rivers.py /path/to/qtree-main ../equi_ext_robust ../equi_ext_benchmark
# Optional accelerated variant (may take several minutes):
python fast_auto.py /path/to/qtree-main ../equi_ext_robust ../equi_ext_benchmark
```
The auto scripts write separate scratch directories; do not commit these or the pickled third-party datasets. Original auto-selection timed out, accelerated auto ran only partially in the original environment. See REPORT.md.
