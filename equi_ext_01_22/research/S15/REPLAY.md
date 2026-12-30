# Reproduction
Use Python 3.12.16 on Linux with requirements.txt installed. From the extracted root, run

    sha256sum -c SHA256SUMS
    python run.py rerun
    python verify.py rerun
    python summarize.py rerun > rerun/summary.txt
    diff -qr results rerun

The optional extract.py takes as its argument the original EQUI_EXT_Final_Reproducibility.zip (not needed for replay). The checked subset includes unchanged function bodies in src/original.py and the historical model archive. Serialized Python objects can run code. Only load a trusted copy. run.py pins the model hash. The input archive hash is pinned in extract.py. Full arrays are reconstructed deterministically. ledger.csv stores input and target digests. verify.py regenerates inputs and checks targets via a different maximum-path identity, then checks row metrics. Small last-digit changes are possible on another machine. results/contrasts.csv uses percentage points. Other CSV metrics are fractions. In results/balanced.csv the first two columns of estimated rates use only graphs with at least one mixed child. Coverage denotes any added edge, not answer probability. Half is a complete re-search and can delete and reverse edges. The local plan hash before outcome inspection was f2d0fd67f8b0d9e35f477db5d8f3f077f1d908d1cae391c8fb5e12acd7e778b2. This is not a preregistration. The original comparisons in sessions 13–14 cannot be pooled with this new pilot.
