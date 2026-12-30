# Reproduction
Use Python 3.12.16 with NumPy 2.3.5 and SciPy 1.17.0 from the extracted S20 directory.

    sha256sum -c SHA256SUMS
    mkdir -p rerun
    python checks.py rerun >rerun/verification.txt
    diff -qr results rerun

The two runs here agreed byte for byte. Local plan SHA256 5a6eb4e6baaed3533ca0fa8cadfc7890634e0bd11e6a6f1644717d987b2fa3a9. This is a local design record without an independent timestamp. No trained models, financial data, evaluation files or past benchmark graphs are loaded. The three-node check is a numerical illustration, not an independent benchmark of graph recovery. The six-node arrays only check algebraic inequalities, not estimator performance. 17,280 subset configurations include 10,272 covered configurations. The KS reflection formula was checked against exhaustive balanced walks through n=9. Each simulated percentage measures the rate at the terminal node within a single cell, not graphwise FWER. Do not pool across conditions sharing draws. The exact decision rule uses strict inequalities. Code inflates the parent envelope by an additional relative 1e-12 guard, which is conservative for null flags. This guard need not be negligible for a nearly redundant edge.
