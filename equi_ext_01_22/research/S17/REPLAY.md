# Reproduce session 17
Use Python 3.12.16 on Linux with the pinned requirements, from inside the extracted S17 directory. Only run trusted code and serialized objects. The frozen joblib model is hash-pinned in core.py. Temporary pickle caches are generated locally and excluded from the archive. Run with assertions enabled in a clean folder.

    sha256sum -c SHA256SUMS
    python verify.py results
    bash repeat.sh

The final diff should be empty in the reference environment. Two separate runs agreed byte for byte on all published results. Last-digit differences are possible elsewhere. verify.py only requires NumPy and the saved CSVs. It reconstructs fit rows, additional independent rows conditional on the same weights, and minimum graphs with an alternative maximum-path test. It checks metric identities using stored counts and confirms attained bounds. It does not independently implement the entire search. Earlier graph hashes in prev15.csv and prev16.csv are used for disjointness. The training sample replicates S15 without using earlier test arrays.

Plan digest 226acba951be299d63724712ec7b198b341ae6f97d0a587b81416208b8995dfa
Training choices digest 4a2ce320677e22a5586c52e895b75eaf82a346d71f0c38c7038493d4fa931a0d
These are local records, without independent time stamps. This evaluation sample is now spent.

# Tables
Graphs use source by destination adjacency. base starts on fit observations, fitpen uses the S16 fit-sample penalty, allbase and allpen both rebuild the screening mask and search using all observations. All use the identical frozen screening HGB originally trained on generating labels. Logistic probes here are trained only on synthetic minimum labels. Original HGB and feature code come from S16.
Prefixes eq, fixed and op specify matched additions, cutoff 0.5 and thresholds chosen by training predictions out of fold. sg includes the original static inputs and scaled fit gain. in adds fit harm. net adds the independent normalized raw gain to sg. full adds independent harm to net. empty uses the base proxy instead of parental prediction only for that harm term. pure adds the positive excess over y to net. both adds in-sample harm to full.
graphs.csv and macro.csv store rates as fractions. For full restarts added and hits count new edges relative to base and omit removals. Do not equate them to net differences. contrasts.csv stores first method minus second. F1, precision, recall, mixed-child top and AUC are percentage points. fpd is false positives per node, all other count differences are in original units. Ranking is before thresholding. Net and harm are calculated using the same new rows. Those are review inputs rather than a second independent performance sample. Inference units are the held-out graphs.
bounds.py, capacity.py, interaction.py and paired_first.py are post hoc oracle or local diagnostics. The latter two compute raw loss reductions on the fit rows. These calculations are not an evaluation of a deployed two-step algorithm. Local pair rankings ignore legal feasibility of the second move, use the fixed candidate list and fixed envelope coefficients, and give ties half credit. paired_first.py averages over the first-edge pairs within destination, destinations within graph, and eligible graphs. Its bootstrap is descriptive over the 77 eligible graphs and does not stratify. It should not be pooled with the eight-cell primary contrast.
