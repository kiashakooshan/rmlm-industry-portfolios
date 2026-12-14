"""v62_patch.py - installs the shared tie-aware metric into the V6.1 modules WITHOUT editing them (historical code stays as it was).
Replaces v61_learn.ap1 / skel_ap (used by model selection on validation graphs, evaluation, ablations, OOD, LOFO and the canonical variant, which all call these module-level names)."""
import numpy as np
import v61_learn as L
from v62_metrics import average_precision, skeleton_ap
def install():
    def ap1(s, y): return average_precision(s, y)
    def skel(M, T, d):
        Y = np.zeros((d, d), bool)
        for (j, i) in T: Y[j, i] = True
        return skeleton_ap(M, Y, "max")
    L.ap1 = ap1; L.skel_ap = skel; return L
