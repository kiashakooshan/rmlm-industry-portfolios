# EQUI-EXT V6.7 — development stress audit

## Completed
Verified all seven SHA-256 entries in the supplied V6.6 directory. Read the source and replayed its 72 training and 120 evaluation roots with fixed LR and added ablations. All 120 LR-pair and LR-context AP values exactly match archived CSV at its stored precision. CTS differs by up to 7.87e-5 per graph (possibly floating-point/tie effects, not established); its rounded mean is unchanged. HGB was not replayed here. Features are computed from X only in inspected source; no node IDs or labels are arguments. A within-root shuffled-label training control performs near/below prevalence. This is evidence against simple leakage, not proof of absence of all leakage. Historical 120 roots are already consumed.

Added 72 independently generated diversified small training roots and 48 fresh development evaluation roots (six scenarios, eight roots each, four per mechanism). All fresh seeds use namespace 67192026, roles 0 (train) / 1 (evaluation), distinct scenario, replicate, mechanism and stream identifiers. The prior integer lockboxes 40000–42499 were not generated or inspected by this script. No validation tuning, calibration, GNN, decoder, external comparator or real-data analysis. Independent dynamic-programming truth checks agree with the closure-based truth on all 60 new max-linear roots (36 train, 24 evaluation). This verifies two implementations of the observed structural target, not causal identifiability under latent factors. All scenarios use positive innovations, and the max-linear path target excludes hidden nodes. Eight coupled column permutations passed both feature and LR score checks (max errors 1.11e-15 and 7.22e-16). This is not full decoded-DAG equivariance.

## Results (mean graph-level directed tie-aware AP)
| Method | Historical replay (120) | Fresh stress (48) |
|---|---:|---:|
| CTS | .8607 | .6266 |
| LR pair | .8876 | .6767 |
| LR pair + node summaries | .9222 | .7335 |
| LR pair + third-node context | .9728 | .8021 |
| LR full context | .9753 | .8075 |
| LR shuffled control | .0130 | .0174 |
| LR diversified training, full | not run | .8151 |
| LR diversified training, pair | not run | .6511 |

Historical full vs pair: +.08773 [.07774,.09782]. Fresh full vs pair: +.13083 [.10719,.15426]; path vs pair: +.12542 [.10227,.14930]; path vs node: +.06860 [.05919,.07793]; full vs path: +.00542 [.00222,.00889]. Diversified full vs old full: +.00763 [.00260,.01251], but uses twice the training roots and is not an isolated diversity effect. Diversified full vs CTS: +.1886 [.1552,.2223]. These graph-bootstrap intervals condition on fitted models, do not include training variability, and pool a deliberately heterogeneous set of stress scenarios equally. No final-test claim.

The most difficult mixed scenario (d=100,n=300, heterogeneous Frechet tail indices/scales, weak weights, more edges, hub bias and additive latent shocks) gives CTS .3203 and diversified full .4701. In weak-only scenario CTS .8397 vs diversified full .8548. The individual cells are small (8 roots), and changes cannot be attributed to any one component in the combined scenario. All positive mechanisms, no general confounding identification claim. Low label-shuffled AP (.0174 vs prevalence .0227 fresh) is a negative control, not a proof. Historical replay prevalence .0187.

## Interpretation and next gates
The value appears primarily in third-node context, not model complexity. The near-ceiling historical result does not generalize uniformly to harder simulations. Keep LR as primary transparent baseline. Before enlarging architecture, test alternative causal mechanisms and graph-level calibration with separate validation/selection/calibration roots; compare official methods on matched native targets and replay Danube on raw data. Do not open final lockboxes. Need official external implementations and raw river data; do not call CTS a novel estimator or path score a structural coefficient. No new proof of causality.

## Replay
Python 3.13.5; numpy 2.3.5, scipy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0. Run `python audit.py` then `python paired.py`. `audit.py` overwrites only its local per_graph, summary and checks CSVs. `paired.py` writes paired_ablation.csv. Keep archive copy of results before replay. The original V6.6 source is unchanged, copied as v66_original.py. All runs in this package are development, not final.
