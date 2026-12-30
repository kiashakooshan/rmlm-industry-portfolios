# Session 16 reproduction
Use Linux, Python 3.12.16 and the versions in requirements.txt. Start inside the extracted S16 directory with no existing rerun folder. The frozen joblib model and all local caches require trusted provenance. Only use caches you generated locally. No cache is distributed. Run with assertions enabled.

    sha256sum -c SHA256SUMS
    python verify.py results
    export OUTPUT=rerun
    python generate.py 0
    python methods.py choose
    python generate.py 1
    python methods.py score
    python analyze.py >rerun/summary.txt
    python diagnostic.py >rerun/posthoc.txt
    python boundary.py >rerun/boundary.txt
    python verify.py rerun >rerun/verification.txt
    diff -qr results rerun -x 'cache*'

Two runs matched byte for byte for exported outputs here. Minor floating-point differences are possible elsewhere. verify.py requires NumPy and no serialized inputs. It reconstructs the independent maximum-path target, checks the stored digests, recomputes metric formulas from counts, and independently checks Shapley values. Source code with model provenance is also available in S15. previous.csv is its ledger. Training examples are generated again. Only the hashes of old evaluation inputs and targets are used for disjointness. No protected files are needed.

# Design
The local plan digest was 811572809f4ca6e78eb2ff4ace5fed3d4b4f4cd9d313bca5583faff96ade416d. The training choices digest was 30695af883a91d4fe790bdda863362a838e3a1285c8f3f9a99a70f5e992c7edc. These are local checksums without an independent timestamp. The 96 new graphs are now spent. Results are exploratory. The bootstrap is conditional on this training sample.

All methods share the exact 5d pair mask. Adjacency is source by destination. The initial local search uses 0.5 log(k) + gamma log(d) per parent at gamma 1. In train_restart.csv the first two h indices mean 0.25 or 0.5 times the gamma-zero penalty. For h from 2 through 10 use gamma = (h-2)/8. The global choice uses gamma 0.125. The choices by n use 0.125 at 64 and 0.375 at 192. Full restarts can delete and reverse. Their final sizes differ. All one-step checks start at the original graph and use the same candidates. They permit only the top proposal for a destination and skip it if it would make a cycle. The equal arms enforce identical numbers of additions per graph among the one-step methods. In this experiment all reach d/4. The tuned cuts use training predictions, out of fold for the logistic regressions. Weights balance graphs with candidates.

s means static 44 plus both directed HGB scores. g adds the log error-ratio gain divided by the penalty. a adds six features from current parents. e adds the same six with only the base prediction. p uses deterministic sham parents of matching cardinality. The gain always retains actual graph information, even in sge. The empty controls still use the same eligibility and initial graph. The raw44 classifier uses just those columns. frozen uses forward HGB directly. gain alone uses the scaled gain. Standardized logistic regression uses C=1 and a cutoff of 0.5 unless specified. Each subset integer is a bit mask on top of sg, with increasing bit positions for benefit, harm, support, peak, active and masked. Mask 2 means sg plus harm. The two endpoints repeat sg and sga. There are 9504 metric rows with repeated graphs and controls. Only 96 evaluation graphs are independent draws.

balanced* and subset_balanced* rates are fractions. paired.csv and attribution.csv use percentage points. For drop the direction is full minus reduced. For only it is single addition minus sg. The Shapley statistic averages gains across subsets with permutation weights. top and auc are within mixed destinations, averaged first per graph then per cell then across cells. Neither measures topological legality after other additions. diagnostics and boundary checks were post hoc. The minimum-offset check changes only the candidate prediction with the state held fixed. No graph-quality claim is made at that offset.
