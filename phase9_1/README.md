# Phase 9.1 — Learned model-integrity assessment

This experiment extends Phase 9 with prediction shifts, hidden-layer activation shifts and sorted parameter-change statistics (18 features). A known clean reference is required. The detector never receives the scenario label, seed, fault magnitude or simulated layer labels as input. The labels provide supervision only. Two additional random forests estimate damage evidence for the hidden and output parameter blocks; these are not forensic attribution.

## Reproduce

Requires Node.js 20+ with Web Crypto and Python with NumPy and scikit-learn (tested with NumPy 2.3.5 and scikit-learn 1.8.0).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase9_1/train.py
node tests/integrity-advanced.test.cjs
```

Training exports the selected detector and layer models to browser-compatible numerical tree arrays. No external model code is loaded. The demo still compares SHA-256 separately and uses rollback rather than claiming checkpoint recovery is unlearning.

## Evaluation

32 training base models (672 checkpoint comparisons), 12 validation models (252 comparisons), 16 test models (368 comparisons), all disjoint seeds. The test includes 32 missing-parameter faults absent from training/validation. Authorized simulations include retraining, rounding, fine-tuning and equivalent hidden-unit reordering. Synthetic damage spans several magnitudes and parameter blocks. All models use identical splits; the baseline uses the six original prediction features. Model selection uses validation ROC-AUC, threshold selection uses validation F1, and the browser displays scores without automatic security verdicts.

| Model | Test ROC-AUC | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|---:|
| Behaviour-only logistic | .775 | 82.2% | 93.4% | 87.4% | 57.3% |
| Multimodal logistic | .857 | 88.0% | 91.5% | 89.7% | 35.4% |
| Random forest (selected) | .972 | 96.4% | 89.7% | 93.0% | 9.4% |
| Gradient boosting | .979 | 98.1% | 94.1% | 96.1% | 5.2% |
| Benign-only bottleneck autoencoder | .745 | 83.4% | 99.6% | 90.8% | 56.2% |

Random forest was selected *before* test evaluation (validation ROC-AUC .98835 versus .98812 for gradient boosting). Do not switch based on the test rankings. XGBoost was unavailable, so scikit-learn gradient boosting was used. The autoencoder reached its optimization iteration limit; its results are exploratory. The final test included 272 damaged and 96 benign comparisons; the selected classifier returned 244 TP, 9 FP, 28 FN and 87 TN. Unseen-fault recall is 56.25% (18/32), and recall for damaged checkpoints within one percentage point of reference accuracy is 89.5%. The layer models obtained F1 .959 and .964, respectively, at a conventional evaluation cutoff of .5.

These are results on one small synthetic neural network family, not arbitrary models or real-world attacks. Comparisons per seed are correlated; no confidence intervals are reported. The detector cannot identify malicious intent, verify authority, or establish a trusted baseline on its own. The score is not a calibrated probability. False negatives and distribution shift remain substantial. See [raw results](results.json) and [training script](train.py).
