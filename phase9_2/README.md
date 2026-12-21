# Phase 9.2 — Generalization stress test

Added 14 ordered-parameter statistics to the 18 Phase 9.1 features. These include learned evidence from per-block changes and exact zero counts, not manually defined attack verdicts. Random forest and gradient boosting are trained on simulated random damage and missing parameters, including mixed legitimate updates; validation selects the model by ROC-AUC and thresholds by balanced accuracy. Scale and sparse faults are excluded from training and validation. New disjoint base seeds are used (32 training, 12 validation and 16 test); the 763 final cases contain 346 unseen-family examples. The prior model is evaluated at its original validation threshold on the identical test cases.

| Method | ROC-AUC | Precision | Recall | F1 | False-positive rate | Unseen-family recall |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Phase 9.1 RF | .794 | 94.0% | 73.9% | 82.7% | 23.4% | 74.0% |
| New Gradient Boosting | .937 | 98.0% | 71.2% | 82.5% | 7.0% | 55.5% |

The new detector ranks damaged checkpoints better and reduces false positives but **does not improve unseen-family recall** at its chosen validation threshold. In particular, mixed scale damage recall is 15.6%. We do not tune on the test set or claim successful generalization. Browser presents both detector scores; they are not calibrated or directly comparable. Both require a trusted reference, cannot infer authorization, and were trained on synthetic simulations. The synthetic 3-8-1 architecture is fixed; no arbitrary model import.

## Reproduce
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase9_2/train.py
node tests/integrity-general.test.cjs
```

The generator produces test probes for selective repair evaluation, and the script exports numerical tree arrays for browser inference as well as [results](results.json). No external targets are used.
