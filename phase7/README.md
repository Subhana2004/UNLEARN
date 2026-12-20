# Phase 7 — AI security workbench

[Open the live lab](https://unlearn-machine-unlearning.vercel.app/) and choose **AI security lab**. This extension studies targeted model repair and residual membership leakage using synthetic or public numeric binary CSV data processed locally in the browser. It is not a dataset quality tool.

## Reproduce the evaluations

```bash
node phase7/evaluate.cjs
node tests/security-lab.test.cjs
node tests/security-audit.test.cjs
```

[Raw measured results (JSON)](results.json) · [Evaluation script](evaluate.cjs) · [Implementation](../demo/security-lab.js)

The script reproduces two fixed-seed browser scenarios. The 800-row dataset uses 439 victim training, 200 auxiliary, and 161 test records; the 180-row synthetic dataset passes through the CSV parser and uses 98 training, 44 auxiliary, and 38 test records. Twenty percent of training labels are randomly flipped. The model-based scorer is not supplied with the corrupted IDs. The review budget is set to 88 then 5 (800 rows) and 20 (180 rows); the initial budget uses the known simulated corruption count for this benchmark, not an estimated rate in an unknown dataset.

## Evaluation measures

| Measure | Definition | Goal |
|---|---|---|
| Precision | TP / (TP + FP) | High |
| Recall | TP / (TP + FN) | High |
| F1 | 2TP / (2TP + FP + FN) | High |
| False positive rate | FP / (FP + TN) | Low |
| Held-out accuracy | Correct test predictions / test records | High |
| Test log loss | Mean negative log likelihood of correct labels | Low |
| Maximum probability gap | Maximum absolute difference between unlearned and fresh-retained-retrain predictions on held-out inputs | Near zero |
| Optimization bound | Strong-convexity residual-based bound on held-out probability discrepancy, using frozen features | Below the numerical target of 0.002 |
| Active training exclusion | Requested IDs absent from active training / requested IDs | 100%, not permanent erasure |
| Membership ROC-AUC | Learned attack scores, previously trained removed vs never-trained test records | Near 0.5 is chance ranking, not certified privacy |
| Ranking separability | max(AUC, 1 − AUC) | Near 0.5 is less separability for this score |
| Hessian builds | Number of Hessian recomputations during update | Lower at comparable fidelity |

## Results

| Scenario | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 800 rows, round 1 | 71 | 17 | 17 | 334 | 80.68% | 80.68% | 80.68% | 4.84% |
| 800 rows, round 2 cumulative | 76 | 17 | 12 | 334 | 81.72% | 86.36% | 83.98% | 4.84% |
| 180 rows, round 1 | 16 | 4 | 4 | 74 | 80.00% | 80.00% | 80.00% | 5.13% |

| Final outcome | 800 rows | 180 rows |
|---|---:|---:|
| Held-out accuracy, before → after | 96.89% → 98.14% | 94.74% → 94.74% |
| Test log loss, before → after | 0.311289 → 0.097429 | 0.279426 → 0.165126 |
| Maximum held-out probability gap | 2.8125e-5 | 1.9228e-5 |
| Optimization bound | 3.9349e-4 | 3.5222e-4 |
| Requested IDs excluded | 93/93 | 20/20 |
| Learned membership AUC before → after | 0.0281 → 0.0259 | 0.1829 → 0.0868 |
| Ranking separability before → after | 0.9719 → 0.9741 | 0.8171 → 0.9132 |

The recovered model closely matched the independently retrained retained-data model on held-out inputs; log loss improved in these two controlled runs. Ranking separability remained strong even after full retraining. Because deletion groups are selected for model influence and may have corrupted labels, this does not isolate membership leakage from group-distribution differences. AUC values far below 0.5 do not establish privacy. No claim of novel methodology or robust attack defense is made.

## Live UI validation

The production workbench was tested with a built-in dataset and a separate synthetic 180-row CSV: upload, training, threat scan, user-selected deletion, second deletion round, duplicate exclusion prevention, audit export, invalid file rejection, and session reset worked. The report is self-reported and original/audit copies remain in memory. The UI currently rounds very small gaps to four decimal places.

## Scope and next work

- Only regularized binary logistic regression and numeric CSV are supported (100–2,500 rows, 1–20 numeric features, final `label` column).
- Cross-fitting and curvature-adjusted gradients are model-derived ranking signals, not proof of malicious intent. Legitimate records can be falsely flagged.
- The benchmark is synthetic and fixed-seed, with no claim of real-world poisoning resistance. Evaluate multiple seeds, attack families, and public security datasets.
- Audit report integrity, backdoor detection, neural-network unlearning and independently calibrated privacy tests remain future work.
- No permanent erasure, privacy certification, or legal-compliance guarantee.
