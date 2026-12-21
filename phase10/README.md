# Phase 10 — Learned training-record corruption ranking

An exploratory defensive detector for numeric binary classifiers. It learns 14 features from five cross-fitted regularized logistic models (held-out error, gradient magnitude, inverse-Hessian influence proxy, approximate change in auxiliary loss), independent auxiliary logistic and small neural reference predictions, 9-neighbor feature/label evidence, and two learned hidden-activation centroids per auxiliary class. The score ranks records for manual review, not proof of malicious intent. No poison labels, scenario names, record IDs or dataset seeds enter the classifier.

## Evaluation

24 distinct synthetic dataset seeds (96 scenarios, 29,484 record comparisons) for training, 8 seeds (32 scenarios, 9,828 comparisons) for validation, and 12 seeds (60 scenarios, 18,425 comparisons) for testing. Each dataset's cases share clean records, so comparisons are correlated. Training/auxiliary/test rows are disjoint within a scenario. Simulated annotation corruption leaves input features unchanged; measurement corruption perturbs features modestly without changing labels. Mixed corruption is excluded from training and validation. No active external service is targeted. The validation average precision selects the model, and balanced accuracy selects an evaluation-only threshold. The UI displays continuous scores and never automatically removes data. Uploaded CSVs have unknown ground truth and auxiliary cleanliness; synthetic-trained scores may not generalize.

| Detector | Test ROC-AUC | Average precision | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Feature-only kNN outlier | .475 | .108 | 10.6% | 67.6% | 18.3% | 72.2% |
| Existing influence | .772 | .300 | 24.9% | 72.3% | 37.1% | 27.5% |
| Logistic combination | .820 | .485 | 28.2% | 76.6% | 41.2% | 24.6% |
| Random forest (selected) | .837 | .530 | 30.5% | 76.3% | 43.6% | 21.9% |
| Gradient boosting | .835 | .522 | 30.4% | 76.7% | 43.5% | 22.2% |

At a fixed 15% review budget, ambiguous label-error recall: 10.5% feature-only, 50.0% influence, 78.1% learned. The selected model has only 18.6% recall for measurement corruption at this review budget, 23.7% threshold FPR on clean controls, and low pooled precision at its evaluation cutoff. A fixed budget on clean data necessarily selects legitimate records. It is not safe to automatically delete records based on scores.

## Recovery

The independent fixed-15% review budget benchmark compares warm-start approximate unlearning against full retraining on retained records. Known corrupted IDs are used only to score errors and build the ideal clean-retained comparator. See [recovery data](recovery.json).

Phase 10 learned ranking removes 1,124/2,064 corrupted records across 48 non-clean test scenarios, but also selects 1,084 legitimate records. Mean clean test accuracy changes 86.71% to 87.00%; log loss decreases .3510 to .3096; mean gap to ideal poison-only exclusion decreases .0630 to .0339. Maximum updated-versus-fresh-retained prediction gap is .0000462, with all 48 scenarios satisfying the .002 numerical residual bound. Mean Hessian builds 2.52 versus 5.90 for full retraining (57% fewer, not measured runtime savings). Bounds compare the same retained set, not proof all poison was removed or of privacy; original and audit copies remain in memory. The clean-control budget selected 552 legitimate records, so the browser requires user selection.

## Reproduce

Requires Node.js, NumPy and scikit-learn. Generate local synthetic data, train/export the browser artifact, run benchmark:
```sh
node phase10/generate.cjs > /tmp/unlearn10.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase10/train.py /tmp/unlearn10.json
node phase10/recovery.cjs /tmp/unlearn10.json
node tests/poison-detector.test.cjs
```

See [classification results](results.json). This benchmark is synthetic; real network intrusion datasets remain future work.
