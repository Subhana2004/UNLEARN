# Phase 13 — Learned membership inference after unlearning

Can a label-aware black-box observer tell whether a candidate record was used to train an earlier model, even after its deletion? This controlled audit compares final-only and two-release observers. It is not an attack on any external system.

## Protocol

- For every model seed, make 32 pairs of records with the same class label; randomly assign one of each pair to the original training set and one to a never-trained probe set. Both groups contain 16 records from each class. The 80 background training, 40 numerical-bound and 60 utility-test records are disjoint from the 64 probes and from each other.
- Train the victim on background plus 32 probes; remove those probes in four rounds of eight with the Phase 5 adaptive Newton update. Fit a fresh reference on background only. No attack features include record IDs, membership assignments or training weights. Scores use only model probabilities and known labels, and history scores use the two model releases.
- Learn logistic regression and histogram gradient boosting on 24 shadow-model seeds. Choose the model with higher mean per-seed validation AUROC on 12 separate seeds, then calibrate the selected score's decision threshold at a 5% target false-positive rate on 16 additional seeds. Evaluate both the selected learned attack and a simple loss-based baseline on 30 untouched model seeds per regime. The history baseline is the change in loss.
- Synthetic 32-dimensional moderate and 128-dimensional weak-regularization stress regimes follow Phase 5. The additional real-data pilot uses the scikit-learn handwritten digits dataset, binary even/odd labels, background-only scaling and four mutually exclusive outer record partitions (45/20/15/20% approximately). The real-data runs reuse records within their respective partition; seed-bootstrap intervals are descriptive and not independent-population confidence intervals.
- Report mean per-seed AUROC, observed TPR and FPR at the independently calibrated threshold, seed-bootstrap AUROC intervals, utility accuracy, and maximum prediction gap versus full retraining on both probe groups. The threshold is an evaluation operating point, not a maliciousness rule or a guaranteed FPR.

## Measured held-out results

| Regime | Original learned AUC | Unlearned final-only | Retrained final-only | Unlearned both releases | Retrained both releases | History loss-only baseline |
|---|---:|---:|---:|---:|---:|---:|
| Moderate synthetic | .5973 | .4973 | .4973 | .7146 | .7146 | .6507 |
| Overfit stress synthetic | .8654 | .5123 | .5123 | .9021 | .9021 | .7262 |
| Digits parity pilot | .6021 | .5103 | .5103 | .6907 | .6905 | .6340 |

Under the stress regime the learned history attack detected 51.35% of previously trained probes at an observed 6.04% false-positive rate; it improved AUROC from .7262 to .9021 relative to a simple loss-change score. The final-only stress attack detected 4.79% at 4.90% FPR. The maximum observed unlearned-versus-retrained probe probability gap across all 90 target scenarios was approximately .0001264. This is an empirical probe discrepancy, not a global bound. Digits mean utility accuracy was 87.33% before and 87.11% for both recovery and retraining.

These results suggest that a final model can behave similarly to a fresh retrain while the history of released models still contains evidence of former membership. AUC near .5 does not prove privacy, low individual risk, permanent deletion or resistance to all attacks. This audit is restricted to randomized removals of clean records from small convex classifiers, a known-label observer and the specified model access. It does not model user-selected poisoning deletion, LLMs, or real sensitive data. This learned audit is more discriminating than the simple loss-change baseline in tested history scenarios, not a universal improvement over all membership attacks.

## Reproduce

```sh
python phase13/evaluate.py
python -m unittest discover -s phase13 -p 'test_*.py'
```

Requires NumPy, SciPy and scikit-learn (tested with 2.3.5, 1.17.0 and 1.8.0 respectively). The [results](results.json) include all 900 target measurement rows, selected model families, calibration thresholds, observed error rates and uncertainty summaries. The website shows these offline results, not a new live attack on the user's CSV.
