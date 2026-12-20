# UNLEARN — Making AI Forget Information
**Phase 1 research prototype · 21 December 2026**

## Research question
Can an optimization-residual-triggered sequence of Newton updates keep an approximately unlearned classifier close to a freshly retrained classifier across repeated deletion requests, at lower update cost?

This is an exploratory baseline, not a claim of novelty or certified privacy. Newton-based unlearning is established: Guo et al., *Certified Data Removal from Machine Learning Models*, ICML 2020, https://proceedings.mlr.press/v119/guo20c.html. Unlike that work's certified mechanism, this pilot uses deterministic updates without privacy noise or a distributional certificate.

## Reproduce
Python 3 with numpy, scipy, scikit-learn. Install dependencies and run:
```
python -m pip install -r requirements.txt
python experiment.py --output results.csv
```

## Experimental design
- Synthetic binary classification, 18,000 samples, 24 features plus an intercept; 13,500 training and 4,500 held-out records per seed.
- Three seeds (10, 20, 30), random deletion and positive-class-targeted deletion, four disjoint sequential requests of 675 training records each (5% of original training set). Cumulative deletion: 5%, 10%, 15%, 20%.
- Four methods: no model update; train from scratch on surviving data; one damped Newton update per request; adaptive Newton updates until gradient norm <= 1e-5 or five steps, with full retraining as fallback.
- Same L2-regularized logistic objective for all methods. No preprocessing fitted on deleted data. Timing excludes the initial training and measures only the model update.
- Primary fidelity measure: mean absolute difference of positive-class prediction probabilities on removed records relative to exact retraining. Holdout fidelity and retained/test accuracy also tracked.
- A descriptive loss-based removed-vs-holdout membership score AUC is included; in class-targeted deletion only positive holdout labels are used. This is not a rigorous or calibrated privacy attack or a guarantee of privacy.
- The adaptive stopping rule uses retained-data gradient alone, not access to the retrained reference model.

## Pilot results
Across 24 paired deletion states for each method:
| Method | Mean held-out accuracy | Removed probability MAE vs retrain | Mean update seconds |
|---|---:|---:|---:|
| No removal | 70.5333% | 0.03061136 | 0 |
| Full retraining | 70.2250% | 0 | 0.051002 |
| One Newton update | 70.2185% | 0.00023723 | 0.003184 |
| Adaptive update | 70.2250% | 0.000000417 | 0.008090 |

Adaptive updates averaged 2 Newton iterations. Measured mean update time was approximately 6.3x faster than scratch retraining in this local CPU run. Timing is hardware- and solver-dependent; no speed guarantee is implied. Held-out accuracy declined slightly after deletion relative to the original model, but matched the retraining reference. The loss-based AUC was approximately 0.50 for all methods, including the original model, so this audit does not demonstrate improved membership privacy.

## Limitations and next work
- Synthetic low-dimensional convex classifier only; not an LLM, neural model or personal-data system.
- The reference is a numerical optimum, not an exact mathematical solution.
- Small number of seeds; no uncertainty intervals or hardware replication yet.
- All gradient/Hessian evaluations access the remaining data, so larger or distributed systems may make updates costly.
- Need a literature review of residual-triggered/sequential deletion methods before deciding whether there is a novel contribution.
- Next: evaluate established benchmarks, vary deletion sizes and order, compare warm-start retraining and other published baselines, quantify uncertainty, and add a calibrated privacy evaluation. Do not use this as proof of legal compliance.

## Files
- experiment.py: executable reproducible baseline.
- results.csv: 96 measured rows, including seed, scenario, request, method, fidelity, utility and timing.
- requirements.txt: library dependencies.

Academic reporting: describe this as a completed pilot on synthetic data, not a fully developed privacy technology.
