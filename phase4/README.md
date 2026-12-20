# Phase 4 — Curvature-reuse experiment

## Purpose
Can within-request reuse of the Hessian factorization reduce the computational cost of reaching the same calibration prediction-fidelity tolerance? Lazy Hessians are established in numerical optimization; see Doikov, Chayti & Jaggi, ICML 2023, https://proceedings.mlr.press/v202/doikov23a.html. This is a comparative engineering experiment, not an invention claim.

## Method
Five methods: scratch L-BFGS retraining, warm-start L-BFGS retraining, fresh Hessian Newton updates each iteration, fixed-lazy (refresh every three steps), and adaptive-lazy (refresh after four steps, weak gradient contraction ratio > 0.30, or line-search step < 0.5). The Newton methods use the same Cholesky solve, line search and calibration bound from Phase 3. All cap at ten steps before warm-start fallback. Hessian cache is not retained across requests. The 0.30 and age thresholds are exploratory choices, not optimized or theoretically novel.

## Protocol
Three real datasets (Digits parity, Wisconsin breast cancer classification benchmark, Wine class 2 vs rest) plus a derived higher-dimensional Digits variant with 192 fixed pairwise feature products plus 64 originals and intercept (257 dimensions). This variant is not an independent fourth dataset. Five seeds, two deletion regimes, four sequential heterogeneous deletion batches, five methods: 160 paired deletion states and 800 rows; three timed repetitions per row, median recorded, method order randomized per repetition. All repeats start from identical method state. Independent preprocessing/calibration split and L2 objective as in Phase 3. Evaluation against a scratch optimization reference. No privacy guarantee.

## Results
Unweighted means across 160 deletion states per method:

| Method | Update time (ms, mean of per-state medians) | Mean Hessian builds | Test accuracy | Mean removed-probability MAE |
|---|---:|---:|---:|---:|
| Scratch retraining | 17.637 | N/A | 95.3475% | 0 |
| Warm-start | 15.146 | N/A | 95.3475% | 0.0000000201 |
| Fresh Newton | 8.182 | 2.906 | 95.3475% | 0.000000952 |
| Fixed-lazy | 6.374 | 1.875 | 95.3475% | 0.000002197 |
| Adaptive-lazy | 6.419 | 1.913 | 95.3475% | 0.000002888 |

Adaptive-lazy used about 34.2% fewer Hessian builds than fresh Newton and 21.5% less mean update time (1.27x speedup). On 257-feature Digits: adaptive-lazy 20.478 ms vs fresh 27.489 ms (~1.34x). On Wine and breast cancer, fresh Newton was faster. Fixed-lazy slightly beat adaptive-lazy overall on runtime and mean fidelity error; fixed-lazy had one fallback versus zero for adaptive-lazy. Neither lazy variant had an empirical removed prediction error above 0.002. Maximum gaps: adaptive-lazy 0.000283; fixed-lazy 0.000236; fresh 0.000127. No measured calibration bound violations.

## Interpretation
Within-request curvature reuse is promising in this pilot, but the adaptive refresh policy does not demonstrate superiority over fixed scheduling. Keep fixed-lazy as a strong comparator. Small-model runtime, few seeds, correlated datasets, exploratory thresholds and lack of confidence intervals constrain generalization. Timing includes model updates but not offline audit. The calibration bound concerns optimization fidelity to a numerical reference, not differential privacy or certified deletion. Future work: pre-register threshold sweeps and evaluate on held-out scenarios/larger multiclass models, with calibrated privacy tests.

## Reproduce
Install root requirements, then from repository root:
```bash
python phase4/curvature_benchmark.py --output phase4/curvature.csv
```
The checked-in CSV contains the original measurements; times will vary.
