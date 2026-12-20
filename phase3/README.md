# UNLEARN — Phase 3: Real-data benchmark
21 December 2026

## Objective
Compare adaptive prediction-fidelity stopping against stronger retraining and fixed-update baselines on repeated, variable-size deletions. This is an empirical research prototype, not a novel-method claim, privacy certificate or legal-compliance tool.

## Reproduction
Run `python -m pip install -r requirements.txt` then `python benchmark.py --output benchmark.csv`.

## Design
- Three bundled public benchmark datasets: Digits (binary odd/even task, 1,797 samples), Wisconsin breast cancer (569 samples; classification benchmark only), Wine (binary class 2 vs other, 178 samples).
- Five seeds. An independent 15% calibration split supplies scaling statistics and the feature-norm bound. The remaining rows are divided 75/25 into training/holdout.
- Two deletion sequences: random and descending loss under the original model. Four disjoint requests target 1%, 2%, 7%, 10% of the original training set (rounded with at least one sample).
- Five paired methods: unchanged model, scratch retraining, warm-start L-BFGS optimization on retained data, one damped Newton step, and adaptive damped Newton optimizer.
- All use the same regularized binary logistic objective, including L2 regularization of the intercept. The adaptive stopping rule computes the retained objective gradient and bounds the sigmoid prediction error on the fixed calibration inputs: ||x|| ||gradient||/(4 lambda). This follows from strong convexity and the sigmoid Lipschitz bound. It stops when the bound is <= 0.002 or uses warm-start optimization after five steps. The operational rule never consults the scratch-trained reference. The recorded bound includes numerical residual of the reference fit for evaluation.
- This is an optimization/output-fidelity bound on chosen inputs, not a guarantee that deleted records cannot be inferred, nor a novel theorem. Empirical forgotten-record gaps are assessed offline by the researcher. Retained data must remain accessible. No protected personal records are used beyond the public datasets.
- 120 deletion states, 600 paired method-state measurements. Timings include optimization updates only, not preprocessing or offline audit.

## Results
Means across 120 paired deletion states:
| Method | Mean test accuracy | Mean removed probability MAE | Mean update time (ms) | Mean fraction of removed predictions with gap > .002 |
|---|---:|---:|---:|---:|
| Unchanged | 95.9449% | 0.06975962 | 0 | 0.693579 |
| Scratch retraining | 95.6705% | 0 | 9.286 | 0 |
| Warm-start | 95.6705% | 0.00000001573 | 8.215 | 0 |
| Single Newton | 95.6323% | 0.004376833 | 0.779 | 0.415971 |
| Adaptive | 95.6705% | 0.000001168 | 1.993 | 0 |

Adaptive: 2.77 Newton steps on average; zero fallbacks, zero empirical removed predictions crossing tolerance, maximum observed absolute removed prediction gap 0.000126901. No measured calibration bound violations relative to the numerical reference. Approximate update speedups from mean wall-time: 4.66x over scratch retraining and 4.12x over warm-start. Single Newton is faster than adaptive but less faithful. Exact optimization warm-start is more faithful than adaptive. These are local timing measurements; no general performance guarantee.

## Limitations
- Small, binary, convex models only; the first dataset is parity, not ten-class digit recognition. Only these three datasets were run; MNIST and Fashion-MNIST were not.
- Calibration input bound is not a certificate for arbitrary unseen inputs or privacy. Removed-point tolerance was achieved empirically, not universally proved.
- High-loss selective deletion confounds the exploratory loss-based membership score; none of the AUC values should be interpreted as proof of privacy.
- Timings are small and sensitive to hardware, solver tolerance, and workload. Five seeds are not independent datasets. No inferential uncertainty estimates yet.
- The unchanged model's higher mean accuracy is not evidence of successful deletion.
- Newton-style repeated deletion and residual-triggered retraining are established. See Guo et al., ICML 2020: https://proceedings.mlr.press/v119/guo20c.html ; Neel et al., ALT 2021: https://proceedings.mlr.press/v132/neel21a.html . Related sequential and sample-level preprints: https://arxiv.org/abs/2611.03445 and https://arxiv.org/abs/2611.04501 .
- Future work: compare additional published baselines, larger multiclass models, vary regularization and tolerances, confirm runtime with repeated timings, bootstrap paired uncertainty at seed level, and run calibrated privacy auditing.
