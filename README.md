# UNLEARN — Making AI Forget Information

A research prototype exploring **AI security, machine unlearning, model recovery and empirical privacy verification**.

**[Live interactive security lab](https://unlearn-machine-unlearning.vercel.app/)** · [Phase 7 evaluation and raw results](phase7/README.md)

## Research question

Can a residual-triggered adaptive update preserve prediction fidelity to full retraining through repeated deletion requests while reducing model-update time? Can model-derived threat ranking identify potentially corrupted records and support targeted model recovery, and what membership leakage remains afterward?

## Research progress

- [Phase 1](phase1/README.md): synthetic classification pilot, 96 measurements.
- Phase 2: preliminary literature review; Newton updates, residual-triggered retraining and sequential unlearning are established research areas.
- [Phase 3](phase3/README.md): three real benchmark datasets, five methods, 120 paired deletion states and 600 measurements.
- [Phase 4](phase4/README.md): curvature reuse benchmark; 800 measurements across three datasets and a derived higher-dimensional variant. Adaptive reuse reduced mean Hessian builds by 34% versus fresh Newton, but did not outperform fixed reuse overall.
- [Phase 5](phase5/README.md): controlled synthetic membership audit, 800 held-out measurements. Final-only loss scores were near chance after retraining and adaptive reuse; comparing original and final predictions exposed prior membership even after full retraining.
- [Phase 6](demo/README.md): interactive browser-based synthetic unlearning lab. Select and delete records; compare fresh retraining, single-step and adaptive updates, inspect research results, and export a deletion history.
- [Phase 7](phase7/README.md): custom numeric CSV training, model-based poisoning assessment, sequential model repair, record exclusion audit, and learned membership inference using eight shadow models.
- [Phase 8](phase8/README.md): neural-network activation clustering, learned reference disagreement, selected-cluster repair, controlled synthetic evaluation over five seeds and clean negative control.
- [Phase 9](phase9/README.md): model checkpoint fingerprint comparison, learned behavioural tampering assessment, verified local rollback and evaluation on disjoint model seeds.
- [Phases 9.1–9.4](phase9_1/README.md): stronger learned model tampering assessment, generalization, selective rollback and offline real-data evaluation.
- [Phase 10](phase10/README.md): learned poisoning detection and targeted recovery.
- [Phases 11–11.3](phase11_3/README.md): UNSW-NB15 and CIC-IDS2017 pilot benchmarks, selective review and experimental contextual measurement-corruption detection.
- [Phase 12](phase12/README.md): ECDSA-signed security reports and independent fingerprint-based verification. Signatures protect report integrity, not the truth of the underlying claims.
- [Phase 13](phase13/README.md): learned membership inference on randomized matched probes with separate shadow training, validation, threshold calibration and target testing; two synthetic regimes and a real handwritten-digits pilot. History leakage remains even after fresh retraining.

### Phase 3 benchmark

| Method | Mean test accuracy | Mean update time | Mean removed prediction MAE vs retraining |
|---|---:|---:|---:|
| Full retraining | 95.67% | 9.286 ms | 0 |
| Warm-start retraining | 95.67% | 8.215 ms | 0.00000001573 |
| Single Newton | 95.63% | 0.779 ms | 0.004376833 |
| Adaptive update | 95.67% | 1.993 ms | 0.000001168 |

Measured on small binary logistic classifiers. Adaptive updates averaged approximately 4.66× faster than scratch retraining and 4.12× faster than warm-start in this run. These are local empirical results; no general speed or privacy guarantee is implied.

## AI security workbench — measured results

| Metric | 800-row synthetic dataset (2 rounds) | 180-row synthetic CSV (1 round) |
|---|---:|---:|
| Precision | 81.72% | 80.00% |
| Recall | 86.36% | 80.00% |
| F1 | 83.98% | 80.00% |
| False positives | 17 | 4 |
| Requested records excluded | 93/93 | 20/20 |
| Maximum held-out probability gap vs fresh retrain | 2.81e-5 | 1.92e-5 |
| Test log loss (before → after) | 0.3113 → 0.0974 | 0.2794 → 0.1651 |
| Learned membership AUC after unlearning | 0.0259 | 0.0868 |

The low AUCs indicate strong reverse-rank separability, not successful privacy protection; corrupted labels and selected deletion groups confound this test. These fixed-seed synthetic runs are not evidence of general defense efficacy. Removal means exclusion from the active training set, not permanent erasure. See [Phase 7](phase7/README.md) for details.

## Run the interactive demo

```bash
python -m http.server 8000 --directory demo
```

Open http://localhost:8000.

## Reproduce

```bash
python -m pip install -r requirements.txt
python phase1/experiment.py --output phase1/results.csv
python phase3/benchmark.py --output phase3/benchmark.csv
python phase4/curvature_benchmark.py --output phase4/curvature.csv
python phase5/privacy_audit.py --output phase5/audit.csv --summary phase5/summary.csv
python phase13/evaluate.py
python -m unittest discover -s phase13 -p 'test_*.py'
```

For the browser workbench (Node.js, no dependencies):

```bash
node tests/security-audit.test.cjs
node tests/security-lab.test.cjs
node phase7/evaluate.cjs
```

The checked-in CSVs contain the measured results of the original runs. Timing will vary across machines.

## Related research

- Guo et al., [Certified Data Removal from Machine Learning Models](https://proceedings.mlr.press/v119/guo20c.html), ICML 2020.
- Neel et al., [Descent-to-Delete](https://proceedings.mlr.press/v132/neel21a.html), ALT 2021.
- Shi et al., [MUSE](https://arxiv.org/abs/2407.06460), 2024.
- [Error Accumulation in Second-Order Sequential Machine Unlearning](https://arxiv.org/abs/2611.03445), 2026 preprint.

**Status:** exploratory research prototype, not certified removal, proof of privacy, or a claim of novel theory. See experiment-specific limitations before interpreting the results.

