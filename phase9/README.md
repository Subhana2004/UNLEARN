# Phase 9 — Model integrity and tampering assessment

The local lab compares a trusted UNLEARN neural checkpoint with a candidate. It provides separate evidence for exact checkpoint change and unusual model behaviour. The user controls inspection and rollback; it does not issue an automatic malicious/benign verdict.

- Canonical model content (fixed architecture ID and 41 finite numeric weights) is SHA-256 hashed using Web Crypto. Formatting changes do not affect the canonical fingerprint. Hash equality verifies equality to the local reference; it does not establish trustworthy provenance or authorization. Authorized updates also change model content.
- A logistic detector learns from neural-model behaviour fingerprints: mean and RMS probability differences, largest change, changed decision fraction, signed shift, and test log-loss change. Training labels distinguish simulated weight corruption and known benign variants. The data generator is synthetic and does not attack external systems.
- The detector is trained on 108 candidate checks across 12 independent base models, then evaluated on 54 candidates across six disjoint base-model seeds. A separate demo seed is used on the website. The user sees a continuous score, not a hardcoded threat threshold. The 0.5 classifier decision is only used to summarize benchmark precision/recall.
- JSON import accepts only the fixed architecture and numerical parameter vector. It never executes model code. The baseline exists only in the browser session; a trusted signed release or externally anchored hash would be needed in deployment.
- Restoration returns the local candidate to the saved trusted checkpoint and verifies its fingerprint. This is checkpoint rollback, distinct from machine unlearning.

## Results
| Held-out metric | Value |
|---|---:|
| ROC-AUC | 0.7181 |
| Precision | 80.00% |
| Recall | 53.33% |
| True positives / false positives | 16 / 4 |
| False negatives / true negatives | 14 / 20 |

Exact checkpoint hashes distinguish an unchanged checkpoint from altered weights, including authorized updates. This is **not** the same as classifying tampering. The behaviour detector is imperfect, particularly for subtle modifications. Results are synthetic, and its scores are not calibrated probabilities. More realistic alterations, benign variation, real models, trusted external provenance and stronger learning-based detection are future work.

## Reproduce
```bash
node phase9/evaluate.cjs
node tests/integrity.test.cjs
```

[Raw results](results.json) · [Evaluator](evaluate.cjs)
