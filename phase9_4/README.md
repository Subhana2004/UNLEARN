# Phase 9.4 — Real-data checkpoint evaluation

The offline experiment uses the installed scikit-learn handwritten digits dataset, binary classification of digits 3 vs 8 (357 images, training/probes/test = 213/72/72). Unlike the browser lab, these models have 64 inputs, 12 hidden tanh units and one binary output. Model seeds are disjoint for detector training, validation and testing (20/8/10); all share the same image split, so examples are correlated. Mean clean final image-test accuracy for 10 held-out base models was 98.89%.

Compare the unchanged synthetic detector transferred to the new architecture without refitting versus a separately trained and validation-selected detector using the real-data models. The 483 final checkpoint comparisons include 219 previously unseen fault-family cases.

| Detector | ROC-AUC | Precision | Recall | F1 | FPR | Unseen recall |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic detector transfer | .896 | 93.4% | 91.3% | 92.3% | 32.5% | 86.8% |
| Real-data trained RF | .977 | 99.4% | 84.9% | 91.6% | 2.5% | 72.6% |

The domain-trained detector substantially reduces false positives and improves ranking but sacrifices recall. Mixed scale recall is only 5%. The selected model is not substituted into the synthetic browser demo. Faults are simulated, not known real malicious checkpoints. This is real-data training/evaluation, not intrusion detection, a production model, or evidence of general security readiness.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase9_4/evaluate.py
```

Requires Python, NumPy, scikit-learn and the generated Phase 9.2 model artifact. [Results](results.json).
