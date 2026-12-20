# Phase 5 — Controlled deletion privacy audit

## Question
Does approximate sequential unlearning remove observable evidence of prior membership from the final model, and what happens when an observer can also compare an earlier release?

This is a controlled empirical audit, not proof of certified deletion, a privacy guarantee, a new attack, or evidence of legal compliance. Chen et al., *When Machine Unlearning Jeopardizes Privacy* (CCS 2021), https://doi.org/10.1145/3460120.3484756, established the risk from comparing releases. Carlini et al., *Membership Inference Attacks From First Principles* (IEEE S&P 2022), https://arxiv.org/abs/2112.03570, motivate evaluating true positive rates at low false positive rates. This experiment is a simple loss-score audit, not a reproduction of LiRA or a state-of-the-art attack.

## Protocol
- Completely synthetic binary classification, two regimes: 32 input dimensions with L2=0.02 (moderate), and 128 with L2=0.001 (overfitting stress). Fixed generative label mechanism uses eight informative coordinates.
- Per independent seed: 120 base training points, 80 independent audit probe points, 80 independent calibration points for optimization, and 200 test points. Exactly 40 randomly selected probe records are included in original training; remaining 40 never enter it. Four disjoint requests delete 10 prior members each. At final release, all 80 probes are outside the retained dataset.
- Five methods: unchanged model (positive control), scratch retraining after each deletion (reference), one Newton step per request, fixed-lazy and adaptive-lazy from Phase 4 with the same output-fidelity threshold. The unchanged control deliberately fails to remove anything.
- Two simple observer scores: final-only (negative per-example loss) and before/after (per-example loss increase). Both assume known synthetic labels. The target is *prior* membership, not whether the record remains in the final training set.
- For each regime/method/observer, thresholds are calibrated to nominal 5% FPR using never-included probe scores across 30 independent calibration seeds. Test uses 40 other independent seeds; thresholds are frozen before testing. There are 1,600 formerly included and 1,600 never-included test probe instances per regime.
- ROC AUC calculated within each held-out seed, then averaged. Actual TPR/FPR measured on the held-out seeds and averaged. Percentile bootstrap CIs resample the 40 held-out seed clusters (5,000 draws); conditional on the fitted score threshold and these simulated regimes. 5% FPR is a coarse target; this study is not powered for the very-low-FPR claims of modern membership evaluation. Unchanged model has identically zero before/after score, so TPR and FPR are zero with strict thresholding.
- 800 held-out audit summary rows (2 regimes × 5 methods × 2 observers × 40 seeds). 20 aggregate rows. No private or real individual data.

## Selected measured results
Mean AUC (95% seed-bootstrap interval) and observed TPR/FPR:

| Regime | Method | Final-only AUC | Before/after AUC | Before/after TPR/FPR |
|---|---|---:|---:|---:|
| Moderate | Unchanged | 0.5939 | 0.5000 | 0.00% / 0.00% |
| Moderate | Full retraining | 0.5147 (0.4897–0.5396) | 0.6661 (0.6468–0.6848) | 11.19% / 3.19% |
| Moderate | Adaptive-lazy | 0.5147 (0.4897–0.5396) | 0.6661 (0.6468–0.6848) | 11.19% / 3.19% |
| Overfit stress | Unchanged | 0.6734 (0.6536–0.6922) | 0.5000 | 0.00% / 0.00% |
| Overfit stress | Full retraining | 0.5048 (0.4861–0.5234) | 0.7209 (0.7018–0.7392) | 20.94% / 5.56% |
| Overfit stress | Adaptive-lazy | 0.5048 (0.4861–0.5234) | 0.7209 (0.7018–0.7392) | 20.94% / 5.56% |

Fixed-lazy matched adaptive-lazy at the displayed precision. The single Newton method had substantially larger maximum output discrepancies (up to 0.4204 in the stress regime), despite similar score-based AUC. Adaptive-lazy's maximum observed probe gap from retraining across seeds was approximately 0.000098 moderate and 0.000076 stress. These are measured output differences, not membership bounds.

## Interpretation
- The unchanged model is detectably above chance under final-only loss-score ranking, providing a sensitivity control.
- Final-only scores after full retraining and adaptive-lazy updates are near chance in these regimes; their intervals include 0.5. Absence of detectable signal for this score does not demonstrate absence of other signals.
- Comparing original and updated predictions yields above-chance evidence of prior membership even after full retraining. Close final-model matching does not erase earlier releases or guarantee historical privacy. This confirms a known risk in a controlled setup.
- The score audit does not detect the substantial fidelity failure of the single Newton baseline. Both retraining fidelity and multiple privacy audits are important.

## Limitations
Two synthetic regimes, simple known-label scores rather than adaptive adversaries, only final and original versions rather than the complete trajectory, no real models or private data, no DP mechanism or formal certification, no uncertainty from calibration-threshold fitting estimated. This is not a privacy product. Additional shadow-model audits, larger models and non-synthetic randomized deletion evaluations are needed.

## Reproduce
From repository root after installing requirements:
```bash
python phase5/privacy_audit.py --output phase5/audit.csv --summary phase5/summary.csv
```
