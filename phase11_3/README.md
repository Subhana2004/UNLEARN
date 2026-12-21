# Phase 11.3 — Learned feature-poisoning evidence

Feature (measurement) poisoning changes inputs while retaining labels. The Phase 10 detector has weak recall on small measurement perturbations. It cannot determine intent or identify tampering that leaves a record statistically indistinguishable from a legitimate one.

## Method

The contextual ranker augments the 14 Phase 10 evidence features and frozen forest score with auxiliary-trained ridge conditional feature predictors, standardized reconstruction residuals, empirical residual ranks, marginal ranks, and nearest-neighbor distances. It extracts evidence relative to the complete auxiliary population, the record's labeled class, and the other class. The random forest or gradient boosting classifier learns how to combine evidence; no manual feature-level maliciousness rule is used. Auxiliary records are assumed clean in simulations and are not verified for arbitrary uploads. No row IDs, scenario types, corruption flags or original unmodified copies enter the classifier.

## Evaluation

- Independent synthetic seeds: train 16001–16016, validation 17001–17008, test 18001–18012. Synthetic populations include both correlated and largely independent measurement distributions. Simulate modest uniform measurement errors (as Phase 10), sparse single-feature perturbations, shifts, random label errors, ambiguous label errors and clean controls. Scaling corruption appears only at test. These are controlled corruptions in normalized input space, not actual malicious datasets.
- Compare frozen Phase 10 forest, feature-only kNN, original-feature random forest ablation, and contextual random forest/gradient boosting. Select the contextual model by equal-weighted validation mean AP for feature and label corruption. Test and external samples are not used for selection.
- Evaluate each case at 15% review budget with deterministic score ties broken by record ID (ID is not a predictor). Report mean per-case AUC and AP, pooled precision/recall, and clean control false flags. Forced selection on clean data necessarily selects legitimate rows.
- External: reused UNSW-NB15 and single-capture CIC-IDS2017 samples from Phases 11/11.1. Freeze detectors and use original auxiliary normalization. Simulate measurement/label changes at 15% (three seeds per type), plus clean control. Corruption in standardized feature space can break exact physical relationships and affect constant dimensions, so external results are illustrative, not evidence of real poisoned flows or realistic packet-level changes. No network operations are performed.
- The earlier 18.6% Phase 10 measurement recall was measured on a different cohort; the paired baseline here is the fair comparison. Repeated cases share records; the sample counts do not imply independent trials or deployment guarantees.

## Reproduce

Node.js, NumPy and scikit-learn are required. Use the original dataset files or sampled inputs from [Phase 11](../phase11/README.md) and [Phase 11.1](../phase11_1/README.md).

```sh
node phase11_3/generate.cjs /path/UNSW_train.csv /path/UNSW_test.csv /path/CIC_capture.csv > /tmp/phase113-data.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase11_3/train.py /tmp/phase113-data.json
node --test tests/*.test.cjs
```

Omit dataset arguments for synthetic-only evaluation. Generated raw features and source rows are not redistributed. The model and aggregate metrics are stored in the repository.

## Results

Recall at the same 15% review budget (paired per-case test; percentages):

| Dataset | Modest measurement error: old → contextual | All feature corruption | Label corruption |
| --- | ---: | ---: | ---: |
| Synthetic | 15.89 → 17.44 | 24.76 → 39.49 | 70.74 → 69.67 |
| UNSW-NB15 | 18.75 → 59.17 | 21.04 → 55.83 | 63.13 → 76.67 |
| CIC-IDS2017 | 14.74 → 70.83 | 21.23 → 73.32 | 96.79 → 97.28 |

Selected model: contextual random forest, chosen on validation mean AP. Synthetic feature-family mean AP increased from .2500 to .4040; on held-out scaling corruption recall increased from 28.10% to 61.82%. The original-feature-only ablation (18.60%) beat the contextual model (17.44%) on subtle synthetic measurement errors; the additional context is useful for other feature mechanisms and network samples, not a general solution for imperceptible corruption. Synthetic label recall decreased modestly. External measurement recall reflects 142/240 (UNSW) and 221/312 (CIC) simulated corrupted records reviewed, compared with 45 and 46, respectively. The 15% budget inevitably selects innocent records on clean controls.

The browser adds a separate experimental feature-change scan. It does **not** replace Phase 11.2's selective detector or reuse its calibration. Scores are uncalibrated and bulk selection is disabled in experimental mode; only manual selection and confirmation can remove records. The standard scanner and existing confidence artifact remain unchanged. Improved ranking in this benchmark is not an assertion of intent, deletion effectiveness, or production readiness.
