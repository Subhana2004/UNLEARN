# Phase 11.2 — Selective corruption review (learned confidence with abstention)

The Phase 10 forest remains unchanged. A new regularized logistic calibration layer learns a monotone mapping from its logit-transformed score on 12 fresh synthetic dataset seeds (13001–13012). Class-conditional empirical acceptance bounds are estimated on another 12 disjoint seeds (14001–14012). The design specifies a 2% clean-class rejection target and 5% poisoned-class rejection target; the numeric boundaries are derived from observed held-out score distributions, not hard-coded feature rules. If only the poisoned class is accepted, flag for review; if only clean is accepted, display likely clean; both or neither means uncertain. The targets are **not** guarantees: records within seeds/scenarios are correlated, synthetic assumptions can fail on uploaded data, and the empirical bounds are not IID conformal guarantees. No automatic deletion.

## Evaluation

- Synthetic test uses twelve new seeds (15001–15012); random, ambiguous, measurement, mixed and clean scenarios. None of these seeds fit the calibrator or its acceptance bounds; mixed is absent from calibration.
- Reuse the UNSW-NB15 and CIC-IDS2017 samples from Phases 11/11.1, with the same held-out test features and auxiliary-only scaling. Simulate fresh controlled label errors using seed+31 in the rank-generation protocol, so compare to the **paired** 15% budget on each scenario, not the previous phase's row counts. No raw records are distributed. These are external to calibration, but previously studied datasets, not entirely new benchmarks for the project.
- Measure review precision, recall, clean false-positive rate, false-clean rate (misses marked likely clean), abstention, Brier score, model utility before/after simulated exclusion, and recovery agreement with fresh retained fitting. The forced budget cannot abstain. A smaller selected set can have fewer false positives while missing more poisoned records. Clean controls identify whether any genuine records are erroneously flagged.
- Binary corruption labels are known only in offline simulations, not user uploads. Numerical recovery bounds are not erasure or privacy proofs. The browser's displayed categories are suggestions for manual review, with unknown real-world calibration; the bulk button only selects likely-poisoned records. Users may still manually choose any ID, and must explicitly confirm removal.

## Reproduce

```sh
node phase11_2/evaluate.cjs /path/UNSW_NB15_training-set.csv /path/UNSW_NB15_testing-set.csv /path/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
node --test tests/*.test.cjs
```

As in [Phase 11](../phase11/README.md) and [Phase 11.1](../phase11_1/README.md), the evaluator also accepts exact sampled CSVs and the CIC block directory. Output stores the frozen forest hash, learned calibration parameters and per-case summaries. No external network actions or attack traffic are generated.

## Measured results

All metrics below pool correlated records across the named test scenarios, including clean controls. For each case, both methods receive identical data.

| Dataset | Forced FP | Selective FP | Forced precision | Selective precision | Forced recall | Selective recall | Abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic, 60 cases | 1,752 | 525 | 36.52% | 57.39% | 48.74% | 34.19% | 64.57% |
| UNSW-NB15, 13 cases | 440 | 278 | 57.69% | 61.71% | 62.89% | 46.96% | 52.92% |
| CIC-IDS2017, 13 cases | 328 | 25 | 75.74% | 97.90% | 82.05% | 93.59% | 35.88% |

CIC false positive flags fell 92.38%; on the completely clean controls flags fell from 552 to 94 (synthetic), 80 to 24 (UNSW), and 104 to 2 (CIC). Selective false-clean rates among known poisoned records were 4.30%, 1.78%, and 0%, respectively. Zero observed false-clean CIC cases is not proof of absence of risk. The target 2% clean-class error was exceeded on synthetic (3.21%) and UNSW (4.66%); CIC was 0.32%.

**Calibration limitation:** Brier score worsened on pooled test data (synthetic .07491 → .07661, UNSW .07756 → .07775, CIC .01753 → .02721). The learned probability mapping is therefore not demonstrably better calibrated and is not presented as a probability of poisoning in the browser. The empirical selective review categories are retained for manual triage because they reduced false flags, not because calibration was proved. Mean intrusion model loss improved on CIC (.2104 → .1290), but worsened on UNSW (.9963 → 1.5805). No automatic deletion or production suitability claim.
