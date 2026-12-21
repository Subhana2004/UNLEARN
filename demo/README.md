# Interactive UNLEARN lab

A static, dependency-free demonstration. From the repository root, serve it locally:
```bash
python -m http.server 8000 --directory demo
```
Open localhost:8000. Select a batch or individual synthetic points and apply sequential deletion requests. The browser genuinely fits a regularized two-feature logistic classifier, updates the previous models via one Newton step and adaptive within-request Hessian reuse, and compares them to independently optimized full retraining. The held-out input bound and deleted prediction gaps compare numerical model outputs, not certified privacy. No real personal data is accepted or sent. The research tab summarizes separate measured Python experiments and links to raw CSVs. Browser times are illustrative and hardware-dependent. The experiment resets on page reload.

## Security audit (Phase 6 extension)

After a deletion request, the Security audit tab independently checks the active training set's ID partition and shows each removed record's original, approximate and retrained probabilities. The original dataset and deleted-point audit copies remain in memory: the demo **does not perform permanent erasure**. The local JSON report is self-reported, not cryptographically signed or independently certified. The live loss-based membership scores are illustrative, uncalibrated and can be biased by selection strategy; see Phase 5 for the controlled repeated audit.

The independent corruption recovery exercise randomly flips known synthetic labels in 600 training records and evaluates clean original, corrupted, adaptive recovery, and clean-retained reference models on 1,800 separate test records. Known corrupted IDs are removed rather than automatically detected, and log loss/accuracy are measured rather than assumed to improve. The synthetic exercise does not simulate a real-world attack on a live system.

## AI security lab (Phase 7)
The independent workbench accepts simple numeric CSV files (100–2,500 rows, 1–20 numeric features, final binary `label` column). It does not diagnose data quality. A stratified split separates victim training, shadow-model auxiliary and held-out evaluation data; scale parameters come only from the independent auxiliary split and remain frozen. All computations are local; use public/synthetic files, not personal records. Clear session releases app references, not certified memory erasure.

The threat scorer cross-fits five regularized logistic models and ranks records by the norm of the inverse-Hessian-preconditioned per-record loss gradient; this is a model-derived proxy, not proof of malicious intent. The sandbox's random label flips are unknown to the scorer, and ground truth is used only after removal to score detection errors. A user-selected review budget controls removal; manual ID selection is also supported. Adaptive warm-start Newton updates are compared to full independent retraining, including held-out probability gaps and an L2 strong-convexity residual bound on the frozen feature space. A learned logistic membership classifier is fitted on eight shadow-model splits from independent auxiliary data, then tested against deleted versus held-out records. AUC far below 0.5 can also indicate separability. Corrupted labels, small samples and selected membership groups confound interpretation; this is not privacy certification. Original copies are kept in memory. No backdoor detector, neural network or permanent erasure is implemented.

Run `node tests/security-lab.test.cjs` for CSV compatibility, disjoint split, simulation, sequential recovery and learned attack checks.

## Guided interface
The main page opens a three-step workflow: choose a CSV or a sample controlled attack, scan the model and manually select records, then review exclusion, recovery and privacy results. Advanced metrics and IDs are expandable. The previous synthetic experiment and security audit are still available under More. The algorithms and benchmark results are unchanged.

## Backdoor lab (Phase 8)
The Backdoor lab tab trains a small neural network on a controlled synthetic example, clusters learned hidden activations, ranks groups using an independent learned reference model, and lets the user choose a group for approximate warm-start repair. It reports clean and challenge performance before/after, fresh-retained comparison, exclusion verification and simulated detection mistakes. A clean control is available. No cluster is automatically declared malicious. See [Phase 8 results](../phase8/README.md).

## Model integrity (Phase 9)
The Model integrity tab creates a local trusted neural checkpoint, verifies canonical SHA-256 fingerprints, and scores prediction deviations with a learned detector. It supports unchanged, authorized-revision and simulated damage examples, constrained JSON checkpoint export/import, and verified checkpoint rollback. Model-change evidence is not authorization proof. See [Phase 9](../phase9/README.md) for limitations and held-out evaluation.

## Advanced model integrity (Phase 9.1)
The browser now runs a pretrained random forest on prediction, activation and parameter comparisons, plus two learned layer-evidence scores. Validation selected the random forest; on 368 held-out synthetic checkpoint comparisons it achieved ROC-AUC .972 and F1 .930. Unseen-fault recall remains limited (56.25%). See [the benchmark and limitations](../phase9_1/README.md).

## Phases 9.2–9.4
The integrity tab now compares the earlier detector with a validation-selected Gradient Boosting detector, and offers user-initiated selective block rollback with learned layer evidence. Try either mixed-damage example to see success or failure. See [generalization stress test](../phase9_2/README.md), [selective repair](../phase9_3/README.md), and [real-data evaluation](../phase9_4/README.md); the latter runs offline on handwritten digits models, not in the browser. Generalization and selective repair remain incomplete.

## Phase 10 — Advanced poisoning ranking
The security lab now uses a validation-selected random forest combining cross-fitted loss, gradient/influence, independent auxiliary neural and logistic predictions, nearest-neighbor evidence and hidden-activation clustering. User controls deletion; the score is not a calibrated probability or a threat verdict. The simulation menu offers random or ambiguous label errors. The recovery details report Hessian builds as work proxies. [Phase 10 benchmark and limitations](../phase10/README.md).

## Phase 11 — Intrusion-detection pilot
The Research tab includes results from the offline UNSW-NB15 pilot with simulated label errors. The live Security lab is unchanged. See [protocol and results](../phase11/README.md) for the sample, false removals, poor IDS false-alarm rate, recovery results and limitations.

## Phase 11.1 — Cross-dataset transfer
The Research tab adds the frozen Phase 10 detector's results on a sampled CIC-IDS2017 DDoS capture, including the increased intrusion false-alarm rate and false removals. The classifier is fitted on target data; only the poisoning detector is transferred unchanged. [Reproduction and limitations](../phase11_1/README.md).

## Phase 11.2 — Selective review
The scan shows likely poisoned, uncertain and likely clean review categories from independent synthetic calibration. Bulk selection only selects likely-poisoned records; users confirm any removal. Test false flags fell but calibration Brier score worsened and recall declined on synthetic and UNSW. [Results and limitations](../phase11_2/README.md).

## Phase 11.3 — Experimental feature-corruption scan
A separate scan ranks suspect measurement changes using contextual reconstruction and neighborhood evidence. It is uncalibrated and disables bulk selection; the default selective scanner remains unchanged. See [paired synthetic and network pilot benchmarks](../phase11_3/README.md).

## Phase 12 — Signed security audit reports
All three security labs export digitally signed JSON reports. Verify the report in the Security lab using a signer fingerprint saved separately when the report was issued. The signer key is local and ephemeral; a valid signature without an independently trusted fingerprint does not authenticate the signer. See [verification protocol and limitations](../phase12/README.md).

## Phase 13 — Learned membership inference
The Research tab compares held-out learned attack AUCs for original, unlearned and freshly retrained classifiers, including an observer with access to both model releases. The displayed benchmark uses label-matched randomized probes, disjoint shadow/calibration/target partitions and two synthetic regimes plus a handwritten-digits pilot. It is an offline benchmark; the interactive workbench's exploratory privacy score is unchanged. See [protocol, raw results and limitations](../phase13/README.md).
