# Interactive UNLEARN lab

A static, dependency-free demonstration. From the repository root, serve it locally:
```bash
python -m http.server 8000 --directory demo
```
Open localhost:8000. Select a batch or individual synthetic points and apply sequential deletion requests. The browser genuinely fits a regularized two-feature logistic classifier, updates the previous models via one Newton step and adaptive within-request Hessian reuse, and compares them to independently optimized full retraining. The held-out input bound and deleted prediction gaps compare numerical model outputs, not certified privacy. No real personal data is accepted or sent. The research tab summarizes separate measured Python experiments and links to raw CSVs. Browser times are illustrative and hardware-dependent. The experiment resets on page reload.

## Security audit (Phase 6 extension)

After a deletion request, the Security audit tab independently checks the active training set's ID partition and shows each removed record's original, approximate and retrained probabilities. The original dataset and deleted-point audit copies remain in memory: the demo **does not perform permanent erasure**. The local JSON report is self-reported, not cryptographically signed or independently certified. The live loss-based membership scores are illustrative, uncalibrated and can be biased by selection strategy; see Phase 5 for the controlled repeated audit.

The independent corruption recovery exercise randomly flips known synthetic labels in 600 training records and evaluates clean original, corrupted, adaptive recovery, and clean-retained reference models on 1,800 separate test records. Known corrupted IDs are removed rather than automatically detected, and log loss/accuracy are measured rather than assumed to improve. The synthetic exercise does not simulate a real-world attack on a live system.
