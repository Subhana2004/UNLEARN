# Interactive UNLEARN lab

A static, dependency-free demonstration. From the repository root, serve it locally:
```bash
python -m http.server 8000 --directory demo
```
Open localhost:8000. Select a batch or individual synthetic points and apply sequential deletion requests. The browser genuinely fits a regularized two-feature logistic classifier, updates the previous models via one Newton step and adaptive within-request Hessian reuse, and compares them to independently optimized full retraining. The held-out input bound and deleted prediction gaps compare numerical model outputs, not certified privacy. No real personal data is accepted or sent. The research tab summarizes separate measured Python experiments and links to raw CSVs. Browser times are illustrative and hardware-dependent. The experiment resets on page reload.
