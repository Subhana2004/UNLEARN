# Phase 9.3 — Selective checkpoint repair

Two learned random forest classifiers estimate damage for the hidden and output parameter blocks. The validation set chooses a separate balanced-accuracy cutoff for each block. On user request, selected blocks are copied from the trusted checkpoint; unselected blocks remain byte-for-byte numerically unchanged. This is **selective checkpoint rollback**, not machine unlearning or proof of malicious modifications. It requires a trusted compatible checkpoint; no novel repairs are fabricated.

The 128 held-out mixed cases have synthetic damage in one block and a legitimate update in the other, with a known approved target constructed for evaluation only. It is never passed to the detector.

- Exactly recovered approved checkpoint in 66/128 (51.6%).
- Preserved legitimate block in 102/128 (79.7%).
- Mean parameter RMSE against approved target: damaged .08387, repaired .03503, complete rollback .08645.
- Mean held-out probe accuracy: damaged 98.789%, repaired 98.823%, approved 98.823%.

Both failure and success examples are visible in the browser. It displays prior/post accuracy and exact recovery only for a controlled example with known approved content. In general, a user must establish authorization and independently validate any repaired model. Selecting both blocks becomes full rollback; a missed block can remain damaged. Layer selection cannot distinguish legitimate and malicious changes within the same block.

[Results](results.json) · Reproduce via Phase 9.2 trainer.
