# Phase 11 — Intrusion-detection pilot (UNSW-NB15)

This is an offline experiment on sampled network-flow records from the publicly documented UNSW-NB15 cyber-range dataset. It does not generate network traffic or demonstrate a deployed IDS. Label errors are simulated on training data, not evidence of actual poisoning of UNSW-NB15.

## Reproduce

Obtain the official training (175,341) and testing (82,332) CSVs from [UNSW Canberra](https://research.unsw.edu.au/projects/unsw-nb15-dataset) or the exact file versions in the [public source mirror](https://github.com/Sambhram-Gaonkar/IDNResearch/tree/main/data). The academic data remains subject to its source terms; no raw records are redistributed here. The mirror blob SHAs, ordered 1-based CSV line ranges (including the header at line 1), and deterministic pre-label sampling scheme are in `source.json`. Run from the repository root with Node.js:

```sh
node phase11/evaluate.cjs /path/UNSW_NB15_training-set.csv /path/UNSW_NB15_testing-set.csv
node --test tests/intrusion-benchmark.test.cjs
```

The evaluator also accepts exactly the manifest's sampled rows in source order with a header. It checks IDs, feature completeness and row counts; the SHA-256 hashes in `results.json` allow checking equality to the actual sampled input (lines joined with LF, no trailing newline). This is a **sampled pilot**, not the full benchmark.

## Protocol

- 1,200 train and 1,000 test flows sampled from the official partitions. Remove exact duplicate selected-feature vectors within and across splits, prioritizing the training set. This leaves 759 distinct training vectors (532 victim, 227 auxiliary) and 743 test vectors (469 benign, 274 attacks). This deduplication can alter prevalence and removes only exact overlaps in the selected features, not all related flows.
- Sixteen numeric traffic features, no IDs, labels, or attack category as predictor inputs. Fit log-transformed normalization on the auxiliary partition only. The test data do not tune the detector or solver tolerance; only evaluation and overlap removal use test features.
- Train a regularized logistic intrusion classifier. Create random and ambiguity-selected training-label errors at 10% and 20%, three seeds each (12 correlated scenarios). Ground truth is used only by the simulator and scoring, or oracle comparison. Auxiliary labels are assumed clean in the simulator.
- Rank records with a frozen Phase 10 random forest; compare the earlier influence score and feature-only outlier ranking. Evaluate AUROC and AP plus precision/recall at a **fixed 15% review budget**, not an automatic deletion policy. The detector and budget were not tuned on this pilot. Simulate excluding the top-ranked records to quantify recovery and false removals.
- Warm-start recovery compared to fresh fitting on the exact same retained set; separately compare predictions to a model retrained after removing only the known corrupted records. Report residual-based probability bound on the held-out inputs (convex model, not a certified privacy claim). Hessian builds are work proxies, not wall-clock latency.
- Run a clean control with the same forced review budget to show harm when there is no poison to remove.

## Results

| Method | Mean poison AUROC | Mean AP | Review precision | Review recall |
| --- | ---: | ---: | ---: | ---: |
| Frozen Phase 10 forest | .9346 | .6160 | 62.92% | 63.31% |
| Influence | .8739 | .4481 | 46.15% | 46.44% |
| Feature-only outlier | .5612 | .1884 | 20.52% | 20.65% |

The learned detector identified 604 of 954 simulated corruptions across repeated runs, but also selected 356 legitimate records. The clean control selected 80 legitimate records out of 80 reviewed: a ranking is not proof of corruption. No automated deletion should be based on these results.

The original clean IDS baseline is weak (61.91% accuracy, 92.70% attack recall, 56.08% false-alarm rate). With simulated poisoning, average accuracy was 57.77%. After simulated exclusion and recovery with the frozen detector it was approximately 61.04%, attack recall rose from 83.79% to 89.48%, and false alarms fell from 57.43% to 55.58%. Log loss **increased** from .957 to 1.602; recovery did not reliably calibrate the classifier. These results do not justify deployment. See the per-run results and comparison with fresh retained and oracle models in `results.json`.

This pilot supports the relevance of learned label-poison ranking beyond the synthetic Phase 10 benchmark. It does not establish generalization to other network captures, poisoning types, or a clean-control rejection threshold. The small sample and repeated seeds preclude independent-trial conclusions, and a different network dataset (CIC-IDS2017) remains a separate planned evaluation. Better false-alarm control and learned abstention are priorities.

## Dataset references

- N. Moustafa and J. Slay (2015), “UNSW-NB15: a comprehensive data set for network intrusion detection systems,” MilCIS.
- N. Moustafa and J. Slay (2016), “The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 dataset and the comparison with the KDD99 dataset,” Information Security Journal.
- N. Moustafa et al. (2017), “Novel geometric area analysis technique for anomaly detection using trapezoidal area estimation on large-scale networks,” IEEE Transactions on Big Data.
- N. Moustafa et al. (2017), “Big data analytics for intrusion detection system: statistical decision-making using finite dirichlet mixture models,” IEEE Transactions on Information Forensics and Security.
- M. Sarhan et al. (2020), “NetFlow Datasets for Machine Learning-Based Network Intrusion Detection Systems,” Big Data Technologies and Applications.
