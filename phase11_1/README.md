# Phase 11.1 — Frozen detector transfer to CIC-IDS2017

## Scope and reproduction

The [Canadian Institute for Cybersecurity dataset](https://www.unb.ca/cic/datasets/ids-2017.html) contains labeled, controlled network traffic. This pilot uses only the Friday afternoon DDoS capture, not all five days or all attack types. Its publicly accessible [source mirror](https://github.com/kliuc/openai-ddos-udf/blob/main/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv) is recorded with exact blob SHA, 1-based line ranges (header on line 1), and pre-label sample design in `source.json`. No raw dataset records are redistributed here.

Obtain the CSV from the original provider or the recorded mirror. Run from repository root:

```sh
node phase11_1/evaluate.cjs /path/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
node --test tests/*.test.cjs
```

The program also accepts a directory containing the header as `header.csv` and ordered `block-00.csv` through `block-19.csv` without headers, selected exactly as in the manifest. Output includes hashes of sampled rows (LF-joined without a final newline), and the unchanged Phase 10 detector file SHA-256.

## Protocol

- 20 equal source-order strata, one seeded contiguous 100-flow block per stratum selected before inspecting labels; alternate blocks assigned to development or test. Unlike UNSW-NB15, this capture has no official train/test partition, and this split is not a claim of time- or host-independent testing.
- 16 nonnegative numeric features describing packets, lengths and timing; no addresses, ports, flow IDs or labels used as inputs. Skip nonfinite, missing or negative selected features. Fit log transformation and scaling on the auxiliary set as in Phase 11; remove exact duplicates of selected feature vectors across partitions, favoring development. Stratify development into victim (70%) and auxiliary (30%) partitions.
- The **poisoning detector is frozen** (no refitting, threshold tuning or calibration on CIC). Its independent reference models and the victim logistic IDS are fitted on the target development partitions because raw network feature schemas differ. This is transfer of the corruption detector, not transfer of a pretrained intrusion classifier.
- Reuse the identical Phase 11 evaluation: random and ambiguous simulated training label flips at 10% and 20%, three seeds each, plus a clean control; rank frozen random forest versus original influence and feature-only outlier. Forced 15% review budget evaluates simulated exclusion; no automation or malicious-intent claim. Compare warm-start recovery to fresh retained fitting and oracle exclusion. Test labels are evaluation-only; repeated scenarios are correlated and not 12 independent datasets.

Dataset citation: Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” 4th International Conference on Information Systems Security and Privacy (ICISSP), Portugal, January 2018.

## Results

The 2,000 sampled rows (1,000 development and 1,000 test) contained no invalid selected values. Exact-feature deduplication left 989 development records (693 victim, 296 auxiliary) and 983 test records (583 benign, 400 DDoS).

| Method | Mean poison AUROC | Mean AP | Precision at budget | Recall at budget |
| --- | ---: | ---: | ---: | ---: |
| Frozen Phase 10 forest | .9982 | .9843 | 82.61% | 82.61% |
| Influence | .9353 | .6145 | 63.06% | 63.06% |
| Feature-only outlier | .4927 | .1567 | 12.02% | 12.02% |

The learned detector selected 1,031 of 1,248 corrupted records across repeated scenarios and incorrectly selected 217 legitimate records. In the clean control, every one of the 104 reviewed records was legitimate. Review scores are not calibrated probabilities or proof of intentional poisoning.

| Intrusion metric | Clean baseline | Poisoned (mean) | After learned ranking + recovery (mean) |
| --- | ---: | ---: | ---: |
| Accuracy | 96.95% | 96.10% | 96.29% |
| Attack recall | 99.25% | 97.33% | 99.31% |
| False alarm rate | 4.63% | 4.75% | 5.79% |
| F1 | 96.36% | 95.30% | 95.61% |
| Log loss | .1196 | .2194 | .1506 |

Mean probability disagreement with the oracle poison-only exclusion model fell from .1155 to .0307. Warm-start recovery averaged 3.25 Hessian builds versus 6.83 for fresh retained fitting, with a maximum held-out prediction difference of .000061 and the residual bound <=.002 in all 12 poisoned runs. Hessian counts are work proxies, not measured latency or privacy guarantees.

Compared with [Phase 11 UNSW-NB15](../phase11/README.md), frozen detector AUROC increased from .9346 to .9982. This is evidence on one different dataset sample, not a claim of generalization to all attack types, independent hosts, current malicious traffic, or real poisoned datasets. The CIC classifier's simpler benign-vs-DDoS problem and sampling differences may explain higher results; false alarms increased after recovery despite improved attack recall and log loss. The original labeling and related flows may introduce dataset-specific biases. Forced review is unsafe for automatic deletion, especially clean controls. A learned abstention detector with independent calibration and held-out dataset testing remains future work.
