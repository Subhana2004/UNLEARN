# Phase 8 — Neural network backdoor investigation and removal

A controlled synthetic experiment, designed for defensive research. The model is a small trainable neural network (8 hidden tanh units, binary output). It is not a general backdoor detector and does not operate on external systems.

## Method
- Train the victim on 600 synthetic training records and a separate reference neural network on 240 trusted synthetic records.
- Cluster each observed class's hidden-layer activations using k-means with five seeded restarts. Rank clusters by mean label disagreement from the independently learned reference. Neither the clusterer nor the scorer sees the simulated corruption IDs.
- A person selects a cluster; no score threshold automatically declares an attack or removes data. In the reproducible benchmark only, select the highest-ranked cluster to measure results.
- Warm-start fine-tuning on retained data updates the original neural network. Compare against a fresh model on the same retained records and a clean-original reference. Both fine-tuning and fresh training use 220 epochs: no speedup is claimed. This is approximate model repair, not certified removal.
- Evaluate clean accuracy and shortcut-induced target-class error on a separate test population of 300 records (the challenge is derived from held-out source-class rows). Ground-truth IDs are used only for evaluation.

Activation clustering is an established defensive research technique: Chen et al., [Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering](https://arxiv.org/abs/1811.03728). This prototype uses a trusted reference model for ranking and does not reproduce that paper's complete method.

## Reproduce
```bash
node phase8/evaluate.cjs
node tests/backdoor.test.cjs
```
[Raw results](results.json) · [Evaluation](evaluate.cjs)

Five fixed-seed trials (83–87), 90 corrupted training records per run:

| Metric | Mean |
|---|---:|
| Challenge error before repair | 97.40% |
| Challenge error after repair | 0.42% |
| Clean test accuracy before | 95.67% |
| Clean test accuracy after | 99.27% |
| Cluster precision | 94.84% |
| Cluster recall | 99.78% |

The clean negative control has no simulated corruptions: its highest-ranked cluster has 77 legitimate records, and forced removal worsens clean accuracy from 99% to 98%. This shows why model-derived rankings alone are not proof of malicious intent. The UI allows manual selection and does not automatically remove a cluster. These five synthetic seeds do not validate real backdoor defense. Trusted independent reference availability, more realistic benchmarks, richer architectures, independent privacy tests and certified erasure remain open issues. Original copies are held in memory to measure forgetting.
