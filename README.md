# Rejected Papers Revival

Independent replications of under-cited and rejected ICLR 2017 submissions (source pool: the PeerRead dataset). Every experiment is CPU-only numpy so anyone can re-run in minutes. Honest results: replications, nulls, and boundary cases, exactly as they came out.

## Results (as of Dec 17, 2026)

A cross-row synthesis of all nineteen rows, including why the failures failed and what the runs do not show, is in [SYNTHESIS.md](SYNTHESIS.md).

| # | Paper | Status | Result | Key numbers |
|---|-------|--------|--------|-------------|
| 1 | Regularizing Neural Networks by Penalizing Confident Output Distributions (Pereyra et al.) | rejected ICLR 2017 | **REPLICATES** | MNIST MLP (8k train, 3 seeds), beta=0.5: test acc 0.921 -> 0.937; mean confidence on misclassified examples 0.65 -> 0.35 |
| 1b | Post-hoc extension (temperature scaling) | new | **NUANCE** | Temperature scaling fixes global ECE (0.33 -> 0.06) but partially undoes the error-specific benefit (err-conf 0.34 -> 0.55); error-detection AUC ~0.92 unchanged. Training-time and post-hoc calibration are complementary, not substitutes |
| 2 | Adding Gradient Noise Improves Learning for Very Deep Networks (Neelakantan et al.) | rejected ICLR 2017 | **NULL at this scale** | Deep MLP, 3 seeds: 0.942-0.954 without noise vs 0.939-0.946 with. Likely a regime effect (paper targeted very deep nets), not a contradiction |
| 3 | Neural Data Filter for Bootstrapping SGD (Yang/Tian/Qin/Liu) | rejected ICLR 2017 | **REPLICATES (simplified)** | High-loss 50% filtering reaches 90% acc in 12k samples vs 32k full-data (2.7x less data), final 0.932 vs 0.920; random-filter control plateaus at 0.915 |
| 4 | Chess Game Concepts Emerge under Weak Supervision: Tic-tac-toe (Zhao et al.) | rejected ICLR 2017 | **REPLICATES** | All 4,520 states, minimax outcome labels only. Linear probes on hidden layer: immediate win 83% (chance 51%), opponent threat 84% (72%). The move-count number in the first version of this row was a badly posed target and is withdrawn; see 4c |
| 4b | Connect Four extension | new | **DEGRADES** | 6,003 random-playout positions, outcome-only labels: outcome acc only 58%; immediate-win probe 74.8% vs 69.9% chance, threat 69.9% vs 63.6%. Under weak labels, tactical concepts become much harder to decode linearly as game complexity grows |
| 5 | Introducing Active Learning for CNN under the light of Variational Inference | rejected ICLR 2017 | **NULL at this scale** | Entropy-uncertainty acquisition never beats random on MNIST (retrained MLP, 200 -> 1000 labels, 2 seeds): 0.814/0.813 vs random 0.845/0.859 at 1000 labels |
| 6 | Learning Disentangled Representations in Deep Generative Models | rejected ICLR 2017 | **REPLICATES** | Synthetic shapes (4 factors), VAE disentanglement gap: beta 0.5 -> 0.055, beta 1.0 -> 0.063, beta 4.0 -> 0.173; factor informativeness 0.39 -> 0.58 |

| 7 | Prototypical Networks for Few-shot Learning (Snell et al.) | rejected ICLR 2017 | **NULL at this scale** | MNIST split-class few-shot (train digits 0-4, test 5-9), 6,000 episodes, 3 seeds: 1-shot 0.43-0.47 vs pixel 1-NN 0.50; 5-shot 0.60-0.64 vs pixel 1-NN 0.72. The learned embedding never beats raw-pixel distance - 5 training classes and a 2-layer MLP is a much thinner episodic signal than the paper's regime (1,200 Omniglot characters, deep convnet). Regime note, not a refutation: the paper was later vindicated (9,000+ citations) |
| 8 | An Analysis of Feature Regularization for Low-shot Learning | rejected ICLR 2017 | **REPLICATES (benefit), explanation NUANCE** | MNIST base 0-4 -> novel 5-9 nearest-class-mean episodes (50 eps, 3 seeds): feature-norm penalty 1-shot 0.465-0.496 vs 0.436-0.456 baseline, 5-shot 0.647-0.683 vs 0.600-0.632. The transfer benefit replicates. But the paper's "centering effect" explanation does not hold at this scale: the norm penalty raises the within/between-class variance ratio (less centered, 272 -> 311) yet transfers best, while an explicit center penalty (more centered, 214) helps less |
| 9 | Low-rank passthrough neural networks | rejected ICLR 2017 | **REPLICATES (simplified)** | 20-block residual MLP (width 64, MNIST 8k/1k, Adam, 3 seeds): full-rank blocks 0.914 mean acc (81,920 block params) vs rank-8 factorized 0.901 (20,480, 4.0x fewer) vs rank-8+diagonal 0.904 (21,760). State size decouples from parameter count at ~1 accuracy point, matching the paper's claim at small scale |
| 1c | Confident penalty, paired seed check | new | **GAIN HOLDS, CALIBRATION BREAKS** | 6 seeds, beta 0.0 vs 0.5 paired on the same init: test acc 0.9215 -> 0.9355, diff +0.0140, bootstrap CI95 [+0.0117, +0.0160], same sign in 6/6 seeds. Error confidence 0.654 -> 0.344, CI95 [-0.319, -0.301]. But overall ECE gets much worse, 0.018 -> 0.330, CI95 [+0.309, +0.317]: the penalty buys lower confidence on errors by making every prediction under-confident. That is why 1b's temperature scaling has room to undo the error-specific gain |
| 4c | Tic-tac-toe probes, seed variance and an input-space control | new | **HOLDS for tactical concepts, WITHDRAWS move count** | 6 seeds, 70/30 split, hidden-layer probe vs a logistic probe on the raw 27-dim input encoding: immediate win 0.823 (CI 0.818-0.827) vs input 0.687, chance 0.521; opponent threat 0.848 (0.845-0.851) vs input 0.764, chance 0.711. Hidden beats input in 6/6 seeds for both. Center control and "late game (5+ moves)" are 1.000 from the raw input as well, so they are not evidence of emergence. With a properly posed binary target, the move-count claim from row 4 does not survive: it was decodable from the input all along |
| 10 | #Exploration: A Study of Count-Based Exploration for Deep RL | rejected ICLR 2017 | **NULL / NEGATIVE at this scale** | Enumerated gridworld with a tabular Q-learner, 225 states: plain baseline reaches the goal first at episode 64 with 0.58 success and 211/225 states visited. A count bonus with beta 0.001-0.10 never reaches the goal at all, and the learned policy is identical for every beta because Q is linear in the bonus. A first-visit novelty bonus does work (first goal episode 100, 0.99 success), so the failure is specific to count-based scaling in this setting |
| 11 | Information Dropout: Learning by Noise | rejected ICLR 2017 | **INCONCLUSIVE, implementation-limited** | Synthetic occlusion task with a width-256 encoder: binary dropout gives the smallest occlusion drop, 0.427 -> 0.385. Information dropout lands between plain dropout and no dropout, and the learned noise stays near its initialisation (~0.37) for beta 0.01-20, so the mechanism the paper describes is probably not being trained here. Reported as inconclusive rather than as a replication or a null |
| 12 | Trained Ternary Quantization (Zhu et al.) | rejected ICLR 2017 | **MECHANISM REPLICATES, "LITTLE DEGRADATION" DOES NOT at this scale** | MNIST MLP (8k train, 20 epochs, 3 seeds), ternary weights {-a,0,+b} with trained scales, Delta=0.7*mean|W|: full precision 0.932 vs ternary 0.907, delta -0.026, same sign 3/3 seeds (-0.021 to -0.032). Curves plateau, so this is not an under-training artifact. Storage: 56% nonzero, ~16x smaller (2-bit weights + 4 floats). The method trains cleanly and compresses as advertised; the 2.6-point accuracy cost is small in absolute terms but is not the near-zero degradation the paper reports at ResNet/AlexNet scale |
| 13 | DSD: Dense-Sparse-Dense Training (Han et al.) | rejected ICLR 2017 | **NULL at this scale** | Equal-budget control on the same MNIST MLP: dense 14 epochs 0.926 vs DSD 6 dense + 4 sparse (50% pruned) + 4 re-dense 0.921, delta -0.005, same sign 3/3 seeds (-0.004 to -0.006). Best-in-flow comparison gives the same picture (0.929 vs 0.924). Pruning 50% of the weights and re-densifying does not buy accuracy back over simply training dense for the same number of epochs - consistent with the paper's gains needing large over-parameterized ImageNet-scale models |
| 14 | Nonparametric Neural Networks | rejected ICLR 2017 | **DOES NOT HOLD at this scale: growth underperforms a fixed net of the same final size** | MNIST MLP, 24 epochs, 3 seeds, SGD+momentum (the paper's AdaRad is not implemented - stated, not papered over). Fixed widths: 8 -> 0.842, 32 -> 0.931, 88 -> 0.943, 128 -> 0.948, 256 -> 0.948. Growth with a conservative stopping rule reached 24-32 units and 0.888. Growth on every second epoch reached 88 units and 0.921. At the same final size, fixed beats grown by 2.2 points (0.943 vs 0.921), 3/3 seeds. Growth does beat the size it started from, so the mechanism runs; it just does not substitute for a size search here. The missing optimizer and the momentum reset at each growth are the most likely causes, and that is a limitation of this replication rather than a refutation |
| 15 | Optimal Binary Autoencoding with Pairwise Correlations | rejected ICLR 2017 | **REPLICATES in the narrow sense: the convex correlation decoder beats joint SGD** | Binarised MNIST (784 bits, 8k train, 3 seeds), bit error rate on held-out images. Correlation-fit decoder with an alternating encoder step against joint straight-through SGD: k=16 0.087 vs 0.126 (delta -3.9 points), k=32 0.071 vs 0.090 (-1.9), k=64 0.055 vs 0.071 (-1.6). The gain shrinks as the code grows, which is what the paper's argument predicts. Caveat: the minimax objective itself is not implemented, so this shows the correlation-based convex decoder step helps rather than that the worst-case-optimal claim holds |

## Method notes
- Data: MNIST (idx gzip), synthetic shapes, enumerated tic-tac-toe states, sampled Connect Four random-playout positions.
- Every run is fixed-seed and self-contained; each script writes its own `*_results.json`.
- Rows 1c and 4c report bootstrap confidence intervals over seeds, plus an input-space control in 4c, because a single-seed number is not a result.
- Nulls are reported as measured, with the most likely regime explanation; none is claimed as a refutation of the original paper.

## Files
- `confpen_repro.py`, `confpen_posthoc.py`, `confpen_ci.py` - rows 1, 1b, 1c
- `gradnoise_repro.py`, `gradnoise_deep.py` - row 2
- `ndf_repro.py` - row 3
- `ttt_repro.py`, `c4_repro.py`, `ttt_ci.py` - rows 4, 4b, 4c
- `al_repro.py` - row 5
- `protonet_repro.py` - row 7
- `disent_repro.py` - row 6
- `featreg_repro.py` - row 8
- `lrpt_repro.py` - row 9
- `countexp_repro.py` - row 10
- `infodrop_repro.py` - row 11
- `ttq_repro.py` - row 12
- `dsd_repro.py` - row 13
- `npnn_repro.py` - row 14
- `bin_ae_repro.py` - row 15

Maintained by Kulraj Singh. Issues and corrections welcome.
