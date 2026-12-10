# Rejected Papers Revival

Independent replications of under-cited and rejected ICLR 2017 submissions (source pool: the PeerRead dataset). Every experiment is CPU-only numpy so anyone can re-run in minutes. Honest results: replications, nulls, and boundary cases, exactly as they came out.

## Results (as of Dec 10, 2026)

| # | Paper | Status | Result | Key numbers |
|---|-------|--------|--------|-------------|
| 1 | Regularizing Neural Networks by Penalizing Confident Output Distributions (Pereyra et al.) | rejected ICLR 2017 | **REPLICATES** | MNIST MLP (8k train, 3 seeds), beta=0.5: test acc 0.921 -> 0.937; mean confidence on misclassified examples 0.65 -> 0.35 |
| 1b | Post-hoc extension (temperature scaling) | new | **NUANCE** | Temperature scaling fixes global ECE (0.33 -> 0.06) but partially undoes the error-specific benefit (err-conf 0.34 -> 0.55); error-detection AUC ~0.92 unchanged. Training-time and post-hoc calibration are complementary, not substitutes |
| 2 | Adding Gradient Noise Improves Learning for Very Deep Networks (Neelakantan et al.) | rejected ICLR 2017 | **NULL at this scale** | Deep MLP, 3 seeds: 0.942-0.954 without noise vs 0.939-0.946 with. Likely a regime effect (paper targeted very deep nets), not a contradiction |
| 3 | Neural Data Filter for Bootstrapping SGD (Yang/Tian/Qin/Liu) | rejected ICLR 2017 | **REPLICATES (simplified)** | High-loss 50% filtering reaches 90% acc in 12k samples vs 32k full-data (2.7x less data), final 0.932 vs 0.920; random-filter control plateaus at 0.915 |
| 4 | Chess Game Concepts Emerge under Weak Supervision: Tic-tac-toe (Zhao et al.) | rejected ICLR 2017 | **REPLICATES** | All 4,520 states, minimax outcome labels only. Linear probes on hidden layer: immediate win 83% (chance 51%), opponent threat 84% (72%), move count 82% (30%) |
| 4b | Connect Four extension | new | **DEGRADES** | 6,003 random-playout positions, outcome-only labels: outcome acc only 58%; immediate-win probe 74.8% vs 69.9% chance, threat 69.9% vs 63.6%. Under weak labels, tactical concepts become much harder to decode linearly as game complexity grows |
| 5 | Introducing Active Learning for CNN under the light of Variational Inference | rejected ICLR 2017 | **NULL at this scale** | Entropy-uncertainty acquisition never beats random on MNIST (retrained MLP, 200 -> 1000 labels, 2 seeds): 0.814/0.813 vs random 0.845/0.859 at 1000 labels |
| 6 | Learning Disentangled Representations in Deep Generative Models | rejected ICLR 2017 | **REPLICATES** | Synthetic shapes (4 factors), VAE disentanglement gap: beta 0.5 -> 0.055, beta 1.0 -> 0.063, beta 4.0 -> 0.173; factor informativeness 0.39 -> 0.58 |

| 7 | Prototypical Networks for Few-shot Learning (Snell et al.) | rejected ICLR 2017 | **NULL at this scale** | MNIST split-class few-shot (train digits 0-4, test 5-9), 6,000 episodes, 3 seeds: 1-shot 0.43-0.47 vs pixel 1-NN 0.50; 5-shot 0.60-0.64 vs pixel 1-NN 0.72. The learned embedding never beats raw-pixel distance - 5 training classes and a 2-layer MLP is a much thinner episodic signal than the paper's regime (1,200 Omniglot characters, deep convnet). Regime note, not a refutation: the paper was later vindicated (9,000+ citations) |
| 8 | An Analysis of Feature Regularization for Low-shot Learning | rejected ICLR 2017 | **REPLICATES (benefit), explanation NUANCE** | MNIST base 0-4 -> novel 5-9 nearest-class-mean episodes (50 eps, 3 seeds): feature-norm penalty 1-shot 0.465-0.496 vs 0.436-0.456 baseline, 5-shot 0.647-0.683 vs 0.600-0.632. The transfer benefit replicates. But the paper's "centering effect" explanation does not hold at this scale: the norm penalty raises the within/between-class variance ratio (less centered, 272 -> 311) yet transfers best, while an explicit center penalty (more centered, 214) helps less |
| 9 | Low-rank passthrough neural networks | rejected ICLR 2017 | **REPLICATES (simplified)** | 20-block residual MLP (width 64, MNIST 8k/1k, Adam, 3 seeds): full-rank blocks 0.914 mean acc (81,920 block params) vs rank-8 factorized 0.901 (20,480, 4.0x fewer) vs rank-8+diagonal 0.904 (21,760). State size decouples from parameter count at ~1 accuracy point, matching the paper's claim at small scale |

| 10 | #Exploration: A Study of Count-Based Exploration for Deep RL (Tang et al.) | rejected ICLR 2017 (later NIPS 2017) | **NULL / NEGATIVE at this scale** | 15x15 two-room gridworld, single corridor, sparse +1 goal, tabular Q-learning (epsilon 0.10), 5 seeds: the epsilon-greedy baseline first reaches the goal at episode 64 and ends at 0.58 success over the last 50 episodes; a count bonus beta/sqrt(N(s)) never reaches the goal in 400 episodes at any beta in 0.001-0.10, and covers fewer states (114 vs 211 of 225). Q is linear in beta while the only reward is the bonus, so the greedy policy is identical for every beta: it loiters in low-count states instead of travelling. A first-visit novelty bonus does help (first goal at episode 100, 0.99 success). A boundary condition on count-based exploration in tabular settings, not a refutation of the paper's hashed high-dimensional regime |
| 11 | Information Dropout: Learning Optimal Representations Through Noisy Computation (Achille & Soatto) | rejected ICLR 2017 | **INCONCLUSIVE at this scale** | MNIST (6k train), MLP 784-H-10, 8x8 white-patch occlusion at test, 2 seeds. Binary dropout gave the smallest occlusion drop (width 256: 0.427 -> 0.385; width 64: 0.392 -> 0.358); information dropout sat between dropout and no regularization (0.417 and 0.388) with flat clean accuracy. The learned per-unit noise stayed at its initialization (~0.37) for beta from 0.01 to 20, so the adaptive-noise mechanism never engaged in this numpy implementation. Implementation-limited null, not a test of the paper's convnet / Cluttered-MNIST regime |

## Astrophysics section (new, Dec 9, 2026)
Contested exoplanet claims re-run on free NASA data (Exoplanet Archive, Kepler light curves from MAST), CPU only. Details, figures and exact commands: `astro/README.md`. Why these papers: `astro/DECISIONS.md`.

| # | Paper | Result |
|---|-------|--------|
| A1 | Kepler autovetter random forest (McCauliff et al. 2015) | **REPLICATES** planet-vs-rest error (2.94-2.99% vs 2.81%); 3-class error does not (11.4% vs 5.85%); a logistic regression gets 3.71% |
| A2 | "Peas in a pod" is detection bias (Zhu 2020) | **Number replicates, conclusion does not**: S/N-resampling null r = 0.47 vs observed 0.60, 4.7 sd gap; partial r = 0.36 after controlling for detection limits |
| A3 | Kepler-1708 b-i and Kepler-1625 b-i exomoon signals (Kipping et al.), simplified test | 1708: 410 ppm dip, injection FPP 3.9% (claimed 1.0%). 1625: Kepler-only FPP 20%, and very sensitive to the search window |
| A4 | Radius valley slope around low-mass stars (Cloutier & Menou 2020) | **NULL** on sign: low-mass slope in period -0.19 +- 0.05 (mixture) and -0.16 +- 0.09 (gap) vs claimed +0.058 +- 0.022, same sign as FGK (control -0.15 / -0.10 vs published -0.11). Valley centre 1.52 vs claimed 1.54 R_earth replicates |
| A5 | KIC 8462852 faded through the Kepler mission (Montet & Simon 2016), Kepler FFIs | **REPLICATES**: 0.43 +- 0.10 %/yr before BKJD 1100 (claimed 0.341 +- 0.041), 2.2% fast drop, 3.1% total, seen in all 4 orientations; no comparison star has a significant 2%+ drop |
| A6 | Kepler-1708 b-i full photodynamical fit (Pandora, CPU) | **NULL**: 2 ln B = -5.6 to -1.5 over 4 detrendings (a 5th, cosine, capped at 25 min unconverged, -3.6 to -2.5) vs Kipping's +4.95; inside or below Heller & Hippke's -4 to +2.8. Best moon fit is still ~3 R_earth with chi^2 gain ~22 over 2 transits |

## Method notes
- Data: MNIST (idx gzip), synthetic shapes, enumerated tic-tac-toe states, sampled Connect Four random-playout positions, a 15x15 two-room gridworld.
- Every run is fixed-seed and self-contained; each script writes its own `*_results.json`.
- Nulls are reported as measured, with the most likely regime explanation; none is claimed as a refutation of the original paper.

## Files
- `confpen_repro.py`, `confpen_posthoc.py` - rows 1, 1b
- `gradnoise_repro.py`, `gradnoise_deep.py` - row 2
- `ndf_repro.py` - row 3
- `ttt_repro.py`, `c4_repro.py` - rows 4, 4b
- `al_repro.py` - row 5
- `protonet_repro.py` - row 7
- `disent_repro.py` - row 6
- `featreg_repro.py` - row 8
- `lrpt_repro.py` - row 9
- `countexp_repro.py` - row 10
- `infodrop_repro.py` - row 11
- `astro/` - rows A1-A6 (own README, requirements and data fetch scripts)

Maintained by Kulraj Singh. Issues and corrections welcome.
