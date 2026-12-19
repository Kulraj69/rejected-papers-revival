# What fifteen CPU-scale replications of rejected ICLR 2017 papers actually show

Six of eleven replication attempts held. Four failed. One could not be tested properly. That split is the honest headline, and the more useful finding is why it came out that way: the four failures are not evidence that the original papers were wrong. Three of them failed because the effect needs a regime a CPU-only numpy setup cannot reach, and the fourth failed for a reason that is specific to the method being tested and does not generalise to the paper's setting.

Everything below is one person's runs, on one machine, with numbers taken from the `*_results.json` files in this repository. No result here is a refutation of a published paper. At this scale they are boundary tests: they say where an effect stops showing up, not that it does not exist.

## What was run, and whose work it is

All fifteen rows are my runs. None of them is original research. Eleven are attempts to reproduce a claim from a paper that was rejected at ICLR 2017, using my own implementation rather than the authors' code. Four are follow-up experiments I designed myself after a replication raised a question: rows 1b and 1c extend row 1, and rows 4b and 4c extend row 4. Two of those four changed the verdict of the row they extend, which is the reason they exist.

That distinction matters when reading the table: a "replicates" verdict means my implementation reproduced the direction and rough size of someone else's reported effect. It says nothing about novelty.

## The eleven replication attempts

| # | Claim under test | Verdict | Numbers (from that row's results file) |
|---|---|---|---|
| 1 | Penalising confident output distributions improves accuracy | Replicates | 3 seeds, MNIST 8k/1k, hidden 256: 0.916, 0.917, 0.930 without the penalty; 0.933, 0.934, 0.943 with beta 0.5 |
| 2 | Adding gradient noise improves learning in very deep networks | Null at this scale | 5-block MLP, 3 seeds: 0.945, 0.954, 0.945 without noise; 0.939, 0.943, 0.946 with. Shallower 4k run: 0.894, 0.899, 0.901 vs 0.894, 0.895, 0.903 |
| 3 | Training on high-loss examples bootstraps SGD (neural data filter) | Replicates, simplified | 50% high-loss filtering reaches 90% accuracy at 12k samples; full data needs 32k. Final 0.932 and 0.930 vs 0.920 and 0.914. Random-filter control needs 20k and 24k and lands at 0.916 and 0.914 |
| 4 | Game concepts emerge in a network trained on outcomes only (tic-tac-toe) | Replicates | 4,520 states, minimax labels: outcome accuracy 0.781; linear probe on the hidden layer reads immediate win at 0.830 against a 0.515 majority baseline, opponent threat at 0.839 against 0.718 |
| 5 | Uncertainty-based active learning beats random selection | Null at this scale | Retrained MLP, 2 seeds, 200 to 1,000 labels: at 1,000 labels random reaches 0.845 and 0.820, entropy acquisition 0.814 and 0.813 |
| 6 | Beta-VAE trades reconstruction for disentanglement | Replicates | Synthetic 4-factor shapes: disentanglement gap 0.055 at beta 0.5, 0.063 at beta 1.0, 0.173 at beta 4.0; factor informativeness 0.389, 0.420, 0.583 |
| 7 | Learned prototypical embeddings beat pixel distance in few-shot learning | Null at this scale | MNIST base classes 0-4 to novel 5-9, 3 seeds: 1-shot 0.432-0.472 vs pixel nearest-neighbour 0.499-0.506; 5-shot 0.597-0.640 vs 0.717-0.724 |
| 8 | Feature-norm regularisation helps low-shot transfer by centring features | Effect replicates, explanation fails | 1-shot 0.436-0.456 baseline to 0.465-0.496 with the norm penalty; 5-shot 0.600-0.632 to 0.647-0.683. But the within/between-class variance ratio rises from 262-272 to 291-312, i.e. less centred, while an explicit centre penalty (202-214, more centred) helps less |
| 9 | Low-rank passthrough blocks decouple state size from parameter count | Replicates, simplified | 20-block residual MLP, 3 seeds: 0.9143 mean at 81,920 transition parameters; rank-8 factorised 0.9010 at 20,480; rank-8 plus diagonal 0.9037 at 21,760 |
| 10 | A count-based exploration bonus makes sparse-reward RL sample-efficient | Null, and structurally so here | 15x15 two-room grid, tabular Q-learning, 5 seeds: baseline first reaches the goal at episode 64 with 0.576 success and 211 of 225 states visited. Every count bonus (beta 0.001 to 0.10) never reaches the goal and visits 114.2 states. A first-visit novelty bonus does work: first goal at episode 100.2, 0.992 success |
| 11 | Information dropout regularises through multiplicative noise | Inconclusive, implementation-limited | Width-256 encoder, occlusion test: no regulariser loses 0.427 accuracy, binary dropout 0.385, information dropout 0.417. The learned noise stays at 0.3639-0.3671 for beta 0.01 to 0.2, so the mechanism the paper describes was probably never trained |

## The four follow-up experiments

Row 1b asked whether post-hoc temperature scaling can do the same job as the training-time penalty. On a width-256 model with beta 0.5, temperature scaling (fitted T = 0.5) takes expected calibration error from 0.328 to 0.059 and raises error-set confidence from 0.339 to 0.555, while error-detection AUC barely moves, 0.924 to 0.933. So calibration and the error-specific confidence effect are partly separable, and the post-hoc fix recovers global calibration while giving back much of the penalty's error-specific gain.

Row 1c re-ran row 1 with six paired seeds and confidence intervals. The accuracy gain holds: 0.9215 to 0.9355, a paired difference of +0.0140 with a bootstrap 95% interval of [+0.0117, +0.0160], same sign in six of six seeds. Error-set confidence falls 0.654 to 0.344, interval [-0.319, -0.301]. But overall calibration error gets much worse, 0.018 to 0.330, interval [+0.309, +0.317]. The penalty buys lower confidence on mistakes by making every prediction under-confident, which is exactly the room row 1b then fills.

Row 4b scaled the tic-tac-toe result to Connect Four. With 6,003 random-playout positions and outcome-only labels, outcome accuracy falls to 0.581, and the tactical probes collapse toward their baselines: immediate win 0.748 against 0.699 chance, opponent threat 0.699 against 0.636. Under weak labels, linearly decodable tactical concepts get much harder as the game gets more complex.

Row 4c was the correction row. The first version of row 4 reported a move-count probe as evidence of emergence. Re-running it with six seeds and a logistic probe on the raw 27-dimensional input shows the move-count target was decodable from the input all along, so that claim is withdrawn. What survives is narrower and better supported: immediate win 0.823 (interval 0.818-0.827) from the hidden layer against 0.687 from the raw input, and opponent threat 0.848 (0.845-0.851) against 0.764, with the hidden layer ahead in six of six seeds. Centre control and late-game positions are 1.000 from the raw input as well, so they are not evidence of anything learned.

## Why the four failures failed

**The effect needs depth the setup cannot afford.** Row 2's gradient-noise claim comes from very deep highway networks; a five-block MLP trained on 8,000 MNIST images already sits at 0.94-0.95, and adding noise moved it by less than seed variance. This is a regime mismatch, and the row says so rather than claiming a contradiction.

**The baseline is already too good, so there is no headroom.** Row 5's uncertainty sampling loses to random at every budget from 200 to 1,000 labels on MNIST, which is one of the easiest image tasks there is. A two-layer MLP at those budgets is not the setting where active learning earns its keep. Row 7 is the same story from the other side: pixel-space nearest neighbour is a strong baseline on MNIST at 5-way, so a thin episodic signal from five training classes cannot beat it. The paper's regime was 1,200 Omniglot characters and a convnet; this was a 2-layer MLP and five classes.

**The method's own structure can neutralise the variable being tested.** Row 10 is the interesting failure. In tabular Q-learning the exploration bonus is added to the reward and absorbed into Q, so Q stays linear in beta and the greedy policy is identical for every beta from 0.001 to 0.10. All four count-bonus runs produced identical behaviour: 114.2 states visited, never reaching the goal. That is not "count-based exploration doesn't work"; it is "in a tabular learner, scaling the bonus cannot change decisions". The first-visit novelty run, which changes the policy rather than just the scale, does work. The row's negative verdict is about the tabular instantiation, and it is the one failure here that would probably repeat in the paper's own setting if the paper's setting were also tabular.

**The mechanism was never running.** Row 11 is not a null and is labelled inconclusive for that reason. The learned noise parameter stayed within 0.003 of its initialisation across three orders of magnitude of beta, which means the approximation I used for the information-bottleneck penalty was not training the thing under test. Reporting this as a failed replication would have been wrong, and reporting it as a replication would have been worse.

## What the six that held have in common

They were all effects that survive at small scale because the mechanism is cheap and the measurement is direct: an output-distribution penalty (row 1), a data-selection rule (row 3), a linear probe on a hidden layer with an all-states enumeration (row 4), a beta sweep on a synthetic factorised dataset (row 6), a regularisation penalty measured by nearest-class-mean accuracy (row 8), and a parameter-count comparison (row 9). None of them needed a large model, a large dataset, or a long training run to show up.

Two of them still did not come out clean. Row 8's effect replicated while its stated explanation inverted: the penalty that transfers best is the one that makes features less centred, not more. Row 1's effect replicated while a neighbouring property that nobody in the original row was measuring, calibration, got much worse. Both are the kind of result a list of verdicts hides.

## Measurement lessons, in the order I learned them

A single seed is not a result. Row 5's random-selection run scored 0.859 at 900 labels and 0.686 at 1,000 on a different seed, a swing larger than every effect in that row. Rows 1c and 4c exist because of that: paired seeds, bootstrap intervals, and a same-sign check across seeds.

Every positive probe needs an input-space control. Row 4's move-count probe looked like emergence until row 4c ran the same probe on the raw board encoding and got a similar number. The control costs a few lines and it changed a published claim in this repository.

Report the metric the paper claims and one it does not. Row 1c's accuracy gain is real and its calibration cost is real, and only one of those was in the original claim.

Check that the mechanism moved before calling a null. Row 11's learned parameter is the reason that row says "inconclusive" instead of "failed".

## What I would do differently on the sixteenth

Pick the regime before writing the code. For each claim, write down the scale the effect is supposed to need, and if I cannot reach that scale, run the experiment as a labelled boundary test rather than as a replication. Rows 2, 5 and 7 would each have been clearer as "the effect does not appear at this scale, which is smaller than the paper's in these specific ways".

Reject targets with no headroom. If the baseline is already within a point or two of its ceiling on the chosen task, no regulariser, acquisition function or architectural trick has room to show. That rules out most MNIST MLP experiments for small effects, which is most of this repository.

Pre-register the control condition and the mechanism check as part of the run, not as a correction afterwards. Rows 1c, 4c and the noise-std logging in row 11 were all added after the fact, and all three changed what the row could honestly claim.

Treat "the explanation fails while the effect holds" as a first-class outcome. Rows 8 and 1c are the most interesting results here, and neither would have been visible from the original claim's own metric.

## Limits

CPU-only numpy, MNIST subsets of 4,000 to 10,000 images, 2 to 6 seeds per condition, and no per-paper hyperparameter search. Each script runs in seconds to under a minute, which is the point: anyone can re-run these. The cost is that nulls here are boundary tests of an effect's visibility at small scale, not refutations. Where a paper's own regime was much larger, the row says so and the verdict is a regime note.

One correction is worth recording: the header comment in `countexp_repro.py` describes a 30x30 grid with a 0.05 exploration rate and a 400-step cap. The code and the results file both use a 15x15 grid, a 0.10 exploration rate and a 300-step cap, and the numbers above come from the code.

Maintained by Kulraj Singh. Every number in this document is in a `*_results.json` file in this repository, produced by the script named in the README's file list.


## Update 2026-12-17: rows 12-13 (compression-family additions)

Two more rows, both from the same PeerRead ICLR 2017 pool, both compression-motivated.

- **Row 12 (Trained Ternary Quantization)** is the first row here where the *mechanism* clearly works and the *headline claim* does not survive scale-down. Ternary weights with trained scales train without instability and give a real 16x storage reduction; they cost 2.6 accuracy points on an 8k-sample MNIST MLP, and the ternary curves plateau rather than closing the gap with more epochs. That is a smaller penalty than the paper's near-zero, but it is not near-zero, and it appears in 3/3 seeds.
- **Row 13 (DSD)** is a clean null against an equal-budget dense control. The important methodological point: DSD's published gains are compared against a dense baseline that trains the *same* number of epochs, so the fair test here keeps total epochs fixed. Under that control, prune-and-re-densify returns 0.5 points *below* dense, 3/3 seeds. Nothing here contradicts the paper's ImageNet results; it says the regularizing effect needs a model with enough redundancy that 50% pruning is nearly free in the first place.


## Update 2026-12-18: row 14 (nonparametric neural networks)

The interesting thing here is a negative result with a clean control. Growth does what it says mechanically: the network starts at 8 units, gains units when validation stalls, and accuracy rises with each growth. What it does not do is match a fixed network of the same final size. At 88 units the grown net lands 2.2 points below a fixed 88, in all three seeds, and the conservative stopping rule parks it at 24-32 units where a fixed 32 is 4 points better.

Two honest caveats belong with the number. The paper's AdaRad optimizer is not implemented, and each growth resets the momentum buffers, so the grown arms are handicapped in a way the paper's own training is not. This row therefore says "growth as implemented here does not replace a size search", not "the method is wrong". It is the first row in this set where the limitation is on my side of the fence, and it is labelled that way.


## Update 2026-12-19: row 15 (binary autoencoding with pairwise correlations)

A positive result with a small, honest scope. Swapping the decoder update for a closed-form fit on the pairwise correlations between codes and inputs, and alternating that with an encoder step, beat joint straight-through SGD at every code size tested, in all three seeds: 3.9 bit-error points at 16 bits, 1.9 at 32, 1.6 at 64. The shrinking gain with code size is the interesting part, because it is the pattern the paper's argument predicts rather than a number that could come from either arm being badly tuned.

What this row does not show: the paper's actual claim is worst-case optimality from a minimax formulation, and I implemented only the convex decoder step, not the minimax objective. So the row is evidence that the correlation-based step is worth having, not evidence that their guarantee holds.
