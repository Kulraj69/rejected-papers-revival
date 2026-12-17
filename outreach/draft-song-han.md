To: songhan@mit.edu
Subject: small-scale replications of DSD and Trained Ternary Quantization

Dear Professor Han,

I run independent replications of rejected ICLR 2017 papers, CPU-only and fixed-seed, published openly at github.com/Kulraj69/rejected-papers-revival. Two of your papers are in the set and I wanted to send the results rather than ask for anything.

DSD: on an MNIST MLP with an equal-epoch dense control, prune 50% then re-densify came out 0.5 points below plain dense training, same direction in 3 of 3 seeds. My read is that the regularization gain needs a model with enough redundancy that 50% pruning is nearly free, which an MLP on 8k samples does not have.

Trained ternary quantization: the mechanism trains cleanly and gives a real 16x storage reduction, but it cost 2.6 accuracy points at this scale, and the ternary curves plateau rather than closing the gap.

Both write-ups, with scripts and raw results, are in the repository under rows 12 and 13. If the small-scale regime is the wrong place to look, I would value a one-line correction.

Kulraj Singh
QualiaBits
