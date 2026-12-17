To: soatto@ucla.edu
Subject: replication of Information Dropout came out inconclusive, one question

Dear Professor Soatto,

I replicate rejected ICLR 2017 papers at small scale, CPU-only and fixed-seed, at github.com/Kulraj69/rejected-papers-revival. Information Dropout is row 11 there and it is the one I could not settle.

On a synthetic occlusion task with a width-256 encoder, binary dropout gave the smallest occlusion drop (0.427 to 0.385). Information dropout landed between plain dropout and no dropout, and the learned noise rate stayed near its initialisation (about 0.37) across beta from 0.01 to 20. My implementation trains the noise through the reparameterised path with the beta term on the KL, so either the mechanism is not being trained at my scale or I have the parameterisation wrong. I have flagged the row as inconclusive rather than as a null.

If you have a moment, is the intended training signal for the noise rate the reparameterised gradient alone, or does the paper rely on the rate being driven by the beta-weighted KL term separately? Getting that right would let me either reproduce the effect or report a clean null.

Kulraj Singh
QualiaBits
