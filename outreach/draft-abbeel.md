To: pabbeel@cs.berkeley.edu
Subject: count-based exploration gave a negative result at small scale, asking about the regime

Dear Professor Abbeel,

I replicate rejected ICLR 2017 papers at small scale, CPU-only and fixed-seed, at github.com/Kulraj69/rejected-papers-revival. #Exploration is row 10 and it came out negative, in a way that I think says more about my setting than about the method.

In an enumerated gridworld (225 states) with a tabular Q-learner, the plain baseline reached the goal at episode 64 with 211 of 225 states visited. A count bonus across beta from 0.001 to 0.10 never reached the goal at all, and the learned policy was identical for every beta because Q is linear in the bonus. A first-visit novelty bonus did work in the same setup (first goal at episode 100, 0.99 final success), so the failure is specific to how the count bonus scales in a tabular learner.

My reading is that the count bonus needs function approximation for the count to carry information, and a tabular agent makes it degenerate. If that is right, or if I have mis-set the bonus, a one-line note would help me record the row correctly.

Kulraj Singh
QualiaBits
