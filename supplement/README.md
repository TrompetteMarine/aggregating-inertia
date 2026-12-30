# Online Supplement

Supplement to

> Gabriel L. S. Bontemps, **Critical Transitions in Mean-Field Systems with Lumpy State Revision: Stability Boundaries,
> Critical Slowing Down, and the Limits of Event-Based Observation**, manuscript, December 2026,

the statistical-physics version of the paper that this repository computes. It holds what the manuscript leaves out.
The same text is typeset in [`supplement.pdf`](supplement.pdf).

| Part | Contents |
|---|---|
| [S1. Proofs](01_proofs.md) | proofs of Lemmas 1 to 6 and of Propositions 1, 2, 3, 4 and 6; all moments of the response kernel (Lemma S1) |
| [S2. Partial resets](02_partial_resets.md) | observational equivalence when a reset does not return the state to the origin (Proposition S1), with its proof |
| [S3. The symmetric state](03_symmetric_state.md) | cycles under a partial reset, the killing and reinjection terms, and the stationary law and kernel of the reference system (Figures S1 to S3) |
| [S4. Numerical methods](04_numerical_methods.md) | the cycle solver, the stationary solver and the one-dimensional solver |
| [S5. Validation](05_validation.md) | exact values, comparison of the solvers, Monte Carlo simulation |
| [S6. Designs and robustness](06_designs_and_robustness.md) | parameter designs, the stability scan over 360 systems, other hidden clocks (Table S1), ranges and direction of the unidentified parts |

Numbers that begin with S refer to this supplement; all other numbers refer to the manuscript, which proves
Theorems 1 to 4 and Propositions 5, 7 and 8. The part of Section 3 that is checked in Lean 4 is described in
[`lean/README.md`](../lean/README.md); Theorems 1 and 2 and Propositions 1 and 3 have the same numbers in both versions
of the paper. The Monte Carlo values in S5 are those of the reference pipeline; the
[main README](../README.md#how-it-was-checked) gives the engine's own values, which agree within sampling error.

## Names in the code

The code and the main README use the vocabulary of the economics version.

| Manuscript | Code and main README |
|---|---|
| state, reset, jump | assessment, completion, revision |
| cycle | episode |
| resetting rate or rule | hazard, completion rule |
| gated clock, clock variable, dead band | pausing (processing) clock, processing, band |
| restoring force | pull towards the anchor |
| force | push |
| coupling function, coupling strength | social rule, gain |
| symmetric state | consensus |
| continuous, discontinuous transition | slow shift, tip |
| hysteresis | lock-in |
| reference system, system | running economy, economy |

| Manuscript figure | File in `figures/paper` |
|---|---|
| Fig. 1 | `episode.pdf` |
| Fig. 2 | `stability.pdf` |
| Fig. 3 | `population.pdf` |
| Fig. 4 | `record.pdf` |
| Fig. 5 | `magnitudes.pdf` |
| Figures S1, S2, S3 | `trajectory.pdf`, `reinjection.pdf`, `consensus.pdf` |

The files in `figures/paper` carry the labels of the economics version; the data are the same.

## References

1. Q. Cormier, E. Tanré, R. Veltz, Hopf bifurcation in a mean-field model of spiking neurons, *Electronic Journal of Probability* 26 (2021). [doi:10.1214/21-EJP688](https://doi.org/10.1214/21-EJP688)
2. S. Asmussen, *Applied Probability and Queues*, 2nd ed., Springer, New York, 2003.
3. K. Sokolov, Markovization of randomized stopping times, [arXiv:2609.24652](https://arxiv.org/abs/2609.24652), 2026.
4. F. Baccelli, P. Brémaud, *Elements of Queueing Theory: Palm Martingale Calculus and Stochastic Recurrences*, 2nd ed., Springer, Berlin, 2003.
