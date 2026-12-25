# Architecture

## Isolation
`open_world(kind, seed)` forks a server process and returns `(AgentPort, Evaluator)`. Each has its own pipe with its own whitelist of calls (`worlds/server.py`). The agent pipe rejects anything beyond `spec`, `reset`, `step`, `observe`, `intervene` and `query`, and cannot choose a reset state. `tests/test_isolation.py` enforces this and parses the agent package to confirm it never imports `worlds` or `evalkit`. The design prevents accidental leakage; it is not a security boundary against hostile code on the same machine.

The oracle is a separate C file (`worlds/oracle.c`), loaded only by `evalkit`.

## What the agent is told
World A: observations are positions and velocities, positions are bounded, and the candidate feature families are lagged action, velocity, speed times velocity, constant, and 25 radial bumps. World B: variables are linear-Gaussian. World C: polynomial growth and filtered-effort features. World D: a grammar of rules with up to three literals. It is never told parameters, delays, graphs, rules, or which families apply.

## Learning loop
`agent/control.py:learn` runs: choose an experiment, predict, act, compare, update, re-plan.

| Role | Code |
|---|---|
| Internal state and memory | `models.Memory` |
| Competing hypotheses, exact evidence | `models.BayesBank` |
| Second model family | `models.NeuralEnsemble` |
| Expected information gain | `kernels.c:info_gain` |
| Goal-directed planning | `control.Planner`, `kernels.c:cem` |
| Graph posterior, confounding audit | `causal.py` |
| Rule induction | `rules.py` |
| Failure detection and diagnosis | `monitor.py` |

Information gain about coefficients is the exact log-determinant along the imagined trajectory. The term for telling hypotheses apart is a pairwise-KL approximation summed over steps and capped at the current hypothesis entropy.

For one step ahead in a linear model with constant noise, information gain and predictive variance rank actions identically. The strategies differ only because `infogain` looks 15 steps ahead, or because noise varies (world D).

## Determinism
Every random stream is seeded from the world seed. Raw results are keyed by a hash of their configuration; changing code alone does not invalidate the cache, so use `--force`. Kernels are compiled with `-march=native -ffast-math`, so results repeat exactly on one machine but may differ in the last digits, and occasionally in a planner's choice, on another CPU.
