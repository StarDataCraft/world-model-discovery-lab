# Future research

1. **Separate model from data.** Train the neural ensemble on self-designed experiments, and let ensemble disagreement design them, to split inductive bias from exploration.
2. **Grow the hypothesis space.** The agent can tell that no rule in its language fits, but cannot invent one. Let misfit trigger proposal of new features or grammar rules.
3. **Partial relearning.** After a law change, test which mechanism broke and keep the rest. Full resets were wasteful for mild changes.
4. **Know the family.** Weigh a transferred prior against a fresh one by evidence, so that misleading experience is dropped early.
5. **Richer worlds.** Several interacting bodies with collisions, nonlinear and cyclic causal models, pixels instead of states.
6. **Preregistered replication.** Freeze the code and run on new seeds.
