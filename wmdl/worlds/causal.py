"""World B: random linear-Gaussian structural causal model with optional latent confounders and untouchable variables."""
import numpy as np


class CausalWorld:
    kind = "causal"

    def __init__(self, seed, n=5, p_edge=0.4, latents=0, untouchable=0):
        r = np.random.default_rng([seed, 21]); order = r.permutation(n); W = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                if r.random() < p_edge: W[order[i], order[j]] = r.choice([-1, 1]) * r.uniform(0.5, 1.5)
        L = np.zeros((latents, n))
        for l in range(latents):
            i, j = r.choice(n, 2, replace=False); L[l, i], L[l, j] = r.choice([-1, 1], 2) * r.uniform(0.9, 1.5, 2)
        self.W, self.L, self.order, self.sd = W, L, order, r.uniform(0.5, 1.0, n)
        self.fixed = sorted(r.choice(n, untouchable, replace=False).tolist()) if untouchable else []
        self.n, self.rng = n, np.random.default_rng([seed, 22])

    def spec(self):
        return dict(kind="variables", n=self.n, touchable=[i for i in range(self.n) if i not in self.fixed], do_low=-2.0, do_high=2.0)

    def _sample(self, m, do=None, rng=None):
        rng = rng or self.rng; X = np.zeros((m, self.n)); U = rng.normal(size=(m, len(self.L)))
        E = rng.normal(size=(m, self.n)) * self.sd + U @ self.L
        for j in self.order:
            X[:, j] = X @ self.W[:, j] + E[:, j]
            if do is not None and do[0] == j: X[:, j] = do[1]
        return X

    def observe(self, m): return self._sample(int(m)).tolist()

    def intervene(self, var, value, m):
        if var in self.fixed: raise PermissionError("variable cannot be manipulated")
        return self._sample(int(m), (int(var), np.clip(value, -2, 2))).tolist()

    # evaluator side
    def truth(self): return dict(W=self.W.tolist(), sd=self.sd.tolist(), L=self.L.tolist(), order=self.order.tolist(), fixed=self.fixed)

    def test_do(self, var, value, m, seed): return self._sample(m, (var, value), np.random.default_rng(seed)).tolist()

    def test_obs(self, m, seed): return self._sample(m, None, np.random.default_rng(seed)).tolist()
