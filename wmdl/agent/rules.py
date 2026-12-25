"""Bayesian rule induction over an enumerated grammar, jointly with a hypothesis about which switch setting is simply unreliable."""
import itertools
import numpy as np

D = 6
X = (np.arange(2 ** D)[:, None] >> np.arange(D)) & 1


def grammar():
    lits = [(v, s) for v in range(D) for s in (0, 1)]; L = {l: X[:, l[0]] == l[1] for l in lits}; nm = lambda l: ("x%d" if l[1] else "!x%d") % l[0]; out = {}
    def add(t, name, size): out.setdefault(t.tobytes(), (t, name, size))
    for l in lits: add(L[l], nm(l), 1)
    for a, b in itertools.combinations(lits, 2):
        if a[0] != b[0]: add(L[a] & L[b], f"{nm(a)} & {nm(b)}", 2); add(L[a] | L[b], f"{nm(a)} | {nm(b)}", 2); add(L[a] ^ L[b], f"{nm(a)} ^ {nm(b)}", 2)
    for a, b in itertools.combinations(lits, 2):
        for c in lits:
            if len({a[0], b[0], c[0]}) == 3:
                A, B, C_ = L[a], L[b], L[c]
                add(A & B & C_, f"{nm(a)} & {nm(b)} & {nm(c)}", 3); add(A | B | C_, f"{nm(a)} | {nm(b)} | {nm(c)}", 3); add((A & B) | C_, f"({nm(a)} & {nm(b)}) | {nm(c)}", 3); add((A | B) & C_, f"({nm(a)} | {nm(b)}) & {nm(c)}", 3)
    return list(out.values())


_G = None


class RuleAgent:
    def __init__(self, seed=0, slip=0.02):
        global _G
        if _G is None: _G = grammar()
        self.rules = _G; self.T = np.array([g[0] for g in _G]); size = np.array([g[2] for g in _G]); self.flaky = [None] + [(v, s) for v in range(D) for s in (0, 1)]
        F = np.array([np.zeros(64, bool) if f is None else X[:, f[0]] == f[1] for f in self.flaky]); self.F = F
        base = np.where(self.T, 1 - slip, slip); self.P = np.where(F[None], 0.5, base[:, None]).astype(np.float32)  # rule x flaky x config
        cnt = np.bincount(size)[size]; self.lp = (-np.log(cnt) - np.log(3))[:, None] - np.log(len(self.flaky)) + np.zeros((len(size), len(self.flaky))); self.rng = np.random.default_rng([seed, 55]); self.hist = []; self.h = lambda p: -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12)); self.Hf = np.where(F, np.log(2), self.h(np.array(slip))); self.surprise = []

    @property
    def post(self): p = np.exp(self.lp - self.lp.max()); return p / p.sum()
    def predict(self): return np.einsum("rf,rfx->x", self.post, self.P)
    def info(self): p = self.post; return self.h(self.predict()) - p.sum(0) @ self.Hf

    def choose(self, strategy):
        r = 1e-6 * self.rng.random(64)
        if strategy == "random": return int(self.rng.integers(64))
        if strategy == "greedy": return int(np.argmax(self.predict() + r))
        if strategy == "uncertainty": return int(np.argmax(self.h(self.predict()) + r))
        if strategy == "infogain": return int(np.argmax(self.info() + r))
        raise ValueError(strategy)

    def update(self, x, y):
        q = self.predict()[x]; self.surprise.append((-np.log(q if y else 1 - q), self.h(q), q)); self.lp += np.log(np.where(y, self.P[:, :, x], 1 - self.P[:, :, x])); self.lp -= self.lp.max(); self.hist.append((x, y))

    def verdict(self): return self.post.sum(1) @ self.T >= 0.5
    def top(self, k=5): p = self.post.sum(1); o = np.argsort(-p)[:k]; return [(self.rules[i][1], float(p[i])) for i in o]

    def misfit(self):
        """z-score of realised minus expected log-loss under the agent's own predictions. Large = no rule in the grammar explains the data."""
        s = np.array(self.surprise); v = (s[:, 2] * (1 - s[:, 2]) * np.log(s[:, 2] / (1 - s[:, 2])) ** 2).sum(); return float((s[:, 0] - s[:, 1]).sum() / np.sqrt(v + 1e-9))
