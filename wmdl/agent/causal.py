"""Causal investigation.

1. GraphPosterior: exact Bayesian posterior over all DAGs, ASSUMING no hidden common causes. Interventions remove a node's own mechanism from the likelihood.
2. audit_pairs: assumption-light tests per ordered pair, separating association, intervention effect, hidden confounding and unidentifiable relations.
"""
import itertools
import numpy as np
from scipy.special import gammaln
from scipy import stats

_cache = {}


def all_dags(n):
    """Adjacency tensor of every DAG on n nodes as parent-set codes: int array [G, n]."""
    if n in _cache: return _cache[n]
    sets = [[sum(1 << j for j in s) for k in range(n) for s in itertools.combinations([j for j in range(n) if j != i], k)] for i in range(n)]
    P = np.array(np.meshgrid(*sets, indexing="ij"), dtype=np.int16).reshape(n, -1).T; ok = np.ones(len(P), bool); left = np.full(len(P), (1 << n) - 1)
    for _ in range(n):  # repeatedly remove nodes with no remaining parents
        for i in range(n):
            free = ((P[:, i] & left) == 0) & ((left >> i) & 1 == 1); left = np.where(free, left & ~(1 << i), left)
    _cache[n] = P[left == 0]; return _cache[n]


def _lgamma_multi(a, l): return l * (l - 1) / 4 * np.log(np.pi) + sum(gammaln(a - j / 2) for j in range(l))


class GraphPosterior:
    """Uses the BGe score (Geiger & Heckerman), which is score-equivalent: passive data alone can never favour one member of a
    Markov-equivalence class. Any preference for a direction must therefore come from interventions (or v-structures)."""

    def __init__(self, n):
        self.n, self.G = n, all_dags(n); self.am, self.aw, self.t = 1.0, n + 2.0, 0.5; self.X = np.empty((0, n)); self.T = np.empty(0, int); self.refit()

    def add(self, X, target=-1): X = np.asarray(X, float); self.X = np.vstack([self.X, X]); self.T = np.r_[self.T, np.full(len(X), target)]

    def refit(self):
        n = self.n; self.score = np.zeros((n, 1 << n)); self.par = {}
        for i in range(n):
            X = self.X[self.T != i]; N = len(X); m = X.mean(0) if N else np.zeros(n); R = self.t * np.eye(n) + (X - m).T @ (X - m) + N * self.am / (N + self.am) * np.outer(m, m); ml = np.zeros(1 << n)
            for s in range(1, 1 << n):
                ix = [j for j in range(n) if s >> j & 1]; l = len(ix); a0 = self.aw - n + l
                ml[s] = -N * l / 2 * np.log(np.pi) + l / 2 * np.log(self.am / (N + self.am)) + _lgamma_multi((N + a0) / 2, l) - _lgamma_multi(a0 / 2, l) + a0 / 2 * l * np.log(self.t) - (N + a0) / 2 * np.linalg.slogdet(R[np.ix_(ix, ix)])[1]
            for s in range(1 << n):
                if s >> i & 1: continue
                self.score[i, s] = ml[s | 1 << i] - ml[s]; ix = [j for j in range(n) if s >> j & 1]; w = np.linalg.solve(R[np.ix_(ix, ix)], R[ix, i]) if ix else np.zeros(0)
                self.par[i, s] = (np.r_[m[i] - w @ m[ix], w], max(R[i, i] - w @ R[ix, i], 1e-9) / (N + self.aw - n + len(ix) + 1))
        lp = sum(self.score[i, self.G[:, i]] for i in range(n)); self.p = np.exp(lp - lp.max()); self.p /= self.p.sum(); return self

    def edges(self): return np.array([[self.p[(self.G[:, j] >> i) & 1 == 1].sum() for j in range(self.n)] for i in range(self.n)])
    def map_graph(self): g = self.G[np.argmax(self.p)]; return np.array([[g[j] >> i & 1 for j in range(self.n)] for i in range(self.n)])

    def _moments(self, g, do):
        """Mean and covariance of the variables implied by graph g with fitted mechanisms, under do=(var,value) or None."""
        n = self.n; B, c, v = np.zeros((n, n)), np.zeros(n), np.zeros(n)
        for i in range(n):
            if do and do[0] == i: c[i], v[i] = do[1], 1e-9; continue
            m, s2 = self.par[i, int(g[i])]; c[i], v[i] = m[0], s2; B[i, [j for j in range(n) if g[i] >> j & 1]] = m[1:]
        A = np.linalg.inv(np.eye(n) - B); return A @ c, A @ np.diag(v) @ A.T

    def info(self, do, rng, top=24, S=400):
        """Expected information gain (nats) about WHICH graph is true from one sample under `do`, by Monte Carlo over the leading graphs."""
        o = np.argsort(-self.p)[:top]; o = o[self.p[o] > 1e-4]; w = self.p[o] / self.p[o].sum()
        if len(o) < 2: return 0.0
        keep = [i for i in range(self.n) if not do or i != do[0]]; M, C = [], []
        for g in o: m, c = self._moments(self.G[g], do); M.append(m[keep]); C.append(c[np.ix_(keep, keep)] + 1e-9 * np.eye(len(keep)))
        ch = [np.linalg.cholesky(c) for c in C]; z = rng.choice(len(o), S, p=w); e = rng.normal(size=(S, len(keep))); x = np.array([M[k] + ch[k] @ e[s] for s, k in enumerate(z)])
        ll = np.stack([-0.5 * (np.linalg.solve(ch[k], (x - M[k]).T) ** 2).sum(0) - np.log(np.diag(ch[k])).sum() for k in range(len(o))], 1)
        a = ll + np.log(w); mx = a.max(1); return float(np.mean(ll[np.arange(S), z] - mx - np.log(np.exp(a - mx[:, None]).sum(1))))


def choose_intervention(post, spec, strategy, rng):
    t = spec["touchable"]
    if strategy == "random": return int(rng.choice(t)), float(rng.choice([-2.0, 2.0]))
    if strategy == "uncertainty":  # touch the variable whose incident edges are least certain
        E = np.clip(post.edges(), 1e-9, 1 - 1e-9); H = -(E * np.log(E) + (1 - E) * np.log(1 - E)); return max(t, key=lambda i: H[i].sum() + H[:, i].sum() + 1e-6 * rng.random()), 2.0
    if strategy == "infogain": s = 2.0 if rng.random() < .5 else -2.0; return max(t, key=lambda i: post.info((i, s), rng)), s
    raise ValueError(strategy)


def _slope(y, X):
    """OLS of y on [X, 1]; returns first coefficient, s.e."""
    D = np.c_[X, np.ones(len(y))]; Li = np.linalg.pinv(D.T @ D); b = Li @ D.T @ y; r = y - D @ b; return b[0], np.sqrt(max(r @ r, 1e-12) / max(len(y) - D.shape[1], 1) * Li[0, 0])


def audit_pairs(obs, do, spec, alpha=0.01):
    """obs: [N,n] passive data; do: {i: (values, samples)} randomized manipulations of i.
    Returns per-pair dict: associated, effect i->j (True/False/None = cannot tell), hidden confounding (True/False/None)."""
    n = spec["n"]; obs = np.asarray(obs); eff = {}; m = n * (n - 1)
    for i in range(n):
        for j in range(n):
            if i == j: continue
            if i not in do: eff[i, j] = None; continue
            b, s = _slope(do[i][1][:, j], do[i][0][:, None]); eff[i, j] = (b, s, 2 * stats.norm.sf(abs(b / s)) < alpha / m)
    anc = {i: [k for k in range(n) if k != i and eff[k, i] and eff[k, i][2]] for i in range(n)}; blind = [i for i in range(n) if i not in do]; out = {}
    for i in range(n):
        for j in range(i + 1, n):
            r, p = stats.pearsonr(obs[:, i], obs[:, j]); e1, e2 = eff[i, j], eff[j, i]; conf = None
            for a, b, e in ((i, j, e1), (j, i, e2)):  # treat a as the putative cause: needs do(a), and b must not cause a
                back = eff[b, a]
                if e is None or (back is not None and back[2]): continue
                if back is None and b in blind: continue
                S = [k for k in anc[a] if k != b]; bo, so = _slope(obs[:, b], np.c_[obs[:, a], obs[:, S]]); z = (bo - e[0]) / np.hypot(so, e[1]); hit = 2 * stats.norm.sf(abs(z)) < alpha / m
                if any(k in blind for k in range(n) if k not in (a, b)) and hit: hit = None  # an untouchable variable could be the open back-door
                conf = hit if conf is None or hit else conf; break
            out[i, j] = dict(assoc=bool(p < alpha / m), r=float(r), ij=None if e1 is None else bool(e1[2]), ji=None if e2 is None else bool(e2[2]), conf=conf)
    return out, eff
