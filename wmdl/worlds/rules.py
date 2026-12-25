"""World D: a machine with six switches that lights up according to a generated logical rule; one switch setting makes it flaky."""
import numpy as np

D = 6


def gen_rule(r, out_of_class=False):
    vars_ = r.permutation(D); s = r.integers(0, 2, D)
    lit = lambda i: ("x%d" if s[i] else "!x%d") % vars_[i]
    val = lambda x, i: x[:, vars_[i]] == s[i]
    if out_of_class:
        return "parity(x%d,x%d,x%d,x%d)" % tuple(vars_[:4]), lambda x: x[:, vars_[:4]].sum(1) % 2 == 1
    f = r.integers(0, 6)
    if f == 0: return lit(0), lambda x: val(x, 0)
    if f == 1: return f"{lit(0)} & {lit(1)}", lambda x: val(x, 0) & val(x, 1)
    if f == 2: return f"{lit(0)} ^ {lit(1)}", lambda x: val(x, 0) ^ val(x, 1)
    if f == 3: return f"{lit(0)} & {lit(1)} & {lit(2)}", lambda x: val(x, 0) & val(x, 1) & val(x, 2)
    if f == 4: return f"({lit(0)} & {lit(1)}) | {lit(2)}", lambda x: (val(x, 0) & val(x, 1)) | val(x, 2)
    return f"({lit(0)} | {lit(1)}) & {lit(2)}", lambda x: (val(x, 0) | val(x, 1)) & val(x, 2)


class RuleWorld:
    kind = "rules"

    def __init__(self, seed, flaky=True, out_of_class=False, slip=0.02):
        r = np.random.default_rng([seed, 41]); self.name, self.f = gen_rule(r, out_of_class); self.slip = slip
        self.flaky = (int(r.integers(D)), int(r.integers(2))) if flaky else None; self.rng = np.random.default_rng([seed, 42])

    def spec(self): return dict(kind="switches", n=D)

    def _p(self, X):
        p = np.where(self.f(X), 1 - self.slip, self.slip)
        return np.where(X[:, self.flaky[0]] == self.flaky[1], 0.5, p) if self.flaky else p

    def query(self, x): return int(self.rng.random() < self._p(np.array([x], int))[0])

    def truth(self):
        X = (np.arange(2 ** D)[:, None] >> np.arange(D)) & 1
        return dict(rule=self.name, table=self.f(X).astype(int).tolist(), flaky=self.flaky, p=self._p(X).tolist())
