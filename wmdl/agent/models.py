"""Predictive world models: a bank of competing Bayesian linear hypotheses, and a bootstrapped neural ensemble."""
import ctypes as C
from dataclasses import dataclass
import numpy as np
from scipy.special import gammaln
from .native import lib, CBank, CNet, MAXF, MAXY, ptr, arr, fn


@dataclass
class Dyn:
    """A one-step simulator usable by the planner (function pointer + context)."""
    fn: object; ctx: object; nz: int; na: int

    def rollout(self, z0, A):
        z0, A = arr(np.atleast_2d(z0)), arr(A); N, H, na = A.shape; out = np.empty((N, H, self.nz)); r = np.empty((N, H))
        lib.rollout(self.fn, C.cast(C.byref(self.ctx), C.c_void_p), self.nz, na, ptr(z0), ptr(A), N, H, ptr(out), ptr(r)); return out, r


class Memory:
    """Agent-side internal state: latest observation plus its own record of past actions."""
    def __init__(self, domain): self.domain = domain; self.no = 4 if domain == 0 else 3; self.nz = 10 if domain == 0 else 12; self.z = np.zeros(self.nz)
    def reset(self, obs): self.z = np.zeros(self.nz); self.z[:self.no] = obs; return self.z

    def push(self, a, obs):
        n = np.zeros(self.nz); a = arr(a); lib.push_memory(self.domain, ptr(self.z), ptr(a), ptr(n)); n[:self.no] = obs; self.z = n; return n


class BayesBank:
    """Hypotheses share one data set; each is a conjugate Normal-inverse-gamma regression, so evidence and information gain are exact."""

    def __init__(self, domain, prior=None, tau=15.0, a0=1.0, b0=1e-4, forget=1.0, hyps=None):
        self.domain = domain; self.na = 2 if domain == 0 else 3; self.nz = 10 if domain == 0 else 12; self.Y = 2 if domain == 0 else 4
        self.hyps = hyps or ([(d, q, f) for d in range(4) for q in (0, 1) for f in (0, 1)] if domain == 0 else [(c, m, 0) for c in (0, 1) for m in range(4)])
        self.forget, self.a0, self.b0 = forget, a0, b0; self.banks, self.S = [], []
        for h in self.hyps:
            F = (5 + 2 * h[1] + 25 * h[2]) if domain == 0 else 1 + 3 * (4 + h[0] + 2 * (h[1] > 0))
            b = CBank(domain=domain, h0=h[0], h1=h[1], h2=h[2], F=F, Y=self.Y, kappa=0.0, rest=0.5); self.banks.append(b)
            if prior and h in prior: m0, L0 = prior[h]
            else: m0, L0 = np.zeros((F, self.Y)), np.eye(F) / tau ** 2
            self.S.append(dict(L0=L0, m0=m0, L=L0.copy(), R=L0 @ m0, yy=np.zeros(self.Y), y0=np.einsum("fy,fg,gy->y", m0, L0, m0), n=0.0))
        self.kx = [1e-9, 0.0]; self.kr = [0.5 * 4e-3, 4e-3]; self.n = 0; self._fit()

    def _phi(self, k, Z, A):
        Z, A = arr(np.atleast_2d(Z)), arr(np.atleast_2d(A)); out = np.empty((len(Z), self.banks[k].F))
        lib.features_batch(C.byref(self.banks[k]), ptr(Z), ptr(A), len(Z), self.nz, self.na, ptr(out), self.banks[k].F); return out

    def _targets(self, z, o2, r):
        """Returns regression target, or None for a wall contact (handled by a separate learned contact response)."""
        if self.domain: return np.concatenate([o2 - z[:3], [r]])
        hit = np.abs(o2[:2]) >= 1 - 1e-9
        for i in range(2):
            if not hit[i]: self.kx[0] += o2[2 + i] ** 2; self.kx[1] += o2[2 + i] * (o2[i] - z[i])
            elif self.n > 20:
                b = self.banks[self.map]; f = self._phi(self.map, z, self._lasta)[0]; free = z[2 + i] + f @ np.ctypeslib.as_array(b.W)[: b.F * 2].reshape(b.F, 2)[:, i]
                if abs(free) > .05: self.kr[0] += -free * o2[2 + i]; self.kr[1] += free ** 2
        return None if hit.any() else o2[2:4] - z[2:4]

    def update(self, z, a, o2, r=0.0, refit=True):
        o2 = np.asarray(o2, float); self._lasta = a; y = self._targets(z, o2, r)
        if y is not None:
            for k, s in enumerate(self.S):
                f = self._phi(k, z, a)[0]
                if self.forget < 1:
                    g = self.forget; s["L"] = g * s["L"] + (1 - g) * s["L0"]; s["R"] = g * s["R"] + (1 - g) * s["L0"] @ s["m0"]; s["yy"] *= g; s["n"] *= g
                s["L"] += np.outer(f, f); s["R"] += np.outer(f, y); s["yy"] += y * y; s["n"] += 1
        self.n += 1
        if refit: self._fit()

    def _fit(self):
        logev = []; self.cov, self.s2, self.M = [], [], []
        for k, s in enumerate(self.S):
            Lc = np.linalg.cholesky(s["L"]); Li = np.linalg.inv(Lc); V = Li.T @ Li; m = V @ s["R"]; an = self.a0 + s["n"] / 2
            bn = self.b0 + 0.5 * np.maximum(s["yy"] + s["y0"] - np.einsum("fy,fy->y", m, s["R"]), 0) + 1e-12
            ld = np.log(np.diag(Lc)).sum(); ld0 = 0.5 * np.linalg.slogdet(s["L0"])[1]
            logev.append(float(np.sum(ld0 - ld + self.a0 * np.log(self.b0) - an * np.log(bn) + gammaln(an) - gammaln(self.a0) - s["n"] / 2 * np.log(2 * np.pi))))
            self.cov.append(V); self.s2.append(bn / an); self.M.append(m); b = self.banks[k]; np.ctypeslib.as_array(b.W)[: m.size] = m.ravel()
            b.kappa = self.kx[1] / self.kx[0]; b.rest = self.kr[0] / self.kr[1]
        self.logev = np.array(logev); e = self.logev - self.logev.max(); self.prob = np.exp(e) / np.exp(e).sum(); self.map = int(np.argmax(self.prob))

    @property
    def dyn(self): return Dyn(fn("bank_step"), self.banks[self.map], self.nz, self.na)

    def predict(self, z, a):
        """Posterior predictive for the regression target under the leading hypothesis: mean, epistemic variance, noise variance."""
        k = self.map; f = self._phi(k, z, a); lev = np.einsum("ij,jk,ik->i", f, self.cov[k], f)
        return f @ self.M[k], lev[:, None] * self.s2[k], self.s2[k], lev

    def info(self, z, A, top=4):
        """Expected information gain (nats) of action sequences A[N,H,na]: about coefficients, and about which hypothesis holds."""
        o = np.argsort(-self.prob)[:top]; o = o[self.prob[o] > 1e-6]; K = len(o); B = (CBank * K)(*[self.banks[i] for i in o]); S = np.zeros((K, MAXF * MAXF)); s2 = np.ones((K, MAXY))
        for j, i in enumerate(o): F = self.banks[i].F; S[j, :F * F] = self.cov[i].ravel(); s2[j, :self.Y] = self.s2[i]
        p = arr(self.prob[o] / self.prob[o].sum()); A = arr(A); N, H, _ = A.shape; g, d = np.empty(N), np.empty(N); z = arr(z)
        lib.info_gain(B, ptr(S), ptr(p), ptr(s2), K, self.nz, self.na, ptr(z), ptr(A), N, H, ptr(g), ptr(d)); return g, d

    def name(self, k):
        h = self.hyps[k]
        if self.domain == 0: return f"delay {h[0]}" + (" + speed-squared drag" if h[1] else "") + (" + position-dependent force" if h[2] else "")
        return ("cubic growth" if h[0] else "quadratic growth") + ("" if h[1] == 0 else f" + effort memory {[.70, .85, .95][h[1] - 1]}")

    def force(self, P):
        """Believed resting acceleration (per step) at positions P."""
        k = self.map; Z = np.zeros((len(P), self.nz)); Z[:, :2] = P; return self._phi(k, Z, np.zeros((len(P), 2))) @ self.M[k], np.einsum("ij,jk,ik->i", *(lambda f: (f, self.cov[k], f))(self._phi(k, Z, np.zeros((len(P), 2)))))


class NeuralEnsemble:
    """Five bootstrapped tanh networks predicting the change in observation from (observation, last three actions, action). Knows no physics."""

    def __init__(self, seed=0, M=5, H=48, steps=2500, wd=1e-5):
        self.seed, self.steps, self.wd = seed, steps, wd; self.P = np.zeros(M * lib.net_npar(12, H, 4)); self.net = CNet(M=M, I=12, H=H, O=4, domain=0, p=ptr(self.P)); self.nz, self.na = 10, 2

    def fit(self, Z, A, O2):
        X = np.hstack([Z, A]); Y = O2 - Z[:, :4]; mi, si, mo, so = X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-6
        for f, v in (("mi", mi), ("si", si), ("mo", mo), ("so", so)): np.ctypeslib.as_array(getattr(self.net, f))[: len(v)] = v
        lib.net_train(C.byref(self.net), ptr(arr((X - mi) / si)), ptr(arr((Y - mo) / so)), len(X), self.steps, 32, 3e-3, self.wd, self.seed + 1); return self

    def predict(self, Z, A):
        X = arr(np.hstack([np.atleast_2d(Z), np.atleast_2d(A)])); m, s = np.empty((len(X), 4)), np.empty((len(X), 4)); lib.net_predict(C.byref(self.net), ptr(X), len(X), ptr(m), ptr(s)); return m, s

    @property
    def dyn(self): return Dyn(fn("net_step"), self.net, 10, 2)
