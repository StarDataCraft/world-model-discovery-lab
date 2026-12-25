"""Model-failure detection for BayesBank learners.

Alarm: a CUSUM on standardised squared residuals, each clipped so a single glitch cannot trigger it. High-leverage (unfamiliar) inputs
are reported as out-of-distribution, since their large errors are already priced into the predictive variance.
Diagnosis: after an alarm the agent gathers a fresh window and compares three explanations by evidence:
same law / same law but noisier / new law. Only the last one triggers relearning.
"""
import numpy as np
from scipy.special import gammaln
from .models import BayesBank


class Monitor:
    def __init__(self, slack=0.7, limit=9.0, clip=5.0, ood=1.0): self.k, self.h, self.clip, self.oodt = slack, limit, clip, ood; self.reset()
    def reset(self, scale=1.0): self.c = 0.0; self.hist = []; self.scale = scale

    def check(self, mean, epi, noise, lev, y):
        """Returns (alarm, ood, z2). `scale` is the noise inflation accepted after a 'noisier' diagnosis."""
        z2 = float(np.mean((y - mean) ** 2 / (epi + noise * self.scale))); ood = bool(lev > self.oodt)
        if not ood: self.c = max(0.0, self.c + min(z2, self.clip) - 1 - self.k)
        self.hist.append((z2, self.c, ood)); return self.c > self.h, ood, z2


def diagnose(bank, window):
    """window: list of (z, a, dy). Evidence of each explanation for the fresh window, old law fixed as the reference."""
    k = bank.map; Z, A, Y = (np.array(v) for v in zip(*window)); f = bank._phi(k, Z, A); r = Y - f @ bank.M[k]; s2 = bank.s2[k] * (1 + np.einsum("ij,jk,ik->i", f, bank.cov[k], f))[:, None]; n = len(Y)
    same = float(-0.5 * (np.log(2 * np.pi * s2) + r ** 2 / s2).sum())
    a0, b0 = 1.0, 1.0; u = r / np.sqrt(s2); an, bn = a0 + n / 2, b0 + 0.5 * (u ** 2).sum(0); noisier = float((-0.5 * np.log(2 * np.pi * s2)).sum() + (a0 * np.log(b0) - an * np.log(bn) + gammaln(an) - gammaln(a0)).sum())
    nb = BayesBank(bank.domain)
    for z, a, y in window:
        for i, s in enumerate(nb.S): g = nb._phi(i, z, a)[0]; s["L"] += np.outer(g, g); s["R"] += np.outer(g, y); s["yy"] += y * y; s["n"] += 1
    nb._fit(); e = nb.logev - np.log(len(nb.logev)); new = float(e.max() + np.log(np.exp(e - e.max()).sum()))
    return dict(same=same, noisier=noisier, new=new), max((("same", same), ("noisier", noisier), ("new", new)), key=lambda t: t[1])[0]
