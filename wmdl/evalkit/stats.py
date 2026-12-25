import numpy as np


def ci(x, B=4000, seed=0, f=np.mean):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2: return [float(f(x)) if len(x) else None] * 3
    r = np.random.default_rng(seed); b = f(x[r.integers(0, len(x), (B, len(x)))], axis=1); return [float(f(x)), *map(float, np.percentile(b, [2.5, 97.5]))]


def paired(a, b, B=10000, seed=0):
    """Paired difference a-b over seeds: mean with bootstrap 95% CI, standardised effect d_z, sign-flip permutation p, share of seeds with a<b."""
    d = np.asarray(a, float) - np.asarray(b, float); r = np.random.default_rng(seed); m, lo, hi = ci(d); s = d.std(ddof=1)
    fl = np.abs((r.choice([-1, 1], (B, len(d))) * d).mean(1)); return dict(diff=m, lo=lo, hi=hi, dz=float(d.mean() / s) if s > 0 else 0.0, p=float((1 + (fl >= abs(d.mean()) - 1e-15).sum()) / (B + 1)), a_below_b=float((d < 0).mean()), n=len(d))
