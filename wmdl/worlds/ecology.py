"""World C: three harvested stocks with hidden logistic/Allee growth, migration and a latent soil-degradation feedback."""
import numpy as np


class EcologyWorld:
    kind = "ecology"

    def __init__(self, seed, overrides=None, obs_noise=0.0, proc_noise=0.01, episode=50):
        r = np.random.default_rng([seed, 31])
        rho = r.uniform(0.75, 0.95)
        self.p = dict(r=r.uniform(0.25, 0.5, 3).tolist(), K=r.uniform(0.8, 1.2, 3).tolist(), A=r.uniform(0.08, 0.22, 3).tolist(),
                      q=r.uniform(0.2, 0.4, 3).tolist(), mig=r.uniform(0.0, 0.04), rho=rho, s=(1 - rho) * r.uniform(0.5, 1.0), cost=0.01)
        self.p.update(overrides or {})
        self.rng = np.random.default_rng([seed, 32]); self.obs_noise, self.proc_noise, self.episode = obs_noise, proc_noise, episode
        self.z = np.zeros(6); self.t = 0

    def spec(self):
        return dict(kind="stocks", obs=["s0", "s1", "s2"], act_dim=3, act_low=0.0, act_high=1.0, episode=self.episode)

    def _obs(self):
        return np.maximum(0, self.z[:3] * (1 + self.obs_noise * self.rng.normal(size=3))).tolist()

    def reset(self, state=None):
        self.z = np.zeros(6); self.t = 0
        self.z[:3] = np.array(self.p["K"]) * self.rng.uniform(0.4, 0.95, 3) if state is None else state
        return self._obs()

    def step(self, a):
        a = np.clip(np.asarray(a, float), 0, 1); p = self.p; R, D = self.z[:3], self.z[3:]
        r, K, A, q = (np.array(p[k]) for k in ("r", "K", "A", "q")); h = q * a * R
        g = r * R * (1 - R / K) * (R - A) / (K - A); g = np.where(g > 0, g * np.maximum(0, 1 - D), g)
        N = np.maximum(0, (R + g - h + p["mig"] * (R.mean() - R)) + self.proc_noise * R * self.rng.normal(size=3))
        self.z = np.concatenate([N, p["rho"] * D + p["s"] * a]); self.t += 1
        return self._obs(), float((h - p["cost"] * a).sum()), self.t >= self.episode, {}

    def truth(self): return dict(self.p)

    def ctx(self):
        p = self.p
        return [*p["r"], *p["K"], *p["A"], *p["q"], p["mig"], p["rho"], p["s"], p["cost"]]

    def true_state(self): return self.z.tolist()

    def shift(self, **kw): self.p.update(kw)
