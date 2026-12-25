"""World A: a body in a unit arena with hidden control gain/rotation, delay, drag, wind, a local force field and wall response."""
import numpy as np

RANGES = dict(gain=(0.8, 2.0), theta=(-1.05, 1.05), drag=(0.2, 1.0), qdrag=(0.0, 0.6), wind=(0.0, 0.3),
              famp=(1.0, 2.0), width=(0.25, 0.40), rest=(0.3, 0.9))
DT = 0.1


class PhysicsWorld:
    kind = "physics"

    def __init__(self, seed, overrides=None, obs_noise=0.0, proc_noise=0.01, episode=50, hide_velocity=False):
        r = np.random.default_rng([seed, 11])
        p = {k: r.uniform(*v) for k, v in RANGES.items()}
        a = r.uniform(0, 2 * np.pi); p["wx"], p["wy"] = p["wind"] * np.cos(a), p["wind"] * np.sin(a)
        a = r.uniform(0, 2 * np.pi); p["fx"], p["fy"] = p["famp"] * np.cos(a), p["famp"] * np.sin(a)
        a, d = r.uniform(0, 2 * np.pi), r.uniform(0.4, 0.75); p["cx"], p["cy"] = d * np.cos(a), d * np.sin(a)
        p["delay"] = int(r.integers(0, 4))
        p.update(overrides or {})
        self.p, self.rng = p, np.random.default_rng([seed, 12])
        self.obs_noise, self.proc_noise, self.episode, self.hide_velocity = obs_noise, proc_noise, episode, hide_velocity
        self.t = 0; self.z = np.zeros(10)

    def spec(self):
        return dict(kind="body", obs=["p0", "p1"] if self.hide_velocity else ["p0", "p1", "q0", "q1"],
                    act_dim=2, act_low=-1.0, act_high=1.0, pos_low=-1.0, pos_high=1.0, episode=self.episode)

    def _obs(self):
        o = self.z[:4] + self.obs_noise * self.rng.normal(size=4)
        return (o[:2] if self.hide_velocity else o).tolist()

    def reset(self, state=None):
        self.z = np.zeros(10); self.t = 0
        self.z[:4] = self.rng.uniform(-0.3, 0.3, 4) if state is None else state
        return self._obs()

    def _advance(self, z, a, noise):
        p = self.p; u = a if p["delay"] == 0 else z[4 + 2 * (p["delay"] - 1):][:2]
        c, s = np.cos(p["theta"]), np.sin(p["theta"]); v = z[2:4]; sp = np.hypot(*v)
        g = np.exp(-((z[0] - p["cx"]) ** 2 + (z[1] - p["cy"]) ** 2) / (2 * p["width"] ** 2))
        acc = p["gain"] * np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]]) - (p["drag"] + p["qdrag"] * sp) * v \
            + np.array([p["wx"] + p["fx"] * g, p["wy"] + p["fy"] * g])
        v = v + DT * acc + noise; x = z[:2] + DT * v; n = z.copy()
        for i in range(2):
            if abs(x[i]) > 1:
                x[i] = np.sign(x[i]); v[i] = -p["rest"] * v[i]
        n[:2], n[2:4] = x, v; n[6:10] = z[4:8]; n[4:6] = a
        return n

    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        self.z = self._advance(self.z, a, self.proc_noise * self.rng.normal(size=2)); self.t += 1
        return self._obs(), 0.0, self.t >= self.episode, {}

    # evaluator side -------------------------------------------------
    def truth(self):
        return dict(self.p)

    def ctx(self):
        p = self.p
        return [p[k] for k in ("gain", "theta", "drag", "qdrag", "wx", "wy", "fx", "fy", "cx", "cy", "width", "rest")] + [DT, p["delay"]]

    def true_state(self):
        return self.z.tolist()

    def shift(self, **kw):
        for k, v in kw.items():
            if k == "proc_noise": self.proc_noise = v
            elif k == "kick": self.z[2:4] += v
            else: self.p[k] = v
