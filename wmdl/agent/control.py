"""Action selection: exploration strategies and goal-directed planning on any Dyn."""
import ctypes as C
import numpy as np
from .native import lib, ptr, arr

STRATEGIES = ("random", "random-smooth", "greedy", "uncertainty", "infogain", "planning")


def smooth_actions(rng, N, H, na, lo, hi, ar=0.8, amp=1.0):
    e = rng.normal(size=(N, H, na)); 
    for t in range(1, H): e[:, t] = ar * e[:, t - 1] + np.sqrt(1 - ar * ar) * e[:, t]
    return np.clip((lo + hi) / 2 + amp * (hi - lo) / 2 * e, lo, hi)


class Planner:
    """Receding-horizon cross-entropy planner. `cost` is (kind, vector); see kernels.c:stage."""
    def __init__(self, dyn_getter, lo, hi, H=20, N=150, iters=3, elite=15, sd=0.6, ar=0.7, seed=0):
        self.get, self.lo, self.hi, self.H, self.N, self.iters, self.elite, self.sd, self.ar = dyn_getter, lo, hi, H, N, iters, elite, sd, ar; self.k = seed * 1000003 + 1; self.mu = None

    def plan(self, z, cost, horizon=None):
        d = self.get(); H = min(self.H, horizon or self.H); na = d.na
        mu = np.full((self.H, na), (self.lo + self.hi) / 2) if self.mu is None else np.vstack([self.mu[1:], self.mu[-1:]]); m = arr(mu[:H]).copy(); self.k += 1
        lib.cem(d.fn, C.cast(C.byref(d.ctx), C.c_void_p), d.nz, na, ptr(arr(z)), self.lo, self.hi, H, self.N, self.iters, self.elite, self.sd * (self.hi - self.lo) / 2, self.ar, cost[0], ptr(arr(cost[1])), self.k, ptr(m))
        mu[:H] = m; self.mu = mu; return m


def goal_cost(goal, hazards=(), wv=0.3): return 0, np.array([*goal, wv, len(hazards), *[v for h in hazards for v in h]], float)
def yield_cost(stock_value): return 1, np.array([stock_value], float)


class Explorer:
    """Chooses the next experimental action. Every strategy gets the same interaction budget and the same learner."""
    def __init__(self, strategy, bank, spec, seed=0, goal=(0.6, 0.6), H=15, N=150, commit=3):
        self.s, self.b, self.goal, self.H, self.N, self.commit = strategy, bank, goal, H, N, commit; self.lo, self.hi = spec["act_low"], spec["act_high"]; self.rng = np.random.default_rng([seed, 77]); self.na = bank.na
        self.prev = np.zeros(self.na); self.queue = []; self.pl = Planner(lambda: bank.dyn, self.lo, self.hi, H=15, N=100, seed=seed); self.last_gain = 0.0

    def cost(self): return goal_cost(self.goal) if self.b.domain == 0 else yield_cost(0.3)

    def reset(self): self.queue = []; self.prev = np.zeros(self.na); self.pl.mu = None

    def act(self, z):
        s, r = self.s, self.rng
        if s == "random": return r.uniform(self.lo, self.hi, self.na)
        if s == "random-smooth":
            self.prev = 0.8 * self.prev + 0.6 * r.normal(size=self.na); return np.clip((self.lo + self.hi) / 2 + self.prev * (self.hi - self.lo) / 2, self.lo, self.hi)
        if s == "planning": return self.pl.plan(z, self.cost())[0]
        if s in ("greedy", "uncertainty"):
            A = r.uniform(self.lo, self.hi, (64, 1, self.na)); A[:8] = np.where(A[:8] > (self.lo + self.hi) / 2, self.hi, self.lo)
            if s == "uncertainty": g = self.b.predict(np.repeat(z[None], 64, 0), A[:, 0])[3]
            else:
                Zn, rw = self.b.dyn.rollout(np.repeat(z[None], 64, 0), A); g = rw[:, 0] if self.b.domain else -np.hypot(*(Zn[:, 0, :2] - self.goal).T)
            return A[int(np.argmax(g + 1e-9 * r.random(64))), 0]
        if not self.queue:
            A = np.concatenate([smooth_actions(r, self.N // 2, self.H, self.na, self.lo, self.hi, 0.9, 1.5), smooth_actions(r, self.N // 2, self.H, self.na, self.lo, self.hi, 0.5, 1.2)])
            g, d = self.b.info(z, A); i = int(np.argmax(g + d)); self.last_gain = float(g[i] + d[i]); self.queue = list(A[i, : self.commit])
        return self.queue.pop(0)


def learn(port, bank, strategy, budget, seed=0, checkpoints=(), on_check=None, on_step=None, goal=(0.6, 0.6), explorer=None):
    """The discovery loop: observe, choose an experiment, predict, test against the world, update beliefs."""
    from .models import Memory
    ex = explorer or Explorer(strategy, bank, port.spec, seed, goal); mem = Memory(bank.domain); z = mem.reset(port.reset()); ex.reset(); data = []
    for t in range(budget):
        a = np.asarray(ex.act(z), float); pred = bank.predict(z, a) if on_step else None
        o, r, done, _ = port.step(a); bank.update(z, a, o, r); data.append((z.copy(), a, np.array(o), r))
        if on_step: on_step(t, z, a, o, r, pred, ex)
        z = mem.push(a, o)
        if done: z = mem.reset(port.reset()); ex.reset()
        if t + 1 in checkpoints and on_check: on_check(t + 1)
    return data
