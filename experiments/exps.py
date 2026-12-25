"""All controlled experiments. Each function maps (seed, config) -> a flat dict/list of raw measurements; aggregation lives in summarize.py."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from wmdl.worlds import open_world
from wmdl.agent.models import BayesBank, NeuralEnsemble, Memory
from wmdl.agent.control import Explorer, Planner, STRATEGIES, learn, goal_cost, yield_cost, smooth_actions
from wmdl.agent.causal import GraphPosterior, choose_intervention, audit_pairs
from wmdl.agent.rules import RuleAgent, X as CONFIGS
from wmdl.agent.monitor import Monitor, diagnose
from wmdl.evalkit.truth import oracle, physics_testset, physics_scores, ecology_testset, ecology_scores


class Replay:
    """Acts from a fixed recipe that ignores the learner's beliefs (a passive observer sees someone else's actions)."""
    def __init__(self, f): self.f, self.t, self.last_gain = f, -1, 0.0
    def reset(self): pass
    def act(self, z): self.t += 1; return self.f(self.t, z)


def e1(seed, c):
    out = []; cps = c["checkpoints"]; r = np.random.default_rng([seed, 5]); st = {"p": np.zeros(2)}
    def cautious(t, z): st["p"] = .8 * st["p"] + .15 * r.normal(size=2); return np.clip(st["p"] - .4 * z[:2] - .2 * z[2:4], -1, 1)
    def broad(t, z): st["p"] = .8 * st["p"] + .6 * r.normal(size=2); return np.clip(st["p"], -1, 1)
    p2, e2 = open_world("physics", seed + 5000); yoke = [d[1] for d in learn(p2, BayesBank(0), "infogain", c["budget"], seed)]; e2.close()
    conds = {"watch, no actions": Replay(lambda t, z: np.zeros(2)), "watch a cautious operator": Replay(cautious), "watch a bold operator": Replay(broad), "replay another agent's experiments": Replay(lambda t, z: yoke[t]), "design own experiments": None}
    for name, ex in conds.items():
        port, ev = open_world("physics", seed); b = BayesBank(0); test = physics_testset(ev, seed); st["p"] = np.zeros(2)
        learn(port, b, "infogain", c["budget"], seed, cps, lambda n: out.append(dict(seed=seed, world="physics", cond=name, n=n, **physics_scores(b.dyn, test), delay_ok=int(b.hyps[b.map][0] == ev.truth()["delay"]))), explorer=ex); ev.close()
    return out


def causal_run(seed, st, c, **kw):
    port, ev = open_world("causal", seed, **kw); W = np.array(ev.truth()["W"]) != 0; g = GraphPosterior(5); rng = np.random.default_rng([seed, 6]); g.add(port.observe(c["causal_obs"])); g.refit(); r = []
    def rec(n): E = g.edges(); r.append(dict(seed=seed, world="causal", cond=st, n=n, err=float(np.abs(E - W).sum()), exact=int((g.map_graph() == W).all())))
    rec(0)
    for b in range(c["causal_batches"]):
        if st == "observe only": g.add(port.observe(c["causal_batch_size"]))
        else: i, v = choose_intervention(g, port.spec, st, rng); g.add(port.intervene(i, v, c["causal_batch_size"]), i)
        g.refit(); rec((b + 1) * c["causal_batch_size"])
    ev.close(); return r


def e2(seed, c):
    out = []
    if seed < c["seeds"]:
        for s in STRATEGIES:
            port, ev = open_world("physics", seed); b = BayesBank(0); test = physics_testset(ev, seed)
            learn(port, b, s, c["budget"], seed, c["checkpoints"], lambda n: out.append(dict(seed=seed, world="physics", cond=s, n=n, **physics_scores(b.dyn, test)))); ev.close()
            port, ev = open_world("ecology", seed); b = BayesBank(1); test = ecology_testset(ev, seed)
            learn(port, b, s, c["eco_budget"], seed, [20, 40, 80, 120, 200], lambda n: out.append(dict(seed=seed, world="ecology", cond=s, n=n, **ecology_scores(b.dyn, test)))); ev.close()
        for s in ("observe only", "random", "uncertainty", "infogain"): out += causal_run(seed, s, c)
    for flaky in (True, False):
        for s in ("random", "greedy", "uncertainty", "infogain"):
            port, ev = open_world("rules", seed, flaky=flaky); tr = ev.truth(); T = np.array(tr["table"]) > 0; a = RuleAgent(seed); nf = 0
            for q in range(c["rule_queries"]):
                x = a.choose(s); nf += bool(flaky and CONFIGS[x][tr["flaky"][0]] == tr["flaky"][1]); a.update(x, port.query(CONFIGS[x]))
                if q + 1 in (5, 10, 20, 30, 40, 60): v = a.verdict(); out.append(dict(seed=seed, world="rules, one flaky switch" if flaky else "rules", cond=s, n=q + 1, acc=float((v == T).mean()), exact=int((v == T).all()), flaky_share=nf / (q + 1)))
            ev.close()
    return out


def truly_confounded(W, L, sd, i, j):
    """Population truth: does the best observed adjustment (all observed causes of the putative cause) still give a biased effect?"""
    n = len(W); A = np.linalg.inv(np.eye(n) - W); Sg = A.T @ (np.diag(sd ** 2) + L.T @ L) @ A; a, b = (j, i) if abs(A[j, i]) > 1e-9 else (i, j)
    ix = [a] + [k for k in range(n) if k not in (a, b) and abs(A[k, a]) > 1e-9]; return bool(abs(np.linalg.solve(Sg[np.ix_(ix, ix)], Sg[ix, b])[0] - A[a, b]) > 1e-6)


def e3(seed, c):
    out = []; n = 5
    for tag, kw in (("no hidden causes", {}), ("one hidden cause", dict(latents=1)), ("hidden cause + untouchable variable", dict(latents=1, untouchable=1))):
        port, ev = open_world("causal", seed, **kw); tr = ev.truth(); W, L = np.array(tr["W"]), np.array(tr["L"]).reshape(-1, n); A = np.linalg.inv(np.eye(n) - W); obs = np.array(port.observe(c["obs"])); m = c["do_per_arm"]
        do = {i: (np.repeat([-2., 2.], m), np.vstack([port.intervene(i, -2, m), port.intervene(i, 2, m)])) for i in port.spec["touchable"]}; pairs, _ = audit_pairs(obs, do, port.spec)
        for (i, j), o in pairs.items():
            out.append(dict(kind="conf", tag=tag, seed=seed, true=truly_confounded(W, L, np.array(tr['sd']), i, j), direct=bool((L[:, i] * L[:, j]).any()), said=None if o["conf"] is None else bool(o["conf"]), assoc=o["assoc"]))
            for a, b, e in ((i, j, o["ij"]), (j, i, o["ji"])): out.append(dict(kind="effect", tag=tag, seed=seed, true=bool(abs(A[a, b]) > 1e-9), said=e, assoc=o["assoc"]))
        go, gi = GraphPosterior(n), GraphPosterior(n); go.add(np.vstack([obs, port.observe(2 * m * len(do))])); gi.add(obs); [gi.add(x[:m], i) or gi.add(x[m:], i) for i, (_, x) in do.items()]; go.refit(); gi.refit(); T = W != 0
        # predictor: full regression of j on all others from passive data
        t_obs = np.array(ev.test_obs(2000, seed)); xo = go.X; pred_r2, err = [], {"regression": [], "graph, passive data": [], "graph, interventions": []}
        for j in range(n):
            o = [k for k in range(n) if k != j]; D = np.c_[xo[:, o], np.ones(len(xo))]; b = np.linalg.lstsq(D, xo[:, j], rcond=None)[0]; pr = np.c_[t_obs[:, o], np.ones(2000)] @ b; pred_r2.append(1 - np.var(t_obs[:, j] - pr) / np.var(t_obs[:, j]))
        for i in range(n):
            for v in (-2., 2.):
                tm = np.array(ev.test_do(i, v, 4000, seed)).mean(0); mo, mi = go._moments(go.G[np.argmax(go.p)], (i, v))[0], gi._moments(gi.G[np.argmax(gi.p)], (i, v))[0]
                for j in range(n):
                    if j == i: continue
                    b = np.cov(xo[:, i], xo[:, j])[0, 1] / np.var(xo[:, i]); err["regression"].append((xo[:, j].mean() + b * (v - xo[:, i].mean()) - tm[j]) ** 2); err["graph, passive data"].append((mo[j] - tm[j]) ** 2); err["graph, interventions"].append((mi[j] - tm[j]) ** 2)
        for nm, g in (("graph, passive data", go), ("graph, interventions", gi)):
            G = g.map_graph() == 1; tp = (G & T).sum(); out.append(dict(kind="graph", tag=tag, seed=seed, cond=nm, f1=float(2 * tp / max(G.sum() + T.sum(), 1)) if G.sum() + T.sum() else 1.0, shd=int((G != T).sum()), extra=int((G & ~T).sum()), conf=float(g.p.max())))
        out.append(dict(kind="do", tag=tag, seed=seed, r2=float(np.mean(pred_r2)), **{k: float(np.sqrt(np.mean(v))) for k, v in err.items()})); ev.close()
    return out


def make_tasks(seed, k):
    r = np.random.default_rng([seed, 71]); T = []
    while len(T) < k:
        s, g = r.uniform(-.8, .8, 2), r.uniform(-.8, .8, 2)
        if np.hypot(*(s - g)) < .9: continue
        mid = (s + g) / 2 + r.normal(size=2) * .06; hz = [(*mid, .2)]; h2 = r.uniform(-.8, .8, 2)
        if min(np.hypot(*(h2 - s)), np.hypot(*(h2 - g)), np.hypot(*(h2 - mid))) > .42: hz.append((*h2, .15))
        T.append((s, g, hz))
    return T


def run_task(port, ev, policy, task, steps, trace=None):
    s, g, hz = task; mem = Memory(0); z = mem.reset(ev.reset([*s, 0, 0])); best = 9
    for t in range(steps):
        a, plan = policy(z, g, hz, t); o, *_ = port.step(a); z = mem.push(np.clip(a, -1, 1), o); d = np.hypot(*(z[:2] - g)); best = min(best, d)
        if trace is not None: trace.append((z.copy(), np.array(a), plan))
        if any(np.hypot(z[0] - h[0], z[1] - h[1]) < h[2] for h in hz): return 0, 1, t + 1, best
        if d < .1: return 1, 0, t + 1, best
    return 0, 0, steps, best


def mpc(dyn_getter, seed, H=22, N=200):
    p = Planner(dyn_getter, -1, 1, H=H, N=N, iters=3, elite=20, seed=seed)
    def f(z, g, hz, t):
        if t == 0: p.mu = None
        m = p.plan(z, goal_cost(g, hz)); return m[0], m
    return f


REFLEX = json.load(open(os.path.join(os.path.dirname(__file__), "reflex_params.json"))) if os.path.exists(os.path.join(os.path.dirname(__file__), "reflex_params.json")) else {"plain": [2, 1.2, 1.2, .8, .3], "steered": [2, 1.2, 1.2, .8, .3]}


def reflex(th, S=np.eye(2)):
    """Goal attraction, damping, hazard repulsion and a sideways swirl around hazards. th = [kp, kd, repel, swirl, range]; S maps wanted push to action."""
    def f(z, g, hz, t):
        e = g - z[:2]; u = th[0] * e / max(1, np.hypot(*e) / .4) - th[1] * z[2:4]
        for h in hz:
            d = z[:2] - np.array(h[:2]); r = np.hypot(*d); w = max(0.0, (h[2] + th[4] - r) / th[4]); d = d / max(r, 1e-6); q = np.array([-d[1], d[0]]); u = u + w * (th[2] * d + th[3] * q * (1 if q @ e >= 0 else -1))
        return np.clip(S @ u, -1, 1), None
    return f


def policy_search(port, ev, seed, budget, steps=40):
    """Model-free hill climbing on reflex gains plus a 2x2 steering matrix, starting from the tuned reflex."""
    r = np.random.default_rng([seed, 72]); th = np.r_[REFLEX["plain"], 1, 0, 0, 1].astype(float); best, used, sd = None, 0, .5; mk = lambda v: reflex(np.maximum(v[:5], [.1, 0, 0, 0, .05]), v[5:].reshape(2, 2)); K = 1 if budget < 1000 else 3
    while used + steps * K <= budget:
        c = th + sd * r.normal(size=9) * [.5, .3, .5, .5, .1, 1, 1, 1, 1] if best is not None else th; pol = mk(c); J = 0
        for k in range(K):
            s, g, hz = make_tasks(900000 + seed * 10 + k, 1)[0]; mem = Memory(0); z = mem.reset(ev.reset([*s, 0, 0]))
            for t in range(steps): a, _ = pol(z, g, hz, t); o, *_ = port.step(a); z = mem.push(a, o); J -= np.hypot(*(z[:2] - g)) + 3 * any(np.hypot(z[0] - h[0], z[1] - h[1]) < h[2] for h in hz)
        used += steps * K
        if best is None or J > best: best, th = J, c
        else: sd = max(.1, sd * .97)
    return mk(th)


def e4(seed, c):
    out = []; tasks = make_tasks(seed, c["tasks"]); port, ev = open_world("physics", seed, episode=10 ** 9); O = oracle(ev, 0)
    def score(name, pol, n):
        for k, t in enumerate(tasks): s, h, st, b = run_task(port, ev, pol, t, c["steps"]); out.append(dict(seed=seed, world="physics", cond=name, n=n, task=k, success=s, hazard=h, steps=st, best=float(b)))
    score("true laws (oracle)", mpc(lambda: O, seed), 0); score("reflex controller", reflex(REFLEX["plain"]), 0)
    for n in c["budgets"]:
        lp, le = open_world("physics", seed); b = BayesBank(0); learn(lp, b, "infogain", n, seed); le.close(); score("learned model", mpc(lambda: b.dyn, seed), n)
        if n == max(c["budgets"]): B = b.M[b.map][:2].T / .1; score("reflex + learned steering", reflex(REFLEX["steered"], np.linalg.pinv(B)), n)
    for n in (300, 3000):
        lp, le = open_world("physics", seed); d = learn(lp, _Null(), "x", n, seed, explorer=_Smooth(seed)); le.close(); Z, A, O2 = (np.array([q[i] for q in d]) for i in range(3)); net = NeuralEnsemble(seed, steps=2500 if n == 300 else 12000).fit(Z, A, O2); score("neural ensemble", mpc(lambda: net.dyn, seed), n)
        lp, le = open_world("physics", seed, episode=10 ** 9); pol = policy_search(lp, le, seed, n); le.close(); score("model-free policy search", pol, n)
    ev.close()
    # ecology
    T = c["eco_steps"]
    def manage(name, n, act, trace=None):
        port, ev = open_world("ecology", seed, episode=10 ** 9); ev.reset(); K = np.array(ev.truth()["K"]); z0 = .7 * K; mem = Memory(1); z = mem.reset(ev.reset(z0.tolist())); tot = 0
        for t in range(T): a = np.clip(act(z, t, ev), 0, 1); o, r, *_ = port.step(a); z = mem.push(a, o); tot += r
        out.append(dict(seed=seed, world="ecology", cond=name, n=n, total=float(tot + z[:3].sum() - z0.sum()), harvest=float(tot), collapsed=int((z[:3] < .2 * K).sum()))); ev.close()
    def planner(get, true=False):
        p = Planner(get, 0, 1, H=30, N=200, iters=3, elite=20, sd=.5, ar=.9, seed=seed)
        def f(z, t, ev): return p.plan(np.array(ev.true_state()) if true else z, yield_cost(1.0))[0]
        return f
    lp, le = open_world("ecology", seed); OE = oracle(le, 1); le.close(); manage("true laws (oracle)", 0, planner(lambda: OE, True))
    for n in c["eco_budgets"]:
        lp, le = open_world("ecology", seed); b = BayesBank(1); learn(lp, b, "infogain", n, seed); le.close(); manage("learned model", n, planner(lambda: b.dyn))
    manage("greedy harvest", 200, lambda z, t, ev: Explorer("greedy", b, dict(act_low=0, act_high=1), seed).act(z)); r = np.random.default_rng(seed); manage("random", 0, lambda z, t, ev: r.uniform(0, 1, 3))
    lp, le = open_world("ecology", seed); res = []
    for e in (.1, .2, .35, .5): lp.reset(); y = [lp.step([e] * 3)[1] for _ in range(50)]; res.append((sum(y[25:]), e))
    le.close(); eb = max(res)[1]; manage("best constant effort", 200, lambda z, t, ev: np.full(3, eb)); return out


class _Null:
    """Learner stub used to collect data without updating anything."""
    domain, na = 0, 2
    def update(self, *a): pass


class _Smooth:
    last_gain = 0.0
    def __init__(self, seed): self.r = np.random.default_rng([seed, 78]); self.p = np.zeros(2)
    def reset(self): self.p = np.zeros(2)
    def act(self, z): self.p = .8 * self.p + .6 * self.r.normal(size=2); return np.clip(self.p, -1, 1)


SHIFTS = {"nothing changes": {}, "single glitch": dict(kick=0.6), "sensor/process noise x3": dict(proc_noise=0.03), "steering rotates 60 deg": "theta", "thrust halves": "gain", "wind doubles in": "wind", "extra control delay": "delay"}


def e5(seed, c):
    out = []; B, Aft = c["before"], c["after"]
    port, ev = open_world("physics", seed, episode=50); base = BayesBank(0); learn(port, base, "infogain", B, seed); ev.close(); import copy
    snap = [{k: (v.copy() if hasattr(v, "copy") else v) for k, v in s.items()} for s in base.S]
    def fresh(forget=1.0):
        b = BayesBank(0, forget=forget); b.S = [{k: (v.copy() if hasattr(v, "copy") else v) for k, v in s.items()} for s in snap]; b.kx, b.kr, b.n = list(base.kx), list(base.kr), base.n; b._fit(); return b
    for sh, spec in SHIFTS.items():
        for mode in ("keep old model", "monitor + relearn", "forget continuously", "told when it changed"):
            port, ev = open_world("physics", seed, episode=50); t = ev.truth(); b = fresh(.98 if mode[0] == "f" else 1.0); mon = Monitor(); ex = _Smooth(seed + 1); mem = Memory(0); z = mem.reset(port.reset()); wait = None; win = []; det = None; diag = []; alarms_before = 0; frozen = mode == "keep old model"; curve = {}
            pre = 100
            for i in range(pre + Aft):
                if i == pre:
                    kw = dict(theta=t["theta"] + (1.05 if t["theta"] < 0 else -1.05)) if spec == "theta" else dict(gain=t["gain"] * .5) if spec == "gain" else dict(wx=t["wx"] + .5, wy=t["wy"] - .5) if spec == "wind" else dict(delay=(t["delay"] + 1) if t["delay"] < 3 else 2) if spec == "delay" else spec; ev.shift(**kw)
                    if mode == "told when it changed" and isinstance(spec, str): b = BayesBank(0)
                odd = False; a = ex.act(z); m, epi, nz, lev = b.predict(z, a); o, _, done, _ = port.step(a); o = np.array(o); free = (np.abs(o[:2]) < 1 - 1e-9).all(); y = o[2:4] - z[2:4]
                if free and mode == "monitor + relearn":
                    al, _, z2 = mon.check(m[0], epi[0], nz, lev[0], y); odd = z2 > 25
                    if wait is None and al: wait = i; win = []; alarms_before += i < pre; det = i - pre if (det is None and i >= pre) else det
                    elif wait is not None:
                        win.append((z.copy(), a, y))
                        if len(win) == c["window"]:
                            ev_, v = diagnose(b, win); diag.append(dict(t=i - pre, verdict=v)); wait = None; mon.reset(max(1.0, mon.scale * float(np.mean([h[0] for h in mon.hist[-len(win):]]))) if v == "noisier" else 1.0 if v == "new" else mon.scale)
                            if v == "new":
                                kap = b.banks[b.map].kappa; b = BayesBank(0)
                                for q in win: v2 = q[0][2:4] + q[2]; b.update(q[0], q[1], np.r_[np.clip(q[0][:2] + kap * v2, -.999, .999), v2], refit=False)
                                b._fit()
                if not frozen and wait is None and not odd: b.update(z, a, o)  # a wildly surprising transition is quarantined, not learned from
                z = mem.push(a, o)
                if done: z = mem.reset(port.reset()); ex.reset()
                if i - pre in (0, 24, 49, 99, 199): curve[i - pre + 1] = physics_scores(b.dyn, physics_testset(ev, seed, 100))["one"]
            out.append(dict(seed=seed, shift=sh, mode=mode, detect=det, false_before=alarms_before, diag=diag, curve=curve)); ev.close()
    return out


def make_prior(seeds, over=None):
    Ms = None
    for s in seeds:
        port, ev = open_world("physics", 7000 + s, overrides=over); b = BayesBank(0); learn(port, b, "infogain", 200, s); ev.close(); Ms = [[] for _ in b.hyps] if Ms is None else Ms
        for k in range(len(b.hyps)): Ms[k].append((b.M[k], b.s2[k].mean()))
    pr = {}
    for k, h in enumerate(b.hyps):
        W = np.array([m for m, _ in Ms[k]]); s2 = np.median([s for _, s in Ms[k]]); m0 = W.mean(0); R = (W - m0).transpose(1, 0, 2).reshape(W.shape[1], -1); Cv = R @ R.T / R.shape[1]; Cv = .5 * Cv + .5 * np.diag(np.diag(Cv)) + 1e-6 * np.eye(len(Cv)); L = np.linalg.inv(Cv / s2); pr[h] = (m0, (L + L.T) / 2)
    return pr


class PosOnly:
    """Observation processor for worlds that hide velocity: rebuilds it from successive positions (or, memoryless, leaves it at zero)."""
    def __init__(self, port, memory=True): self.p, self.m, self.spec = port, memory, port.spec
    def reset(self): self.x = np.array(self.p.reset()); return [*self.x, 0, 0]
    def step(self, a): o, r, d, i = self.p.step(a); o = np.array(o); v = 10 * (o - self.x) * self.m; self.x = o; return [*o, *v], r, d, i


_PRIOR = None


def e6(seed, c):
    global _PRIOR; out = []
    # (a) interpolation vs extrapolation: learners only ever see the inner region
    for n in (300, 3000):
        port, ev = open_world("physics", seed); d = []; r = np.random.default_rng([seed, 8]); ex = _Smooth(seed); mem = Memory(0); z = mem.reset(port.reset())
        while len(d) < n:
            a = ex.act(z); o, _, done, _ = port.step(a); q = (z.copy(), a, np.array(o)); z = mem.push(a, o)
            if np.abs(q[0][:2]).max() < .5 and np.abs(q[2][:2]).max() < .5: d.append(q)
            if done or np.abs(z[:2]).max() >= .5: z = mem.reset(port.reset()); ex.reset()
        Z, A, O2 = (np.array([q[i] for q in d]) for i in range(3)); b = BayesBank(0); [b.update(*q, refit=False) for q in d]; b._fit(); net = NeuralEnsemble(seed, steps=2500 if n == 300 else 12000).fit(Z, A, O2)
        ti = physics_testset(ev, seed, 300, pos=.5, vel=.6); to = physics_testset(ev, seed + 1, 300, pos=.95, vel=.6, inner=.6)
        for nm, m in (("Bayesian bank", b), ("neural ensemble", net)):
            for w, t in (("inside", ti), ("outside", to)):
                if nm[0] == "B": _, ep, nz, _ = b.predict(t[0], t[1][:, 0]); sd = float(np.sqrt(np.mean(ep)))
                else: sd = float(np.sqrt(np.mean(net.predict(t[0], t[1][:, 0])[1][:, 2:] ** 2)))
                out.append(dict(kind="region", seed=seed, model=nm, n=n, where=w, err=physics_scores(m.dyn, t)["one"], claimed=sd))
        ev.close()
    # (b) transfer of a prior learned from other worlds, to in-range and out-of-range worlds
    if _PRIOR is None: _PRIOR = make_prior(range(c["sources"]))
    for tag, ov in (("familiar family", {}), ("alien parameters", None)):
        if ov is None: r = np.random.default_rng([seed, 9]); ov = dict(gain=r.uniform(3, 4), theta=r.choice([-1, 1]) * r.uniform(2.2, 3.1), drag=r.uniform(1.6, 2.4))
        for nm, pr in (("from scratch", None), ("transferred prior", _PRIOR)):
            port, ev = open_world("physics", seed, overrides=ov); b = BayesBank(0, prior=pr); t = physics_testset(ev, seed); out.append(dict(kind="transfer", seed=seed, tag=tag, cond=nm, n=0, **physics_scores(b.dyn, t)))
            learn(port, b, "infogain", max(c["budgets"]), seed, c["budgets"], lambda n: out.append(dict(kind="transfer", seed=seed, tag=tag, cond=nm, n=n, **physics_scores(b.dyn, t)))); ev.close()
    # (c) frozen model carried to new starts, and to a different world
    port, ev = open_world("physics", seed); b = BayesBank(0); learn(port, b, "infogain", 300, seed); out.append(dict(kind="carry", seed=seed, cond="same world, new starts", **physics_scores(b.dyn, physics_testset(ev, seed + 77)))); ev.close(); port, ev = open_world("physics", seed + 3000); out.append(dict(kind="carry", seed=seed, cond="different world", **physics_scores(b.dyn, physics_testset(ev, seed)))); ev.close()
    # (d) corrupted senses
    for nm, kw, wrap, tol in (("clean", {}, None, 0), ("noise 0.01", dict(obs_noise=.01), None, 0), ("noise 0.01, wall-aware", dict(obs_noise=.01), None, .04), ("noise 0.03", dict(obs_noise=.03), None, 0), ("noise 0.03, wall-aware", dict(obs_noise=.03), None, .12), ("velocity hidden, with memory", dict(hide_velocity=True), True, 0), ("velocity hidden, no memory", dict(hide_velocity=True), False, 0)):
        port, ev = open_world("physics", seed, **kw); p = PosOnly(port, wrap) if wrap is not None else port; b = BayesBank(0)
        if tol:
            up = b.update
            def upd(z, a, o, r=0.0, refit=True, up=up): 
                if max(np.abs(o[:2]).max(), np.abs(z[:2]).max()) < 1 - tol: up(z, a, o, r)
            b.update = upd
        learn(p, b, "random-smooth", 300, seed); s = physics_scores(b.dyn, physics_testset(ev, seed)); out.append(dict(kind="senses", seed=seed, cond=nm, **s)); ev.close()
    return out


def e7(seed, c):
    out = []; port, ev = open_world("physics", seed); test = physics_testset(ev, seed, 300); b = BayesBank(0); data = learn(port, b, "infogain", 300, seed); Z, A, O2 = (np.array([q[i] for q in data]) for i in range(3)); O = oracle(ev, 0); add = lambda **k: out.append(dict(seed=seed, **k)); true1 = test[2][:, 0, 2:4]
    add(kind="alt", cond="Bayesian bank", **physics_scores(b.dyn, test)); r = np.random.default_rng([seed, 10])
    s = BayesBank(0); pm = r.permutation(300); [s.update(Z[i], A[i], np.r_[Z[i][:2] * .9, Z[i][2:4] + O2[j][2:4] - Z[j][2:4]], refit=False) for i, j in enumerate(pm)]; s._fit(); s.banks[s.map].kappa = b.banks[b.map].kappa; add(kind="alt", cond="same learner, outcomes shuffled", **physics_scores(s.dyn, test))
    F = np.hstack([Z, A]); mu, sd = F.mean(0), F.std(0); Q = np.hstack([test[0], test[1][:, 0]]); near = np.argsort((((Q[:, None] - F[None]) / sd) ** 2).sum(2), 1)[:, :3]; dv = (O2 - Z[:, :4])[:, 2:4]; add(kind="alt", cond="memorise: 3 nearest transitions", one=float(np.sqrt(np.mean((Q[:, 2:4] + dv[near].mean(1) - true1) ** 2))), multi=None)
    lin = BayesBank(0, hyps=[(0, 0, 0)]); [lin.update(*q[:3], refit=False) for q in data]; lin._fit(); lin.banks[0].kappa = b.banks[b.map].kappa; add(kind="alt", cond="one linear law, no hypotheses", **physics_scores(lin.dyn, test)); add(kind="alt", cond="nothing ever changes", one=float(np.sqrt(np.mean((Q[:, 2:4] - true1) ** 2))), multi=float(np.sqrt(np.mean(np.sum((test[0][:, :2] - test[2][:, -1, :2]) ** 2, 1)))))
    # calibration on fresh noisy data under a different behaviour policy, free flight only
    cal = {}; port2, ev2 = open_world("physics", seed); 
    for n in (60, 300):
        bb = BayesBank(0); [bb.update(*q[:3], refit=False) for q in data[:n]]; bb._fit(); mem = Memory(0); z = mem.reset(port2.reset()); ex = _Smooth(seed + 9); zs = []
        for _ in range(400):
            a = ex.act(z); m, e, nz, lev = bb.predict(z, a); o, _, done, _ = port2.step(a); o = np.array(o)
            if np.abs(o[:2]).max() < 1 - 1e-9: zs += list((o[2:4] - z[2:4] - m[0]) / np.sqrt(e[0] + nz))
            z = mem.push(a, o)
            if done: z = mem.reset(port2.reset())
        zs = np.abs(zs); add(kind="calib", n=n, cov50=float((zs < .674).mean()), cov90=float((zs < 1.645).mean()), cov95=float((zs < 1.96).mean()))
    ev2.close()
    # does predicted information gain match realised gain? expected KL(posterior||prior) of coefficients vs realised log-det change
    bb = BayesBank(0); [bb.update(*q[:3], refit=False) for q in data[:60]]; bb._fit(); k = bb.map; acts = smooth_actions(r, 1, 15, 2, -1, 1); g = bb.info(data[60][0], acts, top=1)[0][0]; ZZ, _ = bb.dyn.rollout(data[60][0], acts); f = bb._phi(k, np.vstack([data[60][0], ZZ[0, :-1]]), acts[0]); exact = bb.Y * .5 * np.linalg.slogdet(np.eye(15) + f @ bb.cov[k] @ f.T)[1]; add(kind="eig", kernel=float(g), exact=float(exact))
    # planning with deliberately damaged coefficients
    tasks = make_tasks(seed, 4); W = np.ctypeslib.as_array(b.banks[b.map].W); keep = W.copy(); tp, te = open_world("physics", seed, episode=10 ** 9)
    for dmg in (0, .1, .25, .5, 1.0):
        nW = b.M[b.map].size; W[:] = keep; W[:nW] *= 1 + dmg * r.normal(size=nW); err = physics_scores(b.dyn, test)["one"]; sc = [run_task(tp, te, mpc(lambda: b.dyn, seed), t, 80)[0] for t in tasks]; add(kind="damage", dmg=dmg, one=err, success=float(np.mean(sc)))
    W[:] = keep; te.close(); ev.close()
    # rules outside the agent's grammar
    for oc in (False, True):
        port, ev = open_world("rules", seed, out_of_class=oc, flaky=False); a = RuleAgent(seed)
        for _ in range(50): x = a.choose("infogain"); a.update(x, port.query(CONFIGS[x]))
        add(kind="misfit", oc=oc, z=a.misfit(), acc=float((a.verdict() == (np.array(ev.truth()["table"]) > 0)).mean())); ev.close()
    return out
