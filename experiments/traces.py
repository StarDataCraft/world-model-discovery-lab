"""Records complete runs (what the agent saw, believed, predicted and planned) for the film and the live lab."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import exps
from exps import *

G = 21; AX = np.linspace(-1, 1, G); GRID = np.array([(x, y) for y in AX for x in AX])


def true_field(ev):
    Z = np.zeros((len(GRID), 10)); Z[:, :2] = GRID * .999; P, _ = oracle(ev, 0).rollout(Z, np.zeros((len(Z), 1, 2))); return P[:, 0, 2:4]


def physics_trace(seed, strategy="infogain", budget=300, explorer=None, overrides=None, every=1, test_every=5):
    port, ev = open_world("physics", seed, overrides=overrides); b = BayesBank(0); test = physics_testset(ev, seed); T = dict(z=[], a=[], o=[], pred=[], psd=[], prob=[], field=[], sd=[], err=[], start=[])
    def step(t, z, a, o, r, pred, ex):
        T["z"].append(z[:4].copy()); T["a"].append(a); T["o"].append(o); T["pred"].append(z[2:4] + pred[0][0]); T["psd"].append(np.sqrt(pred[1][0] + pred[2])); T["prob"].append(b.prob.copy()); T["start"].append(int(np.abs(z[4:]).sum() == 0))
        if t % every == 0: m, lev = b.force(GRID); T["field"].append(m); T["sd"].append(np.sqrt(lev * b.s2[b.map].mean()))
        if t % test_every == 0 or t == budget - 1: T["err"].append((t + 1, physics_scores(b.dyn, test)["one"]))
    learn(port, b, strategy, budget, seed, explorer=explorer, on_step=step); T = {k: np.array(v) for k, v in T.items()}; T["true_field"] = true_field(ev); T["truth"] = ev.truth(); T["hyps"] = [b.name(k) for k in range(len(b.hyps))]; T["hyp_codes"] = np.array(b.hyps); ev.close(); return T, b


def plan_trace(seed, bank, task, pol=None, overrides=None):
    port, ev = open_world("physics", seed, episode=10 ** 9, overrides=overrides); tr = []; res = run_task(port, ev, pol or mpc(lambda: bank.dyn, seed), task, 80, tr); mem = task[0]; paths = []
    for z, a, plan in tr:
        paths.append(None if plan is None else plan)
    # imagined futures under the agent's own model
    out = []; z = np.zeros(10); z[:2] = task[0]
    for (zn, a, plan) in tr:
        if plan is not None: P, _ = bank.dyn.rollout(z, plan[None]); out.append(np.vstack([z[:2], P[0, :, :2]]))
        z = zn
    ev.close(); return dict(path=np.vstack([task[0]] + [t[0][:2] for t in tr]), imagined=out, success=res[0], hazard=res[1], steps=res[2])


def shift_trace(seed, before=300, pre=60, after=200):
    """The law changes (steering rotates by 60 degrees) while the agent is at work."""
    port, ev = open_world("physics", seed); b = BayesBank(0); learn(port, b, "infogain", before, seed); t0 = ev.truth(); mon = Monitor(); ex = _S(seed + 1); mem = Memory(0); z = mem.reset(port.reset()); wait = None; win = []; T = dict(z=[], o=[], pred=[], c=[], z2=[], err=[], event=[]); test = physics_testset(ev, seed)
    for i in range(pre + after):
        if i == pre: ev.shift(theta=t0["theta"] + (1.05 if t0["theta"] < 0 else -1.05)); test = physics_testset(ev, seed)
        a = ex.act(z); m, e, nz, lev = b.predict(z, a); o, _, done, _ = port.step(a); o = np.array(o); y = o[2:4] - z[2:4]; free = np.abs(o[:2]).max() < 1 - 1e-9; odd = False; evn = ""
        T["z"].append(z[:4].copy()); T["o"].append(o); T["pred"].append(np.r_[z[:2] + b.banks[b.map].kappa * (z[2:4] + m[0]), z[2:4] + m[0]])
        if free:
            al, _, z2 = mon.check(m[0], e[0], nz, lev[0], y); odd = z2 > 25; T["z2"].append(z2)
            if wait is None and al: wait = i; win = []; evn = "alarm"
            elif wait is not None:
                win.append((z.copy(), a, y))
                if len(win) == 25:
                    _, v = diagnose(b, win); evn = v; wait = None; mon.reset()
                    if v == "new":
                        kap = b.banks[b.map].kappa; b = BayesBank(0)
                        for q in win: v2 = q[0][2:4] + q[2]; b.update(q[0], q[1], np.r_[np.clip(q[0][:2] + kap * v2, -.999, .999), v2], refit=False)
                        b._fit()
        else: T["z2"].append(np.nan)
        if wait is None and not odd: b.update(z, a, o)
        T["c"].append(mon.c); T["event"].append(evn); T["err"].append(physics_scores(b.dyn, test)["one"]); z = mem.push(a, o)
        if done: z = mem.reset(port.reset()); ex.reset()
    ev.close(); T["pre"] = pre; return T


_S = exps._Smooth


def causal_trace(seed, obs=50, batches=12, m=5, **kw):
    port, ev = open_world("causal", seed, **kw); g = GraphPosterior(5); rng = np.random.default_rng([seed, 6]); g.add(port.observe(obs)); g.refit(); E = [g.edges()]; act = []
    for _ in range(batches): i, v = choose_intervention(g, port.spec, "infogain", rng); g.add(port.intervene(i, v, m), i); g.refit(); E.append(g.edges()); act.append((i, v))
    tr = ev.truth(); C = np.corrcoef(g.X[:obs].T); ev.close(); return dict(edges=np.array(E), acts=act, W=np.array(tr["W"]), corr=C, X=g.X)


def demo(seed, start, action, n):
    """What a person would see with the remote in hand: one held button, no noise."""
    port, ev = open_world("physics", seed, proc_noise=0.0, episode=10 ** 9); o = [ev.reset([*start, 0, 0])[:2]] + [port.step(action)[0][:2] for _ in range(n)]; ev.close(); return np.array(o)


if __name__ == "__main__":
    import pickle, json
    raw = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "raw"); r1 = json.load(open(raw + "/e1_active_passive.json"))["rows"]; f = {r["seed"]: r["one"] for r in r1 if r["cond"] == "design own experiments" and r["n"] == 300}; med = sorted(f, key=f.get)[len(f) // 2 - 1 + 0]
    f = {r["seed"]: r["err"] for r in json.load(open(raw + "/e2_strategies.json"))["rows"] if r["world"] == "causal" and r["cond"] == "infogain" and r["n"] == 60}; cs = sorted(f, key=f.get)[len(f) // 2 - 1]
    print("median worlds", med, cs); seed = med; T, b = physics_trace(seed); st = {"p": np.zeros(2)}; r = np.random.default_rng([seed, 5])
    def cautious(t, z): st["p"] = .8 * st["p"] + .15 * r.normal(size=2); return np.clip(st["p"] - .4 * z[:2] - .2 * z[2:4], -1, 1)
    P, pb = physics_trace(seed, explorer=Replay(cautious)); tasks = make_tasks(seed, 6); _, b20 = physics_trace(seed, budget=20)
    plans = [dict(task=t, before=plan_trace(seed, BayesBank(0), t), early=plan_trace(seed, b20, t), after=plan_trace(seed, b, t), watcher=plan_trace(seed, pb, t)) for t in tasks]; S = shift_trace(seed); C = causal_trace(cs)
    pickle.dump(dict(seed=seed, cseed=cs, demo=dict(right=demo(seed, (-.1, -.3), (1, 0), 14), still=demo(seed, (-.05, .45), (0, 0), 18)), active=T, passive=P, plans=plans, shift=S, causal=C), open(os.path.join(raw, "..", "traces.pkl"), "wb"))
    for p in plans: print({k: (p[k]["success"], p[k]["hazard"], p[k]["steps"]) for k in ("before", "early", "after", "watcher")})
    print([(i - S["pre"], e) for i, e in enumerate(S["event"]) if e], np.round(np.array(S["err"])[[59, 60, 90, 120, 200, 259]], 4)); print("err", np.round(T["err"][[0, 4, 8, 16, 30, -1]], 4).tolist(), "passive", P["err"][-1]); print("truth", T["truth"]); print(np.round(C["edges"][[0, 2, 5, 12]], 2)); print((C["W"] != 0).astype(int), C["acts"]); print("prob", [T["hyps"][i] for i in T["prob"].argmax(1)[[5, 10, 20, 40, 80, 299]]])
