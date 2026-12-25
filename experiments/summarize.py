"""Turns results/raw/*.json into results/summary.json and results/tables.md. No number in the report or film is typed by hand from memory; they all come from here."""
import json, os, pickle, sys
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wmdl.evalkit.stats import ci, paired
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); L = lambda n: json.load(open(os.path.join(R, "raw", n + ".json")))["rows"]
S, MD = {}, []
def col(rows, m, **k): d = {r["seed"]: r[m] for r in rows if all(r.get(a) == b for a, b in k.items()) and r.get(m) is not None}; return [d[s] for s in sorted(d)]
def gm(a, b): p = paired(np.log(a), np.log(b)); return [float(np.exp(p["diff"])), float(np.exp(p["lo"])), float(np.exp(p["hi"])), p["p"], p["dz"], p["a_below_b"]]
def table(title, head, rows): MD.append(f"\n### {title}\n\n| " + " | ".join(map(str, head)) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows))
f3 = lambda x: f"{x:.3f}"; pc = lambda c: f"{100 * c[0]:.0f}% [{100 * c[1]:.0f}, {100 * c[2]:.0f}]"; rt = lambda g: f"{g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}], p={g[3]:.4f}, d_z={g[4]:.2f}"

e = L("e1_active_passive"); C = list(dict.fromkeys(r["cond"] for r in e)); own = C[-1]
S["e1"] = dict(median_300={c: float(np.median(col(e, "one", cond=c, n=300))) for c in C}, curves={c: {n: float(np.median(col(e, "one", cond=c, n=n))) for n in (20, 40, 80, 150, 300)} for c in C}, ratios={c: gm(col(e, "one", cond=own, n=300), col(e, "one", cond=c, n=300)) for c in C[:-1]}); S["e1"]["ratio_cautious"] = S["e1"]["ratios"]["watch a cautious operator"]
table("E1 one-step error after n steps (median of 40 worlds)", ["condition", 20, 40, 80, 150, 300, "own / this at 300 [95% CI]"], [[c] + [f3(S["e1"]["curves"][c][n]) for n in (20, 40, 80, 150, 300)] + ["" if c == own else rt(S["e1"]["ratios"][c])] for c in C])
e = L("e2_strategies"); S["e2"] = {}
for w, m, ns in (("physics", "multi", (40, 80, 150, 300)), ("ecology", "multi", (40, 80, 120, 200))):
    C = list(dict.fromkeys(r["cond"] for r in e if r["world"] == w)); S["e2"][w] = {c: dict(curve={n: float(np.median(col(e, m, world=w, cond=c, n=n))) for n in ns}, ratio=None if c == "infogain" else gm(col(e, m, world=w, cond="infogain", n=ns[-1]), col(e, m, world=w, cond=c, n=ns[-1]))) for c in C}
    table(f"E2 {w}: 10-step open-loop error (median)", ["strategy", *ns, f"infogain / this at {ns[-1]}"], [[c] + [f3(v["curve"][n]) for n in ns] + ["" if not v["ratio"] else rt(v["ratio"])] for c, v in S["e2"][w].items()])
for w in ("rules", "rules, one flaky switch"):
    C = ("random", "greedy", "uncertainty", "infogain"); S["e2"][w] = {c: {n: ci(col(e, "exact", world=w, cond=c, n=n)) for n in (10, 20, 30, 60)} for c in C}; S["e2"][w + " share"] = {c: float(np.mean(col(e, "flaky_share", world=w, cond=c, n=60))) for c in C}
    table(f"E2 {w}: exact rule recovered", ["strategy", 10, 20, 30, 60, "queries spent on the flaky setting"], [[c] + [pc(S["e2"][w][c][n]) for n in (10, 20, 30, 60)] + [f"{100 * S['e2'][w + ' share'][c]:.0f}%"] for c in C])
    p = paired(col(e, "acc", world=w, cond="infogain", n=20), col(e, "acc", world=w, cond="uncertainty", n=20)); S["e2"][w + " ig-unc acc20"] = p
C = ("observe only", "random", "uncertainty", "infogain"); S["e2"]["causal"] = {c: {n: float(np.mean(col(e, "err", world="causal", cond=c, n=n))) for n in (0, 5, 10, 20, 40, 60)} for c in C}
S["e2"]["causal p"] = {n: paired(col(e, "err", world="causal", cond="infogain", n=n), col(e, "err", world="causal", cond="random", n=n)) for n in (10, 20, 60)}
table("E2 causal worlds: expected wrong edges after n extra samples", ["strategy", 0, 5, 10, 20, 40, 60], [[c] + [f"{v:.2f}" for v in S["e2"]["causal"][c].values()] for c in C])

e = L("e3_causal"); tags = list(dict.fromkeys(r["tag"] for r in e)); S["e3"] = dict(audit={}, graph={}, do={})
for t in tags:
    q = Counter((r["kind"], r["true"], r["said"]) for r in e if r["tag"] == t and r["kind"] in ("conf", "effect")); S["e3"]["audit"][t] = {f"{k[0]}|true={k[1]}|said={k[2]}": v for k, v in q.items()}
    S["e3"]["graph"][t] = {c: dict(f1=ci(col(e, "f1", kind="graph", tag=t, cond=c)), extra=ci(col(e, "extra", kind="graph", tag=t, cond=c))) for c in ("graph, passive data", "graph, interventions")}; S["e3"]["do"][t] = {k: ci(col(e, k, kind="do", tag=t)) for k in ("r2", "regression", "graph, passive data", "graph, interventions")}
q = S["e3"]["audit"]["one hidden cause"]; g = lambda k: q.get(k, 0); S["e3"]["hidden"] = dict(found=g("conf|true=True|said=True"), present=sum(v for k, v in q.items() if k.startswith("conf|true=True")), false=g("conf|true=False|said=True"), absent=sum(v for k, v in q.items() if k.startswith("conf|true=False")), worlds=len({r["seed"] for r in e}))
table("E3 pairwise audit (counts)", ["setting", "question", "truth", "said yes", "said no", "said cannot tell"], [[t, k, tr] + [S["e3"]["audit"][t].get(f"{k}|true={tr}|said={s}", 0) for s in (True, False, None)] for t in tags for k in ("effect", "conf") for tr in (True, False)])
table("E3 predicting do() outcomes: RMSE", ["setting", "observational R2 of the predictor", "regression", "graph from passive data", "graph from interventions", "edge F1 passive", "edge F1 interventions"], [[t] + [f"{S['e3']['do'][t][k][0]:.2f}" for k in ("r2", "regression", "graph, passive data", "graph, interventions")] + [f"{S['e3']['graph'][t][c]['f1'][0]:.2f}" for c in S["e3"]["graph"][t]] for t in tags])

e = L("e4_planning"); S["e4"] = dict(physics={}, hazard={}, ecology={}, eco_loss={}); ph = [r for r in e if r["world"] == "physics"]
def per(rows, m, c, n): return [np.mean([r[m] for r in rows if r["cond"] == c and r["n"] == n and r["seed"] == s]) for s in sorted({r["seed"] for r in rows})]
K = list(dict.fromkeys((r["cond"], r["n"]) for r in ph)); O = per(ph, "success", "learned model", 300)
for c, n in K: S["e4"]["physics"][f"{c}|{n}"] = ci(per(ph, "success", c, n)); S["e4"]["hazard"][f"{c}|{n}"] = ci(per(ph, "hazard", c, n))
S["e4"]["vs"] = {f"{c}|{n}": paired(O, per(ph, "success", c, n)) for c, n in K if (c, n) != ("learned model", 300)}
table("E4 body: reach goal without entering a hazard", ["controller", "steps of experience", "success [95% CI]", "hazard entry", "learned(300) minus this", "p"], [[c, n, pc(S["e4"]["physics"][f"{c}|{n}"]), pc(S["e4"]["hazard"][f"{c}|{n}"])] + (["", ""] if f"{c}|{n}" not in S["e4"]["vs"] else [f"{100 * S['e4']['vs'][f'{c}|{n}']['diff']:+.0f} pts", f"{S['e4']['vs'][f'{c}|{n}']['p']:.4f}"]) for c, n in K])
ec = [r for r in e if r["world"] == "ecology"]; K = list(dict.fromkeys((r["cond"], r["n"]) for r in ec)); o = np.array(per(ec, "total", "true laws (oracle)", 0))
for c, n in K: S["e4"]["ecology"][f"{c}|{n}"] = dict(rel=ci(np.array(per(ec, "total", c, n)) / o), collapsed=ci(per(ec, "collapsed", c, n)))
S["e4"]["eco_vs_const"] = paired(per(ec, "total", "learned model", 200), per(ec, "total", "best constant effort", 200))
table("E4 stocks: 100-step value relative to the oracle", ["policy", "steps of experience", "value / oracle [95% CI]", "stocks collapsed (of 3)"], [[c, n, pc(S["e4"]["ecology"][f"{c}|{n}"]["rel"]), f"{S['e4']['ecology'][f'{c}|{n}']['collapsed'][0]:.2f}"] for c, n in K])

e = L("e5_shift"); S["e5"] = dict(detect={}, err={}, verdicts={}); sh = list(dict.fromkeys(r["shift"] for r in e)); md = list(dict.fromkeys(r["mode"] for r in e))
for s in sh:
    q = [r for r in e if r["shift"] == s and r["mode"] == "monitor + relearn"]; d = [r["detect"] for r in q if r["detect"] is not None]; S["e5"]["detect"][s] = dict(rate=float(np.mean([r["detect"] is not None for r in q])), median_delay=float(np.median(d)) if d else None, p90=float(np.percentile(d, 90)) if d else None, false_before=int(sum(r["false_before"] for r in q)), n=len(q)); first = [next((x["verdict"] for x in r["diag"] if x["t"] >= 0), None) for r in q]; S["e5"]["verdicts"][s] = dict(Counter(map(str, first)))
    S["e5"]["err"][s] = {m: {t: float(np.median([r["curve"][t] for r in e if r["shift"] == s and r["mode"] == m])) for t in ("1", "25", "50", "100", "200")} for m in md}
S["e5"]["mon_vs_keep"] = {s: gm([r["curve"]["200"] for r in e if r["shift"] == s and r["mode"] == "monitor + relearn"], [r["curve"]["200"] for r in e if r["shift"] == s and r["mode"] == "keep old model"]) for s in sh}
S["e5"]["mon_vs_forget"] = {s: gm([r["curve"]["200"] for r in e if r["shift"] == s and r["mode"] == "monitor + relearn"], [r["curve"]["200"] for r in e if r["shift"] == s and r["mode"] == "forget continuously"]) for s in sh}
table("E5 detection", ["change", "alarm rate", "median delay (steps)", "p90", "false alarms before change", "first diagnosis"], [[s, f"{v['rate']:.2f}", v["median_delay"], v["p90"], f"{v['false_before']} in {v['n']} runs", S["e5"]["verdicts"][s]] for s, v in S["e5"]["detect"].items()])
table("E5 median one-step error 50 / 200 steps after the change", ["change"] + md, [[s] + [f"{S['e5']['err'][s][m]['50']:.3f} / {S['e5']['err'][s][m]['200']:.3f}" for m in md] for s in sh])

e = L("e6_generalization"); S["e6"] = dict(region={}, transfer={}, senses={}, carry={}); md = ("Bayesian bank", "neural ensemble")
for m in md:
    for n in (300, 3000):
        i, o = (col(e, "err", kind="region", model=m, n=n, where=w) for w in ("inside", "outside")); ci_, co = (col(e, "claimed", kind="region", model=m, n=n, where=w) for w in ("inside", "outside")); S["e6"]["region"][f"{m}|{n}"] = dict(inside=float(np.median(i)), outside=float(np.median(o)), ratio=gm(o, i), claimed_in=float(np.median(ci_)), claimed_out=float(np.median(co)))
table("E6 inside vs outside the explored region", ["model", "error inside", "error outside", "outside / inside", "own claimed sd inside", "claimed sd outside"], [[k, f3(v["inside"]), f3(v["outside"]), rt(v["ratio"]), f3(v["claimed_in"]), f3(v["claimed_out"])] for k, v in S["e6"]["region"].items()])
for t in ("familiar family", "alien parameters"): S["e6"]["transfer"][t] = {n: dict(scratch=float(np.median(col(e, "one", kind="transfer", tag=t, cond="from scratch", n=n))), prior=float(np.median(col(e, "one", kind="transfer", tag=t, cond="transferred prior", n=n))), ratio=gm(col(e, "one", kind="transfer", tag=t, cond="transferred prior", n=n), col(e, "one", kind="transfer", tag=t, cond="from scratch", n=n))) for n in (0, 10, 20, 40, 80)}
table("E6 transferred prior vs from scratch", ["target worlds", "steps", "scratch", "transferred", "transferred / scratch"], [[t, n, f3(v["scratch"]), f3(v["prior"]), rt(v["ratio"])] for t in S["e6"]["transfer"] for n, v in S["e6"]["transfer"][t].items()])
for k in ("senses", "carry"):
    for c in dict.fromkeys(r["cond"] for r in e if r["kind"] == k): S["e6"][k][c] = [float(np.median(col(e, m, kind=k, cond=c))) for m in ("one", "multi")]
table("E6 degraded senses and carrying a model elsewhere", ["condition", "one-step", "10-step"], [[c, f3(v[0]), f3(v[1])] for k in ("senses", "carry") for c, v in S["e6"][k].items()])

e = L("e7_adversarial"); S["e7"] = dict(alt={c: float(np.median(col(e, "one", kind="alt", cond=c))) for c in dict.fromkeys(r["cond"] for r in e if r["kind"] == "alt")}, calib={n: {k: ci(col(e, k, kind="calib", n=n)) for k in ("cov50", "cov90", "cov95")} for n in (60, 300)}, eig_max_abs_gap=float(max(abs(r["kernel"] - r["exact"]) for r in e if r["kind"] == "eig")), damage={d: dict(err=float(np.median(col(e, "one", kind="damage", dmg=d))), success=ci(col(e, "success", kind="damage", dmg=d))) for d in (0, .1, .25, .5, 1.0)}, misfit={str(o): dict(z=ci(col(e, "z", kind="misfit", oc=o)), acc=ci(col(e, "acc", kind="misfit", oc=o))) for o in (False, True)})
z0, z1 = col(e, "z", kind="misfit", oc=False), col(e, "z", kind="misfit", oc=True); S["e7"]["misfit_auc"] = float(np.mean([[a > b for b in z0] for a in z1]))
table("E7 alternatives on the same data (one-step error, median)", ["model", "error"], [[k, f3(v)] for k, v in S["e7"]["alt"].items()]); table("E7 calibration on fresh data", ["training steps", "50% interval", "90%", "95%"], [[n] + [pc(v) for v in d.values()] for n, d in S["e7"]["calib"].items()])
table("E7 damaging the learned coefficients", ["relative damage", "one-step error", "task success"], [[d, f3(v["err"]), pc(v["success"])] for d, v in S["e7"]["damage"].items()]); table("E7 rules outside the grammar", ["outside?", "misfit z", "accuracy"], [[k, f"{v['z'][0]:.1f} [{v['z'][1]:.1f}, {v['z'][2]:.1f}]", pc(v["acc"])] for k, v in S["e7"]["misfit"].items()])
S["limits"] = dict(extrap=S["e6"]["region"]["Bayesian bank|300"]["ratio"], flaky_unc=S["e2"]["rules, one flaky switch share"]["uncertainty"], alien=S["e6"]["transfer"]["alien parameters"][80]["ratio"])
T = pickle.load(open(os.path.join(R, "traces.pkl"), "rb")); S["film_task"] = 1; S["film"] = dict(world=T["seed"], causal_world=T["cseed"])
json.dump(S, open(os.path.join(R, "summary.json"), "w"), indent=1); open(os.path.join(R, "tables.md"), "w").write("# Results tables (generated by experiments/summarize.py)\n" + "\n".join(MD) + "\n"); print("\n".join(MD))
