import numpy as np
from wmdl.agent.models import BayesBank, Memory
from wmdl.agent.causal import GraphPosterior, all_dags
from wmdl.agent.control import learn, smooth_actions
from wmdl.agent.rules import RuleAgent, X
from wmdl.agent.monitor import Monitor
from wmdl.evalkit.truth import oracle, physics_testset, physics_scores
from wmdl.worlds import open_world


def _data(n=60, seed=0):
    r = np.random.default_rng(seed); b = BayesBank(0); mem = Memory(0); z = mem.reset([0, 0, 0, 0]); D = []
    for _ in range(n):
        a = r.uniform(-1, 1, 2); v = .9 * z[2:4] + .12 * a + .01 * r.normal(size=2); o = np.r_[np.clip(z[:2] + .1 * v, -.99, .99), v]; b.update(z, a, o); D.append((z.copy(), a, o)); z = mem.push(a, o)
    return b, D


def test_posterior_matches_textbook_ridge():
    b, D = _data(); k = b.hyps.index((0, 0, 0)); F = np.array([np.r_[a, z[2:4], 1] for z, a, o in D]); Y = np.array([o[2:4] - z[2:4] for z, a, o in D])
    np.testing.assert_allclose(b.M[k], np.linalg.solve(F.T @ F + np.eye(5) / 225, F.T @ Y), rtol=1e-8); assert b.hyps[b.map] == (0, 0, 0)


def test_evidence_equals_product_of_one_step_predictives():
    """Chain rule: log evidence must equal the sum of sequential Student-t log predictives."""
    from scipy.stats import t as T
    _, D = _data(25); b = BayesBank(0); k = 0; tot = 0.0
    for z, a, o in D:
        m, e, n, lev = (lambda f: (f @ b.M[k], None, b.s2[k], f @ b.cov[k] @ f))(b._phi(k, z, a)[0]); an = b.a0 + b.S[k]["n"] / 2
        tot += T.logpdf(o[2:4] - z[2:4], 2 * an, m, np.sqrt(n * (1 + lev))).sum(); b.update(z, a, o)
    assert abs(tot - b.logev[k]) < 1e-6


def test_information_gain_kernel_is_exact_logdet():
    b, D = _data(); z = D[-1][0]; A = smooth_actions(np.random.default_rng(1), 5, 12, 2, -1, 1); g, d = b.info(z, A, top=1); Z, _ = b.dyn.rollout(np.repeat(z[None], 5, 0), A)
    for i in range(5):
        f = b._phi(b.map, np.vstack([z, Z[i, :-1]]), A[i]); assert abs(g[i] - np.linalg.slogdet(np.eye(12) + f @ b.cov[b.map] @ f.T)[1]) < 1e-6
    assert (d >= -1e-9).all()


def test_oracle_matches_noiseless_world():
    port, ev = open_world("physics", 5, proc_noise=0.0); O = oracle(ev, 0); r = np.random.default_rng(0); z = np.zeros(10); z[:4] = ev.reset([.5, -.5, .3, .1]); A = r.uniform(-1, 1, (1, 40, 2)); P, _ = O.rollout(z, A)
    for t in range(40): o, *_ = port.step(A[0, t]); np.testing.assert_allclose(o, P[0, t, :4], atol=1e-9)
    ev.close()
    port, ev = open_world("ecology", 5, proc_noise=0.0); O = oracle(ev, 1); ev.reset([.6, .5, .4]); A = r.uniform(0, 1, (1, 40, 3)); P, R = O.rollout(np.r_[.6, .5, .4, 0, 0, 0], A)
    for t in range(40): o, rw, *_ = port.step(A[0, t]); np.testing.assert_allclose(o, P[0, t, :3], atol=1e-9); assert abs(rw - R[0, t]) < 1e-9
    ev.close()


def test_dag_count_and_score_equivalence():
    assert [len(all_dags(n)) for n in (2, 3, 4, 5)] == [3, 25, 543, 29281]
    r = np.random.default_rng(0); x = r.normal(size=200); y = 1.5 * x + r.normal(size=200); g = GraphPosterior(2); g.add(np.c_[x, y]); g.refit(); E = g.edges(); assert abs(E[0, 1] - E[1, 0]) < 1e-9 and E[0, 1] > .49
    g.add(np.c_[np.full(20, 2.), 3 + r.normal(size=20)], 0); g.refit(); assert g.edges()[0, 1] > .99  # direction only appears once x is manipulated


def test_rule_information_ignores_pure_noise_but_entropy_does_not():
    a = RuleAgent(0); keep = [i for i, f in enumerate(a.flaky) if f == (2, 1)]; m = np.full_like(a.lp, -1e9); m[7, keep[0]] = 0; a.lp = m; f = X[:, 2] == 1
    assert a.info().max() < 1e-6 and a.h(a.predict())[f].min() > .69


def test_monitor_ignores_one_glitch_but_catches_persistent_error():
    m = Monitor(); z = np.zeros(2); one = np.ones(2) * 1e-4; fired = [m.check(z, 0 * one, one, .01, np.full(2, .5 if i == 5 else .009))[0] for i in range(60)]; assert not any(fired)
    m = Monitor(); assert any(m.check(z, 0 * one, one, .01, np.full(2, .03))[0] for _ in range(10))


def test_end_to_end_learning_beats_untrained_and_is_deterministic():
    s = []
    for _ in range(2):
        port, ev = open_world("physics", 9); b = BayesBank(0); t = physics_testset(ev, 9); e0 = physics_scores(b.dyn, t)["one"]; learn(port, b, "infogain", 150, 9); s.append(physics_scores(b.dyn, t)["one"]); ev.close()
    assert s[0] == s[1] and s[0] < .4 * e0
