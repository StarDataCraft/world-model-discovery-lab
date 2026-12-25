import ctypes as C, os
import numpy as np
from ..agent.native import build, fn, dbl
from ..agent.models import Dyn
from ..agent.control import smooth_actions

_o = build(os.path.join(os.path.dirname(__file__), "..", "worlds", "oracle.c"), fast=False)


def oracle(ev, domain):
    """True noiseless dynamics. Built from the evaluator pipe, only ever given to oracle baselines and scoring."""
    c = ev.ctx(); return Dyn(fn("phys_true" if domain == 0 else "eco_true", _o), (dbl * len(c))(*c), 10 if domain == 0 else 6, 2 if domain == 0 else 3)


def physics_testset(ev, seed, N=200, H=10, pos=1.0, vel=1.0, inner=None):
    r = np.random.default_rng([seed, 991]); z = np.zeros((N, 10)); z[:, :2] = r.uniform(-pos, pos, (N, 2)); z[:, 2:4] = r.uniform(-vel, vel, (N, 2)); z[:, 4:] = r.uniform(-1, 1, (N, 6))
    if inner is not None:  # keep only starts outside the inner box
        k = np.abs(z[:, :2]).max(1) < inner; z[k, 0] = np.sign(z[k, 0]) * r.uniform(inner, 1, k.sum())
    A = smooth_actions(r, N, H, 2, -1, 1); T, _ = oracle(ev, 0).rollout(z, A); return z, A, T


def physics_scores(dyn, test):
    z, A, T = test; P, _ = dyn.rollout(z, A)
    return dict(one=float(np.sqrt(np.mean((P[:, 0, 2:4] - T[:, 0, 2:4]) ** 2))), multi=float(np.sqrt(np.mean(np.sum((P[:, -1, :2] - T[:, -1, :2]) ** 2, 1)))))


def ecology_testset(ev, seed, N=150, H=10):
    """Held-out trajectories start at rest states so the agent-side effort memory (all zero) is valid."""
    r = np.random.default_rng([seed, 992]); K = np.array(ev.truth()["K"]); z = np.zeros((N, 6)); z[:, :3] = K * r.uniform(0.15, 1.0, (N, 3)); A = r.uniform(0, 1, (N, 1, 3)) * np.ones((1, H, 1)); A = np.clip(A + 0.1 * r.normal(size=A.shape), 0, 1)
    T, rw = oracle(ev, 1).rollout(z, A); return z, A, T, rw


def ecology_scores(dyn, test):
    z, A, T, _ = test; Z = np.zeros((len(z), 12)); Z[:, :3] = z[:, :3]; P, _ = dyn.rollout(Z, A)
    return dict(one=float(np.sqrt(np.mean((P[:, 0, :3] - T[:, 0, :3]) ** 2))), multi=float(np.sqrt(np.mean((P[:, -1, :3] - T[:, -1, :3]) ** 2))))
