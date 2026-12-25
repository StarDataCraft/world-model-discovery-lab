"""Runs a hidden world in its own OS process.

Two separate pipes leave the process. The agent pipe answers only AGENT_CALLS. The evaluator pipe answers EVAL_CALLS.
Learning code receives an AgentPort and never holds the world object, its class, or the evaluator pipe.
"""
import multiprocessing as mp
from multiprocessing.connection import wait
from ..port import AgentPort

AGENT_CALLS = {"physics": {"spec", "reset", "step"}, "ecology": {"spec", "reset", "step"},
               "causal": {"spec", "observe", "intervene"}, "rules": {"spec", "query"}}
EVAL_CALLS = {"truth", "ctx", "true_state", "shift", "reset", "test_do", "test_obs"}


def _serve(kind, seed, kw, a, e):
    from .physics import PhysicsWorld
    from .ecology import EcologyWorld
    from .causal import CausalWorld
    from .rules import RuleWorld
    w = dict(physics=PhysicsWorld, ecology=EcologyWorld, causal=CausalWorld, rules=RuleWorld)[kind](seed, **kw)
    allowed = {a: AGENT_CALLS[kind], e: EVAL_CALLS}; live = [a, e]
    while live:
        for c in wait(live):
            try: name, args, kws = c.recv()
            except EOFError: live.remove(c); continue
            if name not in allowed[c] or (c is a and name == "reset" and (args or kws)):
                c.send((False, "refused: " + str(name))); continue
            try: c.send((True, getattr(w, name)(*args, **kws)))
            except Exception as ex: c.send((False, type(ex).__name__ + ": " + str(ex)))


class Evaluator:
    def __init__(self, conn, proc): self._c, self._p = conn, proc

    def __getattr__(self, name):
        def call(*a, **k):
            self._c.send((name, a, k)); ok, v = self._c.recv()
            if not ok: raise RuntimeError(v)
            return v
        return call

    def close(self): self._p.terminate(); self._p.join()


def open_world(kind, seed, **kw):
    """-> (AgentPort, Evaluator)"""
    ctx = mp.get_context("fork"); a, a2 = ctx.Pipe(); e, e2 = ctx.Pipe()
    p = ctx.Process(target=_serve, args=(kind, seed, kw, a2, e2), daemon=True); p.start(); a2.close(); e2.close()
    return AgentPort(a), Evaluator(e, p)
