"""Tunes the reactive baseline on 24 worlds that are never used for evaluation, so the comparison in experiment 4 is against a strong opponent."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import exps
from wmdl.worlds import open_world


def world(seed, cands, steered):
    port, ev = open_world("physics", seed, episode=10 ** 9); t = ev.truth(); c, s = np.cos(t["theta"]), np.sin(t["theta"]); S = np.linalg.inv(t["gain"] * np.array([[c, -s], [s, c]])) if steered else np.eye(2)
    out = [np.mean([exps.run_task(port, ev, exps.reflex(th, S), k, 80)[0] for k in exps.make_tasks(seed, 4)]) for th in cands]; ev.close(); return out


if __name__ == "__main__":
    r = np.random.default_rng(0); C = [[2, 1.2, 1.2, .8, .3]] + [[r.uniform(.3, 5), r.uniform(.1, 3), r.uniform(0, 4), r.uniform(0, 4), r.uniform(.1, .5)] for _ in range(160)]; res = {}
    from functools import partial
    for name, st in (("plain", False), ("steered", True)):
        with ProcessPoolExecutor(2) as ex: M = np.array(list(ex.map(partial(world, cands=C, steered=st), range(2000, 2024)))).mean(0)
        res[name] = [float(round(v, 3)) for v in C[int(M.argmax())]]; print(name, res[name], "tuning success", M.max(), "default", M[0])
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reflex_params.json"), "w"))
