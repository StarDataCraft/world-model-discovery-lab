"""python experiments/run_all.py [e1 e2 ...] [--quick]   Raw per-seed measurements go to results/raw/<name>.json (existing files with the same config are reused)."""
import hashlib, json, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from functools import partial
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import exps

if __name__ == "__main__":
    cfg = json.load(open(os.path.join(here, "config.json"))); quick = "--quick" in sys.argv; want = [a for a in sys.argv[1:] if a[0] == "e"]; raw = os.path.join(here, "..", "results", "raw_quick" if quick else "raw"); os.makedirs(raw, exist_ok=True)
    for name, c in cfg.items():
        k = name.split("_")[0]
        if name == "workers" or (want and k not in want): continue
        n = max(c["seeds"], c.get("rule_seeds", 0)) if not quick else 3; key = hashlib.sha1((json.dumps(c, sort_keys=True) + str(n)).encode()).hexdigest(); path = os.path.join(raw, name + ".json")
        if os.path.exists(path) and json.load(open(path))["key"] == key and "--force" not in sys.argv: print(name, "cached"); continue
        t = time.time()
        with ProcessPoolExecutor(cfg["workers"]) as ex: rows = [r for rs in ex.map(partial(getattr(exps, k), c=c), range(n)) for r in rs]
        json.dump(dict(key=key, config=c, seeds=n, rows=rows), open(path, "w")); print(name, len(rows), "rows", round(time.time() - t, 1), "s", flush=True)
