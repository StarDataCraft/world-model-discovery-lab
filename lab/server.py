"""Local interactive laboratory: python lab/server.py  ->  http://127.0.0.1:8765
Runs real experiments on request. Ground truth is sent in a separate `evaluator` object that the page hides until asked."""
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "experiments"))
import numpy as np
import traces as T
from wmdl.agent.control import STRATEGIES

RANGES = {"gain": (.2, 4), "theta": (-3.14, 3.14), "drag": (0, 3), "delay": (0, 3)}


def physics(q):
    s = q.get("strategy", "infogain"); assert s in STRATEGIES; seed = min(max(int(q.get("seed", 14)), 0), 10 ** 6); n = min(max(int(q.get("budget", 150)), 10), 400); ov = {}
    for k, (lo, hi) in RANGES.items():
        if q.get(k): ov[k] = min(max(float(q[k]), lo), hi)
    if "delay" in ov: ov["delay"] = int(ov["delay"])
    D, b = T.physics_trace(seed, s, n, overrides=ov or None, every=3); task = T.make_tasks(seed, 1)[0]; P = T.plan_trace(seed, b, task, overrides=ov or None)
    return dict(z=D["z"], o=D["o"], a=D["a"], pred=D["pred"], psd=D["psd"], prob=D["prob"], hyps=D["hyps"], field=D["field"], sd=D["sd"], err=D["err"], start=D["start"], plan=dict(path=P["path"], imagined=P["imagined"][::2], success=P["success"], hazard=P["hazard"], goal=task[1], hazards=task[2]), evaluator=dict(field=D["true_field"], truth=D["truth"]))


def causal(q):
    C = T.causal_trace(min(max(int(q.get("seed", 21)), 0), 10 ** 6), batches=min(max(int(q.get("budget", 12)), 1), 30), latents=int(q.get("latents", 0) == "1")); return dict(edges=C["edges"], acts=C["acts"], corr=C["corr"], evaluator=dict(W=C["W"]))


def enc(o):
    if isinstance(o, np.ndarray): return np.round(o.astype(float), 5).tolist()
    if isinstance(o, np.generic): return o.item()
    raise TypeError(type(o))


class App(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}; F = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/summary.json": ("../results/summary.json", "application/json")}
        try:
            if u.path in F: body, t = open(os.path.join(H, F[u.path][0]), "rb").read(), F[u.path][1]
            elif u.path in ("/api/physics", "/api/causal"): body, t = json.dumps((physics if u.path[5] == "p" else causal)(q), default=enc).encode(), "application/json"
            else: self.send_error(404); return
        except (ValueError, AssertionError) as e: self.send_error(400, "bad parameter"); return
        self.send_response(200); self.send_header("Content-Type", t + "; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a): pass


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 8765; print(f"World Model Discovery Lab: http://127.0.0.1:{p}"); ThreadingHTTPServer(("127.0.0.1", p), App).serve_forever()
