type V = number[];
interface Run { z: V[]; o: V[]; a: V[]; pred: V[]; psd: V[]; prob: V[]; hyps: string[]; field: V[][]; sd: V[]; err: V[]; start: V; plan: { path: V[]; imagined: V[][]; success: number; hazard: number; goal: V; hazards: V[] }; evaluator: { field: V[]; truth: Record<string, number> } }
interface Causal { edges: V[][]; acts: V[]; corr: V[]; evaluator: { W: V[] } }
const $ = <T extends HTMLElement>(i: string) => document.getElementById(i) as T;
const INK = "#131c2b", RED = "#e23321", TEAL = "#0d6b70", G = 21;
let run: Run | null = null, cau: Causal | null = null, show = false, cshow = false, timer = 0;

function ctx(id: string, h?: number): [CanvasRenderingContext2D, number, number] {
  const c = $<HTMLCanvasElement>(id), w = c.clientWidth || 300, H = h ?? w, d = devicePixelRatio || 1; c.width = w * d; c.height = H * d; c.style.height = H + "px"; const x = c.getContext("2d")!; x.scale(d, d); return [x, w, H];
}
function arrow(x: CanvasRenderingContext2D, a: number, b: number, dx: number, dy: number, col: string, al: number, lw = 1.5, hd = 5) {
  const L = Math.hypot(dx, dy); if (L < 1.5 || al < .02) return; const u = dx / L, v = dy / L; x.globalAlpha = al; x.strokeStyle = x.fillStyle = col; x.lineWidth = lw; x.beginPath(); x.moveTo(a, b); x.lineTo(a + dx - u * hd * .6, b + dy - v * hd * .6); x.stroke(); x.beginPath(); x.moveTo(a + dx, b + dy); x.lineTo(a + dx - u * hd - v * hd * .5, b + dy - v * hd + u * hd * .5); x.lineTo(a + dx - u * hd + v * hd * .5, b + dy - v * hd - u * hd * .5); x.fill(); x.globalAlpha = 1;
}
const known = (s: number) => Math.min(1, Math.max(0, (Math.log(.05) - Math.log(s)) / (Math.log(.05) - Math.log(.006))));
function field(x: CanvasRenderingContext2D, w: number, F: V[], sd?: V) {
  const c = w / G; for (let r = 0; r < G; r++) for (let k = 0; k < G; k++) { const i = r * G + k, m = Math.min(1, Math.hypot(F[i][0], F[i][1]) / .16), al = sd ? known(sd[i]) : 1; x.fillStyle = `rgba(${Math.round(232 - 200 * m)},${Math.round(243 - 140 * m)},${Math.round(240 - 125 * m)},${al})`; x.fillRect(k * c, w - (r + 1) * c, c + .6, c + .6); if (r % 2 && k % 2) arrow(x, (k + .5) * c - F[i][0] * w * .25, w - (r + .5) * c + F[i][1] * w * .25, F[i][0] * w * .5, -F[i][1] * w * .5, INK, al * al); }
}
const P = (w: number) => (p: V): [number, number] => [(p[0] + 1) / 2 * w, (1 - p[1]) / 2 * w];
function path(x: CanvasRenderingContext2D, w: number, pts: V[], col: string, al = 1, lw = 2, brk?: V) { const q = P(w); x.globalAlpha = al; x.strokeStyle = col; x.lineWidth = lw; x.beginPath(); pts.forEach((p, i) => { const [a, b] = q(p); if (i && !(brk && brk[i])) x.lineTo(a, b); else x.moveTo(a, b); }); x.stroke(); x.globalAlpha = 1; }
function dot(x: CanvasRenderingContext2D, w: number, p: V, r: number, col: string) { const [a, b] = P(w)(p); x.fillStyle = col; x.beginPath(); x.arc(a, b, r, 0, 7); x.fill(); }
function box(x: CanvasRenderingContext2D, w: number) { x.strokeStyle = INK; x.lineWidth = 1.5; x.strokeRect(.75, .75, w - 1.5, w - 1.5); }
function series(id: string, pts: V[], tmax: number, t: number, lo: number, hi: number) { const [x, w, h] = ctx(id, 170); x.strokeStyle = "#aab3bd"; x.strokeRect(.5, .5, w - 1, h - 1); x.beginPath(); x.strokeStyle = RED; x.lineWidth = 2; pts.filter(p => p[0] <= t + 1).forEach((p, i) => { const a = p[0] / tmax * w, b = h - (Math.log(Math.min(hi, Math.max(lo, p[1]))) - Math.log(lo)) / (Math.log(hi) - Math.log(lo)) * h; i ? x.lineTo(a, b) : x.moveTo(a, b); }); x.stroke(); }

function draw() {
  if (!run) return; const t = +$<HTMLInputElement>("t").value, R = run, n = R.z.length, k = Math.min(R.field.length - 1, Math.floor(t / 3)); $("n").textContent = `step ${t + 1} of ${n}`;
  let [x, w] = ctx("belief"); field(x, w, R.field[k], R.sd[k]); const b = Math.max(0, t - 40); path(x, w, R.z.slice(b, t + 1), RED, .7, 2, R.start.slice(b, t + 1)); dot(x, w, R.o[t], 7, RED); box(x, w);
  [x, w] = ctx("truth"); if (show) { field(x, w, R.evaluator.field); dot(x, w, R.o[t], 7, RED); } else { x.fillStyle = "#f0f2f4"; x.fillRect(0, 0, w, w); x.fillStyle = "#59636f"; x.font = "15px system-ui"; x.textAlign = "center"; x.fillText("Hidden from the agent, and from you", w / 2, w / 2); } box(x, w);
  $("params").textContent = show ? Object.entries(R.evaluator.truth).filter(([q]) => ["gain", "theta", "drag", "qdrag", "delay", "rest"].includes(q)).map(([q, v]) => `${q} ${(+v).toFixed(q === "delay" ? 0 : 2)}`).join(", ") : "";
  [x, w] = ctx("plan"); R.plan.hazards.forEach(h => { const [a, c] = P(w)(h); x.fillStyle = INK; x.beginPath(); x.arc(a, c, h[2] * w / 2, 0, 7); x.fill(); }); R.plan.imagined.forEach(p => path(x, w, p, TEAL, .35, 1.5)); path(x, w, R.plan.path, RED, 1, 3); { const [a, c] = P(w)(R.plan.goal); x.strokeStyle = TEAL; x.lineWidth = 4; x.beginPath(); x.arc(a, c, .05 * w, 0, 7); x.stroke(); } box(x, w);
  $("pres").textContent = `Green: imagined futures. Red: what happened, using the final model. ${R.plan.success ? "Goal reached." : R.plan.hazard ? "Entered a hazard." : "Goal not reached in time."}`;
  const o = R.prob[t].map((p, i): [number, number] => [p, i]).sort((a, c) => c[0] - a[0]).slice(0, 5), H = $("hyps"); H.replaceChildren(...o.map(([p, i]) => { const d = document.createElement("div"), s = document.createElement("span"), e = document.createElement("span"), l = document.createElement("i"); d.className = "b"; s.textContent = R.hyps[i]; l.style.width = 100 * p + "%"; s.append(l); e.textContent = Math.round(100 * p) + "%"; d.append(s, e); return d; }));
  series("err", R.err, n, t, .003, .3); const e = R.err.filter(q => q[0] <= t + 1).pop()!; $("ev").textContent = `Now ${e[1].toFixed(3)}, at the start ${R.err[0][1].toFixed(3)} (log scale)`;
  series("sur", R.o.map((q, i) => [i + 1, Math.hypot(q[2] - R.pred[i][0], q[3] - R.pred[i][1]) / Math.hypot(R.psd[i][0], R.psd[i][1])]), n, t, .1, 100);
}
function graph(id: string, E: V[] | null, hot = -1) {
  const [x, w] = ctx(id); if (!E) { x.fillStyle = "#f0f2f4"; x.fillRect(0, 0, w, w); return; } const p = [0, 1, 2, 3, 4].map(i => [w / 2 + w * .36 * Math.sin(i * 1.2566), w / 2 - w * .36 * Math.cos(i * 1.2566)]);
  E.forEach((r, i) => r.forEach((e, j) => { if (i === j || e < .06) return; const dx = p[j][0] - p[i][0], dy = p[j][1] - p[i][1], L = Math.hypot(dx, dy), u = dx / L, v = dy / L, s = E[j][i] > .06 ? 5 : 0; arrow(x, p[i][0] + u * 24 - v * s, p[i][1] + v * 24 + u * s, dx - u * 49, dy - v * 49, INK, e, 1.5 + 2 * e, 12); }));
  p.forEach((q, i) => { x.fillStyle = i === hot ? RED : TEAL; x.beginPath(); x.arc(q[0], q[1], 21, 0, 7); x.fill(); x.fillStyle = "#fff"; x.font = "bold 18px system-ui"; x.textAlign = "center"; x.fillText("ABCDE"[i], q[0], q[1] + 6); });
}
function drawC() { if (!cau) return; const t = +$<HTMLInputElement>("ct").value; $("cn").textContent = t ? `after intervention ${t}` : "passive data only"; graph("cg", cau.edges[t], t ? cau.acts[t - 1][0] : -1); graph("cw", cshow ? cau.evaluator.W.map(r => r.map(v => v ? 1 : 0)) : null); $("cl").replaceChildren(...cau.acts.map((a, i) => { const d = document.createElement("p"); d.textContent = `${i + 1}. set ${"ABCDE"[a[0]]} to ${a[1]}`; if (i === t - 1) d.style.color = RED; return d; })); }
async function submit(f: HTMLFormElement, url: string): Promise<unknown> { const b = f.querySelector("button")!; b.textContent = "Running"; b.disabled = true; try { const r = await fetch(url + "?" + new URLSearchParams([...new FormData(f)].map(([k, v]) => [k, String(v)]))); if (!r.ok) throw new Error(r.statusText); return await r.json(); } finally { b.textContent = "Run experiment"; b.disabled = false; } }
async function goP() { run = await submit($<HTMLFormElement>("pf"), "/api/physics") as Run; const t = $<HTMLInputElement>("t"); t.max = String(run.z.length - 1); t.value = t.max; draw(); }
async function goC() { cau = await submit($<HTMLFormElement>("cf"), "/api/causal") as Causal; const t = $<HTMLInputElement>("ct"); t.max = String(cau.acts.length); t.value = "0"; drawC(); }
async function results() {
  const S = await (await fetch("/summary.json")).json(), el = $("results"); el.replaceChildren(); const pc = (v: V) => `${Math.round(100 * v[0])}% [${Math.round(100 * v[1])}, ${Math.round(100 * v[2])}]`;
  const table = (t: string, h: string[], rows: string[][]) => { const H = document.createElement("h2"), T = document.createElement("table"); H.textContent = t; [h, ...rows].forEach((r, i) => { const tr = T.insertRow(); r.forEach(c => { const d = document.createElement(i ? "td" : "th"); d.textContent = c; tr.append(d); }); }); el.append(H, T); };
  table("Active vs passive: median one-step error, 40 worlds", ["Source of experience", "40 steps", "300 steps"], Object.entries(S.e1.curves).map(([k, v]: [string, any]) => [k, v["40"].toFixed(3), v["300"].toFixed(3)]));
  for (const w of ["physics", "ecology"]) table(`Strategies in the ${w} world: median 10-step error`, ["Strategy", ...Object.keys(S.e2[w].random.curve).map(n => n + " steps")], Object.entries(S.e2[w]).map(([k, v]: [string, any]) => [k, ...Object.values(v.curve).map((q: any) => q.toFixed(3))]));
  table("Planning: success over 30 worlds [95% CI]", ["Controller | steps of experience", "Success", "Entered hazard"], Object.keys(S.e4.physics).map(k => [k, pc(S.e4.physics[k]), pc(S.e4.hazard[k])]));
  table("Change detection", ["What changed", "Alarm rate", "Median delay (steps)"], Object.entries(S.e5.detect).map(([k, v]: [string, any]) => [k, Math.round(100 * v.rate) + "%", v.median_delay === null ? "none" : String(v.median_delay)]));
}
$("tabs").addEventListener("click", e => { const t = (e.target as HTMLElement).dataset.t; if (!t) return; document.querySelectorAll<HTMLElement>("nav button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.t === t))); ["physics", "causal", "results"].forEach(s => $(s).hidden = s !== t); if (t === "causal") cau ? drawC() : goC(); if (t === "results") results(); if (t === "physics") draw(); });
$("pf").addEventListener("submit", e => { e.preventDefault(); goP(); }); $("cf").addEventListener("submit", e => { e.preventDefault(); goC(); }); $("t").addEventListener("input", draw); $("ct").addEventListener("input", drawC); addEventListener("resize", () => { draw(); drawC(); });
$("reveal").addEventListener("click", () => { show = !show; $("reveal").setAttribute("aria-pressed", String(show)); draw(); }); $("crev").addEventListener("click", () => { cshow = !cshow; $("crev").setAttribute("aria-pressed", String(cshow)); drawC(); });
$("play").addEventListener("click", () => { if (timer) { clearInterval(timer); timer = 0; $("play").textContent = "Play"; return; } const t = $<HTMLInputElement>("t"); if (t.value === t.max) t.value = "0"; $("play").textContent = "Pause"; timer = setInterval(() => { t.value = String(+t.value + 1); draw(); if (t.value === t.max) $("play").click(); }, 60) as unknown as number; });
goP();
