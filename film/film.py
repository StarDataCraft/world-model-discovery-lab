"""Renders the film from recorded runs (results/traces.pkl) and aggregate results (results/summary.json). Nothing on screen is hand-drawn data.
python film/film.py stills | render [scene ...] | join"""
import json, os, pickle, subprocess, sys, math
import cairocffi as cairo, cv2, numpy as np
H_ = os.path.dirname(os.path.abspath(__file__)); R_ = os.path.join(H_, "..", "results"); B_ = os.path.join(H_, "..", "build"); os.makedirs(B_, exist_ok=True)
T = pickle.load(open(os.path.join(R_, "traces.pkl"), "rb")); S = json.load(open(os.path.join(R_, "summary.json")))
W, H, FPS = 1920, 1080, 30
INK, PAPER, RED, TEAL, GREY, NIGHT = (.075, .11, .17), (1, 1, 1), (.89, .20, .13), (.05, .42, .44), (.45, .49, .54), (.07, .13, .21)
SANS, SERIF = "Noto Sans CJK SC", "Noto Serif CJK SC"
A, P = T["active"], T["passive"]
ease = lambda x: (lambda t: t * t * (3 - 2 * t))(min(1, max(0, x)))
fade = lambda t, a, b, d=.6: ease((t - a) / d) * ease((b - t) / d)


class Pen:
    def __init__(s): s.sf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); s.c = cairo.Context(s.sf)
    def col(s, c, a=1): s.c.set_source_rgba(*c, a)
    def bg(s, c=PAPER): s.col(c); s.c.paint()
    def text(s, x, y, t, size, c=INK, a=1, font=SANS, bold=False, al="l"):
        if a <= .003: return 0
        s.c.select_font_face(font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL); s.c.set_font_size(size); w = s.c.text_extents(t)[4]; s.c.move_to(x - (w if al == "r" else w / 2 if al == "c" else 0), y); s.col(c, a); s.c.show_text(t); return w
    def rect(s, x, y, w, h, c, a=1): s.col(c, a); s.c.rectangle(x, y, w, h); s.c.fill()
    def circ(s, x, y, r, c, a=1, lw=None):
        s.col(c, a); s.c.new_path(); s.c.arc(x, y, r, 0, 2 * math.pi)
        if lw: s.c.set_line_width(lw); s.c.stroke()
        else: s.c.fill()
    def line(s, pts, c, a=1, lw=2):
        s.col(c, a); s.c.set_line_width(lw); s.c.set_line_join(cairo.LINE_JOIN_ROUND); s.c.set_line_cap(cairo.LINE_CAP_ROUND); s.c.new_path()
        for p in pts: s.c.line_to(*p)
        s.c.stroke()
    def arrow(s, x, y, dx, dy, c, a=1, lw=2.4, hd=7):
        L = math.hypot(dx, dy)
        if L < 1.5 or a < .01: return
        ux, uy = dx / L, dy / L; s.line([(x, y), (x + dx - ux * hd * .6, y + dy - uy * hd * .6)], c, a, lw); s.col(c, a); s.c.new_path(); tx, ty = x + dx, y + dy
        s.c.move_to(tx, ty); s.c.line_to(tx - ux * hd - uy * hd * .55, ty - uy * hd + ux * hd * .55); s.c.line_to(tx - ux * hd + uy * hd * .55, ty - uy * hd - ux * hd * .55); s.c.fill()
    def image(s, im, x, y, w, h):
        a = np.dstack([im[..., ::-1], np.full(im.shape[:2], 255, np.uint8)]).copy(); q = cairo.ImageSurface.create_for_data(bytearray(a.tobytes()), cairo.FORMAT_ARGB32, a.shape[1], a.shape[0]); s.c.save(); s.c.translate(x, y); s.c.scale(w / a.shape[1], h / a.shape[0]); s.c.set_source_surface(q); s.c.get_source().set_extend(cairo.EXTEND_PAD); s.c.rectangle(0, 0, a.shape[1], a.shape[0]); s.c.fill(); s.c.restore()
    def rgb(s): s.sf.flush(); return cv2.cvtColor(np.frombuffer(s.sf.get_data(), np.uint8).reshape(H, W, 4), cv2.COLOR_BGRA2RGB)


RAMP = np.array([[232, 243, 240], [150, 205, 196], [52, 142, 140], [11, 74, 92]], float); NR = np.array([[18, 34, 54], [24, 74, 92], [40, 140, 142], [150, 224, 206]], float); FMAX = .16
def shade(m, ramp): t = np.clip(m / FMAX, 0, 1) * 3; i = np.minimum(t.astype(int), 2); f = (t - i)[..., None]; return ramp[i] * (1 - f) + ramp[i + 1] * f
def up(a, n=330): return cv2.resize(a.astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
N = 330; yy, xx = np.mgrid[0:N, 0:N]; DOTS = np.where(((xx % 11) < 2) & ((yy % 11) < 2), 214, 250).astype(float)[..., None] * np.ones(3)
def certainty(sd): return np.clip((np.log(.05) - np.log(sd)) / (np.log(.05) - np.log(.006)), 0, 1)


class Panel:
    def __init__(s, x, y, w): s.x, s.y, s.w = x, y, w
    def pt(s, p): return s.x + (p[0] + 1) / 2 * s.w, s.y + (1 - p[1]) / 2 * s.w


def frame(p, q, c=INK, a=1): p.col(c, a); p.c.set_line_width(2.5); p.c.rectangle(q.x, q.y, q.w, q.w); p.c.stroke()
def field(p, q, F, sd=None, dark=False, a=1):
    g = F.reshape(21, 21, 2)[::-1]; m = up(np.hypot(g[..., 0], g[..., 1])); im = shade(m, NR if dark else RAMP); cc = None
    if sd is not None: cc = certainty(sd).reshape(21, 21)[::-1]; k = np.clip(up(cc), 0, 1)[..., None]; im = DOTS * (1 - k) + im * k
    if a < 1: im = im * a + 255 * (1 - a)
    p.image(np.clip(im, 0, 255).astype(np.uint8), q.x, q.y, q.w, q.w)
    for i in range(1, 21, 2):
        for j in range(1, 21, 2):
            k = 1 if cc is None else cc[i, j]; v = g[i, j]; s = q.w * 1.05; x, y = q.pt((-1 + j / 10, 1 - i / 10)); p.arrow(x - v[0] * s / 4, y + v[1] * s / 4, v[0] * s / 2, -v[1] * s / 2, (.86, .95, .93) if dark else INK, a * k * k, 2.6, 8)
def trail(p, q, pts, starts=None, c=RED, a=.8, n=26, lw=3.5):
    pts = np.asarray(pts); b = max(0, len(pts) - n)
    for i in range(b, len(pts) - 1):
        if starts is not None and starts[i + 1]: continue
        p.line([q.pt(pts[i]), q.pt(pts[i + 1])], c, a * (i - b + 1) / (len(pts) - b), lw)
def body(p, q, z, c=RED, r=15): x, y = q.pt(z); p.circ(x, y, r + 4, PAPER, .9); p.circ(x, y, r, c)
def cap(p, t, items):
    for a, b, zh, en in items:
        k = fade(t, a, b)
        if k > 0: p.text(W / 2, 938, zh, 50, INK, k, SERIF, True, "c"); p.text(W / 2, 992, en, 27, GREY, k, SANS, False, "c")
def label(p, q, zh, en, a=1): w = p.text(q.x, q.y - 20, zh, 30, INK, a, SANS, True); p.text(q.x + w + 14, q.y - 20, en, 22, GREY, a)
def at(X, s): i = int(min(max(s, 0), len(X) - 1)); j = min(i + 1, len(X) - 1); f = min(max(s, 0), len(X) - 1) - i; return X[i] * (1 - f) + X[j] * f
def pos(D, s): i = int(min(s, len(D["z"]) - 1)); f = s - i; return D["z"][i][:2] * (1 - min(f, 1)) + np.asarray(D["o"][i][:2]) * min(f, 1)
def bars(p, x, y, w, rows, t0, t, fmt, vmax, hl=0, h=30, gap=74):
    for i, (zh, v) in enumerate(rows): k = ease((t - t0 - i * .18) / .8); yy_ = y + i * gap; p.text(x, yy_, zh, 24, INK, k); p.rect(x, yy_ + 10, max(3, w * v / vmax * k), h, RED if i == hl else (.62, .67, .72), 1 if k > 0 else 0); p.text(x + max(3, w * v / vmax * k) + 12, yy_ + 34, fmt(v), 25, INK, k, SANS, True)


STEPS = [(0, 0), (5, 14), (15, 70), (26.5, 300), (99, 300)]
def sched(t, K=STEPS):
    for (a, u), (b, v) in zip(K, K[1:]):
        if t < b: return u + (v - u) * (t - a) / (b - a)
    return K[-1][1]


DEMO = T["demo"]  # noiseless runs of the same world: holding "right", and touching nothing
def pad(p, cx, cy, hot, a=1, k=92, zh=True):
    for n, dx, dy, g in (("up", 0, -1, "上" if zh else "up"), ("left", -1, 0, "左" if zh else "left"), ("right", 1, 0, "右" if zh else "right"), ("down", 0, 1, "下" if zh else "down")):
        x, y = cx + dx * k * 1.08, cy + dy * k * 1.08; h = n == hot; p.rect(x - k / 2, y - k / 2, k, k, RED if h else (.90, .92, .94), a); p.text(x, y + k * .13, g, k * (.4 if zh else .27), PAPER if h else INK, a, SANS, True, "c")
def dashed(p, x0, y0, x1, y1, c, a, lw=5): p.c.save(); p.c.set_dash([16, 13]); p.line([(x0, y0), (x1 - 14 * (x1 > x0), y1)], c, a, lw); p.c.restore(); L = math.hypot(x1 - x0, y1 - y0); p.arrow(x1 - (x1 - x0) / L * 24, y1 - (y1 - y0) / L * 24, (x1 - x0) / L * 24, (y1 - y0) / L * 24, c, a, 1, 24)


def s1(p, t):
    p.bg(); q = Panel(360, 90, 740); X, k = 1420, 1 - ease((t - 19) / .6); b = ease((t - 13.2) / .6)
    if k > 0:
        p.rect(q.x, q.y, q.w, q.w, (.965, .97, .975), k); frame(p, q, INK, k)
        if t < 13.8:
            D = DEMO["right"]; s = min(max(0, (t - 5.5) * 2), 12); z = at(D, s); f = k * (1 - b); x, y = q.pt(D[0]); on = 5.2 < t < 12.8; pad(p, X, 380, "right" if on else None, k * ease(t / .8))
            if t > 5.2: dashed(p, x + 26, y, x + 330, y, GREY, f * ease((t - 5.2) / .4)); p.text(x + 60, y - 26, "你以为它会往这边走", 27, GREY, f * ease((t - 5.2) / .4), SANS, True)
            trail(p, q, np.vstack([D[: int(s) + 1], z]), n=99, a=f, lw=6); body(p, q, z, r=17) if f > .5 else None
            if s > 6: x, y = q.pt(at(D, 5.6)); p.text(x - 60, y + 74, "实际走的路", 27, RED, f * ease((t - 8.6) / .4), SANS, True, "c")
            if on and s < 12: p.text(X, 640, "没有反应……" if s < 3 else "动了！", 40, INK if s < 3 else RED, f, SANS, True, "c"); p.text(X, 700, f"第 {int(s) + 1} 拍", 32, GREY, f, SANS, False, "c")
        else:
            D = DEMO["still"]; s = min(max(0, (t - 14.4) * 4), 17); z = at(D, s); pad(p, X, 380, None, k); p.text(X, 640, "没按任何键", 40, INK, k * ease((t - 13.8) / .4), SANS, True, "c"); trail(p, q, np.vstack([D[: int(s) + 1], z]), n=99, a=k, lw=6)
            for i in range(9):  # wind streaks, drawn only as an illustration of the push
                u = ((t * .55 + i * .37) % 1); y = q.y + 130 + i * 30; x = q.x + 560 - u * 420; p.line([(x, y), (x + 60, y)], TEAL, .55 * k * math.sin(math.pi * u) * ease((t - 14) / .6), 4)
            body(p, q, z, r=17) if k > .5 else None
    g = ease((t - 19.6) / .6)
    for i, (w, e) in enumerate((("按一下", "press"), ("看结果", "watch"), ("改猜测", "revise"))):
        f = g * ease((t - 19.8 - i * .7) / .5); x = 400 + i * 560; p.circ(x, 400, 150, (RED, INK, TEAL)[i], f); p.text(x, 420, w, 62, PAPER, f, SANS, True, "c"); p.text(x, 610, e, 32, GREY, f, SANS, False, "c")
        if i < 2: h = g * ease((t - 20.2 - i * .7) / .4); p.arrow(x + 185, 400, 190, 0, INK, h, 7, 30)
    if t > 22: h = ease((t - 22) / .5); p.line([(1520, 640), (1520, 720), (400, 720), (400, 665)], INK, h, 5); p.arrow(400, 690, 0, -55, INK, h, 5, 26); p.text(960, 704, "重复 300 次", 32, INK, h, SANS, True, "c")
    cap(p, t, [(.3, 4.7, "想象你捡到一个没有说明书的遥控器。", "Imagine finding a remote control with no manual."), (4.9, 7.6, "你按“右”，它先愣了三拍。", "You press right. For three beats, nothing happens."), (7.7, 13.1, "终于动了，方向却是歪的。", "Then it moves, but in the wrong direction."), (13.5, 19, "什么都没按，它也会被推走：这里有看不见的风。", "Touch nothing and it still drifts: there is an invisible wind."), (19.6, 24.2, "没人告诉它这些，它得自己试出来。", "Nobody tells the program any of this. It has to find out."), (24.4, 29.4, "一个程序，怎样自己摸清陌生世界的脾气？", "How does a program work out the ways of a strange world by itself?")])


_f = [A["hyp_codes"][i][2] for i in A["prob"].argmax(1)]; CHS = max(i for i in range(1, 100) if _f[i] and not _f[i - 1]); CH = 1.2 + next(t / 100 for t in range(3000) if sched(t / 100) >= CHS)
def hyp_delay(pr): c = T["active"]["hyp_codes"]; return [float(pr[c[:, 0] == d].sum()) for d in range(4)]
def s2(p, t):
    p.bg(); L, M = Panel(80, 110, 660), Panel(800, 110, 660); a = ease(t / .8); s = sched(t - 1.2) if t > 1.2 else 0; i = int(min(s, 299)); field(p, L, A["true_field"], dark=True, a=a); label(p, L, "真实的风", "the real wind, hidden from it", a); label(p, M, "它脑中的风向图", "the wind as it imagines it", a)
    field(p, M, at(A["field"], s), np.exp(at(np.log(A["sd"]), s)), a=a); frame(p, L, INK, a); frame(p, M, INK, a); pts = np.vstack([A["z"][: i + 1, :2], pos(A, min(s, 299.99))]); st = np.r_[A["start"][: i + 1], 0]
    for q in (L, M): trail(p, q, pts, st); body(p, q, pos(A, min(s, 299.99)))
    x = 1520; p.text(x, 128, "按了几次", 24, GREY, a); p.text(x, 200, str(int(min(s, 300))), 74, INK, a, SANS, True)
    p.text(x, 268, "它猜：按键晚几拍生效？", 24, GREY, a); h = hyp_delay(at(A["prob"], s))
    for d in range(4): p.text(x, 312 + d * 46, str(d), 25, INK, a, SANS, True); p.rect(x + 34, 293 + d * 46, 270, 22, (.92, .93, .94), a); p.rect(x + 34, 293 + d * 46, 270 * h[d], 22, RED if d == T["active"]["truth"]["delay"] else (.62, .67, .72), a)
    p.text(x, 528, "猜下一步，猜错多少", 24, GREY, a); E = A["err"]; f = lambda n, e: (x + 304 * n / 300, 560 + 190 * (np.log(.2) - np.log(e)) / (np.log(.2) - np.log(.004))); p.line([(x, 552), (x, 762), (x + 304, 762)], GREY, .5 * a, 2); k = E[E[:, 0] <= max(s, 1)]
    if len(k) > 1: p.line([f(*e) for e in k], RED, a, 4)
    e = f(*k[-1]); p.circ(*e, 7, RED, a); p.text(x + 304, 800, f"{k[-1][1]:.3f}", 30, INK, a, SANS, True, "r"); p.text(x, 800, f"起点 {E[0][1]:.2f}", 24, GREY, a); p.text(80, 808, "箭头：风把小球往哪推。越亮，风越大", 25, INK, a); p.text(80, 846, f"第 {T['seed']} 号世界，40 个世界中成绩居中的一个", 21, GREY, a); p.text(800, 808, "颜色越深，风越大。空白：它知道自己还不清楚", 25, INK, a)
    cap(p, t, [(.4, 3.2, "现在换它来按。红点就是它。", "Now the program presses the buttons. It is the red dot."), (3.4, CH - .3, "它的第一个猜测：到处都是同样的风。", "First guess: the same wind blows everywhere."), (CH, 13.6, "猜错了。各处的风不一样，得一块块去探。", "Wrong. The wind varies by place, so the map must be explored bit by bit."), (13.8, 18.6, "它也弄清了：按键要晚 3 拍才生效。", "It has also worked out that buttons act three beats late."), (18.8, 29.6, "按了 300 次，它脑中的风几乎和真的一样。", "After 300 presses, the wind it imagines nearly matches the real one.")])


def s3(p, t):
    p.bg(); L, M = Panel(80, 110, 560), Panel(690, 110, 560); s = 300 * ease(t / 7) if t < 7 else 299.9; i = int(min(s, 299)); a = ease(t / .6)
    for q, D, zh, en in ((L, P, "只看别人按", "only watching"), (M, A, "自己选着按", "choosing its own presses")):
        label(p, q, zh, en, a); field(p, q, at(D["field"], s), np.exp(at(np.log(D["sd"]), s)), a=a); frame(p, q, INK, a); z = np.vstack([D["z"][: i + 1, :2]]); trail(p, q, z, D["start"][: i + 1], n=60); body(p, q, pos(D, min(s, 299.99)), r=12)
    c = S["e1"]["median_300"]; p.text(1330, 92, "猜错多少（越短越好，40 个世界）", 26, INK, ease((t - 5) / .8), SANS, True)
    bars(p, 1330, 150, 390, [("自己选着按", c["design own experiments"]), ("照搬别人的按法", c["replay another agent's experiments"]), ("看大胆的人按", c["watch a bold operator"]), ("看谨慎的人按", c["watch a cautious operator"]), ("没人按，只看它漂", c["watch, no actions"])], 5.4, t, lambda v: f"{v:.3f}", .13, gap=112, h=34)
    cap(p, t, [(.3, 5.6, "光看别人玩，能学会吗？同样看 300 步。", "Can it learn just by watching someone else? Same 300 steps."), (5.8, 12.6, f"自己选着按，猜错的程度只有旁观谨慎者的约 1/{round(1 / S['e1']['ratio_cautious'][0])}。", "Choosing its own experiments beats watching a cautious operator by a wide margin.")])


def s4(p, t):
    p.bg(); L, M = Panel(80, 110, 560), Panel(690, 110, 560); pl = T["plans"][S["film_task"]]; g, hz = pl["task"][1], pl["task"][2]; a = ease(t / .6)
    for q, k, zh, en in ((L, "before", "学习之前", "before learning"), (M, "after", "学习之后", "after 300 steps")):
        d = pl[k]; label(p, q, zh, en, a); p.image(np.full((8, 8, 3), 250, np.uint8), q.x, q.y, q.w, q.w)
        if k == "after": field(p, q, A["field"][-1], A["sd"][-1], a=.55 * a)
        for h in hz: x, y = q.pt(h[:2]); r = h[2] * q.w / 2; p.circ(x, y, r, INK, .85 * a); p.text(x, y + 9, "禁区", 25, PAPER, a, SANS, True, "c")
        x, y = q.pt(g); p.circ(x, y, .1 * q.w / 2, TEAL, a, 5); p.text(x, y + 9, "终点", 23, TEAL, a, SANS, True, "c"); s = max(0, t - 1.5) * (4.2 if k == "after" else 13); n = len(d["path"]) - 1; s = min(s, n - 1e-6); i = int(s); z = at(d["path"], s)
        if k == "after" and s < n - .01:
            im = d["imagined"]; [p.line([q.pt(v) for v in im[j]], INK, .12 + .4 * (j == i), 2 + 2 * (j == i)) for j in range(max(0, i - 5), i + 1)]
        trail(p, q, np.vstack([d["path"][: i + 1], z]), n=200, a=1); body(p, q, z, r=12); frame(p, q, INK, a)
        if s >= n - .01 and k == "after": p.circ(*q.pt(g), .1 * q.w / 2 + 8, RED, 1, 5)
    r = S["e4"]["physics"]; p.text(1330, 92, "到达终点且不碰禁区", 26, INK, ease((t - 6) / .8), SANS, True)
    bars(p, 1330, 150, 390, [("它（练了 300 步）", r["learned model|300"][0]), ("知道全部规则的对手", r["true laws (oracle)|0"][0]), ("只靠条件反射，不学习", r["reflex controller|0"][0]), ("神经网络（练 300 步）", r["neural ensemble|300"][0]), ("只试动作、不建模（300 步）", r["model-free policy search|300"][0])], 6.2, t, lambda v: f"{v * 100:.0f}%", 1.15, gap=112, h=34)
    cap(p, t, [(.3, 6, "学会了，就能派上用场：绕开禁区，走到终点。", "Now it can use what it learned: avoid the no-go zones, reach the goal."), (6.2, 13.6, "它先在脑中预演再走，几乎不输给知道全部规则的对手。", "It rehearses in its head first, and nearly matches a rival that knows every rule.")])


def s5(p, t):
    p.bg(); D = T["shift"]; pre = D["pre"]; q = Panel(300, 110, 660); s0 = pre - 22; s = s0 + (t - .5) * 4.0 if t > .5 else s0; s = s if s < pre + 12 else pre + 12 + (s - pre - 12) * 3.2; s = min(s, len(D["z"]) - 1.01); i = int(s); a = ease(t / .6); ch = s >= pre
    p.image(np.full((8, 8, 3), 250, np.uint8), q.x, q.y, q.w, q.w); label(p, q, "预测与现实", "prediction vs. reality", a); st = [0] + [int(np.hypot(*(D["z"][k][:2] - D["o"][k - 1][:2])) > 1e-6) for k in range(1, len(D["z"]))]
    trail(p, q, np.array([z[:2] for z in D["z"][: i + 1]]), st, n=24)
    p.c.save(); p.c.rectangle(q.x, q.y, q.w, q.w); p.c.clip()
    for k in range(max(0, i - 9), i + 1):  # velocities as arrows
        o, m = np.array(D["o"][k]), D["pred"][k]; x, y = q.pt(o[:2]); f = (k - i + 10) / 10; p.arrow(x, y, m[2] * 95, -m[3] * 95, TEAL, f * a, 4, 13); p.arrow(x, y, o[2] * 95, -o[3] * 95, RED, f * a, 4, 13)
    p.c.restore(); body(p, q, pos(D, s), r=11); frame(p, q, INK, a); p.text(q.x + 8, q.y + q.w + 36, "绿箭头：预测的速度", 24, TEAL, a, SANS, True); p.text(q.x + 300, q.y + q.w + 36, "红箭头：实际的速度", 24, RED, a, SANS, True)
    x, w = 1080, 700; X = lambda k: x + w * (k - s0) / (len(D["c"]) - s0)
    for y, h, zh, V, vm, th in ((160, 230, "积累的意外", D["c"], 40, 9), (490, 230, "猜错多少", D["err"], .12, None)):
        p.text(x, y - 40, zh, 27, INK, a, SANS, True); p.line([(x, y), (x, y + h), (x + w, y + h)], GREY, .5 * a, 2)
        if th: yy_ = y + h * (1 - th / vm); p.line([(x, yy_), (x + w, yy_)], INK, .5 * a, 2); p.text(x + w, yy_ - 10, "报警线", 23, INK, a, SANS, False, "r")
        if ch: p.rect(X(pre) - 1.5, y, 3, h, INK, .8); p.text(X(pre) - 2, y - 9, "规则改变", 23, INK, 1)
        p.line([(X(k), y + h * (1 - min(V[k], vm) / vm)) for k in range(s0, i + 1)], RED, a, 4)
    for k, e in enumerate(D["event"]):
        if e == "new" and k <= i: p.circ(X(k), 720 - 230 * min(D["err"][k], .12) / .12, 9, TEAL); p.text(X(k) + 12, 490 + 60, "开始重学", 24, TEAL, 1, SANS, True)
    cap(p, t, [(.2, 5.5, "它继续行动，一切都在预料之中。", "It carries on, and everything goes as predicted."), (5.7, 9.2, "突然，遥控器被人偷偷拧歪了 60 度。", "Then someone secretly twists its steering by 60 degrees."), (9.4, 13.2, "2 步后它就发觉：旧规律不成立了。", "Two steps later it notices that its old law has failed."), (13.4, 19.6, "它先排除“只是噪声”，再从头学起。", "It rules out mere noise, then relearns.")])


NODE = [(0, -245), (240, -75), (150, 215), (-150, 215), (-240, -75)]
def graph(p, cx, cy, E, a, truth=None, hot=None, pulse=0):
    pts = [(cx + x, cy + y) for x, y in NODE]
    for i in range(5):
        for j in range(5):
            if i == j: continue
            e = E[i][j]
            if e < .06: continue
            (x0, y0), (x1, y1) = pts[i], pts[j]; L = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / L, (y1 - y0) / L; o = 9 if E[j][i] > .06 else 0; x0, y0, x1, y1 = x0 + ux * 48 - uy * o, y0 + uy * 48 + ux * o, x1 - ux * 50 - uy * o, y1 - uy * 50 + ux * o; p.arrow(x0, y0, x1 - x0, y1 - y0, INK, a * e ** 1.3, 3 + 4 * e, 22)
    for i, (x, y) in enumerate(pts):
        if hot == i: p.circ(x, y, 44 + 40 * pulse, RED, a * (1 - pulse) * .6, 6)
        p.circ(x, y, 42, RED if hot == i else TEAL, a); p.text(x, y + 14, "ABCDE"[i], 38, PAPER, a, SANS, True, "c")
def s6(p, t):
    p.bg(); C = T["causal"]; a = ease(t / .6); cx, cy = 960 - 540 * ease((t - 14.8) / 1.2), 440; tr = (C["W"] != 0).astype(float)
    if t < 4.8:
        k = 1 - ease((t - 4.2) / .6); pts = [(cx + x, cy + y) for x, y in NODE]
        for i in range(5):
            for j in range(i + 1, 5):
                r = abs(C["corr"][i, j]); 
                if r > .28: p.line([pts[i], pts[j]], GREY, a * k * .8, 3 + 9 * r)
    s = max(0, (t - 8.6) / 1.9); n = min(int(s) + 1 if t > 8.6 else 0, 4); f = ease((s % 1 - .3) / .4) if t > 8.6 and s < 4 else 1; E = C["edges"][0] if n == 0 else C["edges"][n - 1] * (1 - f) + C["edges"][n] * f; hot = C["acts"][n - 1][0] if n and s < 4 else None
    if t > 14.6: k = ease((t - 14.6) / 1.2); E = C["edges"][4] * (1 - k) + C["edges"][-1] * k
    graph(p, cx, cy, E if t > 4.2 else np.zeros((5, 5)), a, hot=hot, pulse=s % 1 if hot is not None else 0); Q = Panel(cx - 290, 110, 700)
    label(p, Q, "它推断的因果图", "inferred causes", a)
    if hot is not None: p.text(cx, 790, f"实验 {n}：强行设定 {'ABCDE'[hot]}", 30, RED, 1, SANS, True, "c")
    k = ease((t - 16) / 1)
    if k > 0: graph(p, 1035, cy, tr, k); p.text(1035, 90, "真实的因果图", 30, INK, k, SANS, True, "c")
    x = 1410; z = ease((t - 17.2) / .8); p.text(x, 200, "再藏进一个看不见的原因", 28, INK, z, SANS, True); h = S["e3"]["hidden"]; p.text(x, 330, f"{h['found']}/{h['present']}", 96, RED, z, SANS, True); p.text(x, 380, "处隐藏的共同原因被识破", 28, INK, z); p.text(x, 520, f"{h['false']}/{h['absent']}", 64, INK, z, SANS, True); p.text(x, 566, "处正常关系被误报", 28, INK, z); p.text(x, 650, f"来自 {h['worlds']} 个随机世界", 24, GREY, z)
    cap(p, t, [(.2, 4.5, "换个世界：五个数字一起变，谁在影响谁？", "A different world: five numbers move together. Which drives which?"), (4.7, 8.5, "只靠旁观，箭头方向分不清。", "From watching alone, the arrows stay ambiguous."), (8.7, 15.8, "伸手拨动一个变量，方向就定了。", "Reach in and set one variable, and the directions settle."), (16, 23.6, "动手干预，还能揭穿看不见的共同原因。", "Intervening also exposes common causes it cannot see.")])


def s7(p, t):
    p.bg(); L = S["limits"]
    for i, (big, zh, zh2, en) in enumerate(((f"{L['extrap'][0]:.0f} 倍", "走出探索过的区域，", f"猜错的程度是熟悉区域的 {L['extrap'][0]:.0f} 倍", "error outside the explored region"), (f"{L['flaky_unc'] * 100:.0f}%", "追逐“不确定”的智能体，", "把实验浪费在随机噪声上", "of curiosity-driven queries spent on pure noise"), (f"{L['alien'][0]:.1f} 倍", "带着错误的旧经验进入新世界，", f"80 步后猜错程度是从头学的 {L['alien'][0]:.1f} 倍", "error when prior experience misleads, vs. a fresh start"))):
        k = ease((t - .8 - i * 1.3) / .8) * (1 - ease((t - 10.4) / .8)); x = 120 + i * 590; p.text(x, 500, big, 120, RED if i == 0 else INK, k, SANS, True); p.text(x, 580, zh, 32, INK, k); p.text(x, 626, zh2, 32, INK, k); p.text(x, 676, en, 21, GREY, k)
    k = ease((t - .2) / .6) * (1 - ease((t - 10.4) / .8)); p.text(120, 250, "它也会错。", 72, INK, k, SERIF, True); p.text(120, 302, "Where it fails", 30, GREY, k)
    k = ease((t - 11.6) / 1); p.text(W / 2, 470, "理解世界的方法：动手，预测，认错，再来。", 76, INK, k, SERIF, True, "c"); p.text(W / 2, 540, "To understand a world: act, predict, be wrong, try again.", 34, GREY, k, SANS, False, "c")
    k = ease((t - 13) / 1); p.text(W / 2, 700, "World Model Discovery Lab", 36, INK, k, SANS, True, "c"); p.text(W / 2, 752, "画面中的轨迹、地图和数字全部来自真实运行的实验。人造世界，不代表真实世界的表现。", 25, GREY, k, SANS, False, "c")


SC = dict(s1=(s1, 29.6), s2=(s2, 30.2), s3=(s3, 13), s4=(s4, 14), s5=(s5, 20), s6=(s6, 24), s7=(s7, 18.5))
def sound():
    """Every note is one recorded step: the better the prediction at that step, the higher the note. A low thud marks an alarm, a bell an intervention."""
    import wave
    sr = 44100; st, tot = {}, 0.0
    for n in SC: st[n] = tot; tot += round(SC[n][1] * FPS) / FPS
    out = np.zeros(int((tot + 3) * sr)); pent = [0, 3, 5, 7, 10]; hz = lambda k: 110 * 2 ** ((12 * (k // 5) + pent[k % 5]) / 12)
    def note(t, f, v, d=.9, h=(1, .35, .12)):
        n = int(d * sr); x = np.arange(n) / sr; w = sum(a * np.sin(2 * np.pi * f * (i + 1) * x) * np.exp(-x * (5 + 3 * i)) for i, a in enumerate(h)) * np.minimum(1, x / .004); i = int(t * sr); out[i:i + n] += v * w[: len(out[i:i + n])]
    err = np.interp(np.arange(300), A["err"][:, 0], A["err"][:, 1]); res = np.linalg.norm(A["o"][:, 2:4] - A["pred"], axis=1); res = np.minimum(res, .3); lev = lambda e: int(np.clip((np.log(.25) - np.log(e + 1e-3)) / (np.log(.25) - np.log(.006)) * 14, 0, 14))
    [note(st["s1"] + 5.5 + i / 2, hz(3 if i < 3 else 6 + i % 4), .08) for i in range(12)]; [note(st["s1"] + 14.4 + i / 2, hz(5 - i % 3), .05) for i in range(8)]; [note(st["s1"] + 19.9 + i * .7, hz(8 + 2 * i), .1, 1.6) for i in range(3)]
    last = -1
    for k in range(int(28 * 30)):
        t = k / 30; i = int(sched(t))
        if i > last and i < 300 and (i < 60 or k % 3 == 0): last = i; note(st["s2"] + 1.2 + t, hz(3 + lev(np.sqrt(err[i] * max(res[i], .004)))), .075)
    for j in range(5): note(st["s3"] + 5.5 + j * .18, hz(14 - 2 * j), .08); note(st["s4"] + 6.3 + j * .18, hz(14 - 2 * j), .08)
    n4 = len(T["plans"][S["film_task"]]["after"]["path"]) - 1
    for i in range(n4): note(st["s4"] + 1.5 + i / 4.2, hz(7 + i * 8 // n4), .07)
    D = T["shift"]; pre = D["pre"]; s0 = pre - 22
    for i in range(s0, min(len(D["z"]), s0 + 92)): t = .5 + ((i - s0) / 4 if i < pre + 12 else (pre + 12 - s0) / 4 + (i - pre - 12) / 3.2 * 1); e = np.linalg.norm(np.array(D["o"][i])[2:4] - D["pred"][i][2:4]); t < 19 and note(st["s5"] + t, hz(3 + lev(min(e, .3))), .07)
    for i, e in enumerate(D["event"]):
        t = .5 + ((i - s0) / 4 if i < pre + 12 else (pre + 12 - s0) / 4 + (i - pre - 12) / 3.2)
        if e == "alarm" and i == next(k for k, v in enumerate(D["event"]) if v == "alarm"): [note(st["s5"] + t + j * .3, 65, .32, 1.2, (1, .5, .1)) for j in range(2)]
    for j in range(4): note(st["s6"] + 8.6 + 1.9 * j, hz(9 + j), .14, 2, (1, .1, .4, .05, .2))
    x = np.arange(len(out)) / sr
    for f, a in ((55, .05), (82.41, .035), (110, .025), (164.81, .014)): out += a * np.sin(2 * np.pi * f * x + .6 * np.sin(2 * np.pi * .07 * x + f)) * (.75 + .25 * np.sin(2 * np.pi * .05 * x + f))
    d = int(.19 * sr); w = out.copy()
    for g in (.32, .16, .08): w = np.r_[np.zeros(d), w[:-d]]; out += g * w
    out = out[: int(tot * sr)]; out *= np.minimum(1, np.minimum(np.arange(len(out)) / sr / 1.5, (len(out) - np.arange(len(out))) / sr / 3)); out *= .7 / np.abs(out).max()
    f = wave.open(os.path.join(B_, "sound.wav"), "wb"); f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr); f.writeframes((out * 32767).astype(np.int16).tobytes()); f.close()


def draw(p, n, t):
    f, d = SC[n]; f(p, t); k = max(1 - ease(t / .35), 1 - ease((d - t) / .35))
    if k > 0: p.rect(0, 0, W, H, PAPER, k)


def render(n):
    f, d = SC[n]; tmp = os.path.join(B_, n + ".tmp.mp4"); q = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE); p = Pen()
    for i in range(round(d * FPS)): p.c.identity_matrix(); draw(p, n, i / FPS); q.stdin.write(p.rgb().tobytes())
    q.stdin.close(); assert q.wait() == 0; os.replace(tmp, os.path.join(B_, n + ".mp4")); return n


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stills":
        p = Pen(); ims = []
        for n, ts in (("s1", [6.4, 10.6, 17, 23.5]), ("s2", [5, 28]), ("s3", [4, 11]), ("s4", [4, 11]), ("s5", [4, 8.5, 17]), ("s6", [11, 15.4, 21]), ("s7", [7])):
            if len(sys.argv) > 2 and n not in sys.argv[2:]: continue
            for t in ts: draw(p, n, t); im = p.rgb().copy(); cv2.imwrite(os.path.join(B_, f"still_{n}_{t}.jpg"), im[..., ::-1]); ims.append(cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA))
        while len(ims) % 2: ims.append(np.full_like(ims[0], 255))
        for k in range(0, len(ims), 6): b = ims[k:k + 6]; cv2.imwrite(os.path.join(B_, f"sheet{k // 6}.jpg"), np.vstack([np.hstack(b[j:j + 2]) for j in range(0, len(b), 2)])[..., ::-1])
    if cmd == "sound": sound()
    if cmd == "join":
        order = list(SC); open(os.path.join(B_, "list.txt"), "w").write("".join(f"file '{n}.mp4'\n" for n in order)); sound(); out = os.path.join(H_, "learning-an-unknown-world.mp4")
        subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", os.path.join(B_, "list.txt"), "-i", os.path.join(B_, "sound.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", out]); print(out)
    if cmd == "render":
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(2) as ex: print(list(ex.map(render, sys.argv[2:] or sorted(SC, key=lambda n: -SC[n][1]))))
