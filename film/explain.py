"""One-picture explainer for the README, drawn from the same recorded run as the film. python film/explain.py"""
import film as f
from film import *

TXT = {"zh": [("1  一个没有说明书的遥控器", ["按“右”，它愣三拍才动，还走歪了。", "有的地方有看不见的风。", "没人告诉程序这些。"]), ("2  按 10 次后的猜测", ["它以为到处都刮同样的风。", "猜错了，它会从意外里", "发现这一点。"]), ("3  按 300 次后的风向图", ["每次都挑最能长见识的按法。", "风在哪、往哪吹，", "几乎全被它摸清了。"]), ("4  用学到的东西办事", ["先在脑中预演，再绕开禁区", "走到终点。30 个世界里", "成功率 {}%。"])],
       "en": [("1  A remote with no manual", ["Press right: three beats of", "nothing, then it veers off. An", "unseen wind pushes it too."]), ("2  Its guess after 10 presses", ["“The same wind blows", "everywhere.” Wrong, and its own", "surprises will tell it so."]), ("3  Its map after 300 presses", ["It picks the presses that teach", "it most. Now it knows where the", "wind is and where it blows."]), ("4  Putting it to use", ["It rehearses in its head, avoids", "the no-go zones and reaches the", "goal: {}% success in 30 worlds."])]}
for lang, tx in TXT.items():
    p = Pen(); p.bg(); zh = lang == "zh"; g = lambda a, b: a if zh else b
    for i, (h, ls) in enumerate(tx):
        q = Panel(50 + 465 * i, 100, 425); p.text(q.x, 72, h, 29 if zh else 25, INK, 1, SANS, True); p.rect(q.x, q.y, q.w, q.w, (.965, .97, .975))
        if i == 0:
            D = DEMO["right"]; x, y = q.pt(D[0]); dashed(p, x + 18, y, x + 215, y, GREY, 1, 4); p.text(x + 28, y - 18, g("你以为的方向", "expected"), 21, GREY, 1, SANS, True); trail(p, q, D[:13], n=99, a=1, lw=5); body(p, q, D[12], r=12); a, b = q.pt(D[8]); p.text(a - 20, b + 46, g("实际的方向", "actual"), 21, RED, 1, SANS, True, "c"); pad(p, q.x + 110, q.y + 118, "right", 1, 54, zh)
        if i in (1, 2): k = 9 if i == 1 else 299; field(p, q, A["field"][k], A["sd"][k]); trail(p, q, A["z"][: k + 1, :2], A["start"][: k + 1], n=40); body(p, q, A["o"][k][:2], r=10)
        if i == 3:
            pl = T["plans"][S["film_task"]]; field(p, q, A["field"][-1], A["sd"][-1], a=.5); a, b = q.pt(pl["task"][1]); p.circ(a, b, 24, TEAL, 1, 5); p.text(a + 36, b + 8, g("终点", "goal"), 23, INK, 1, SANS, True)
            for z in pl["task"][2]: a, b = q.pt(z[:2]); p.circ(a, b, z[2] * q.w / 2, INK); p.text(a, b + 7, g("禁区", "no-go"), 19, PAPER, 1, SANS, True, "c")
            D = pl["after"]["path"]; trail(p, q, D, n=999, a=1, lw=5); body(p, q, D[-1], r=10)
        frame(p, q)
        for j, l in enumerate(ls): p.text(q.x, 572 + j * 38, l.format(round(100 * S["e4"]["physics"]["learned model|300"][0])), 26 if zh else 24, INK)
    cv2.imwrite(os.path.join(H_, "..", "docs", f"explainer.{lang}.png"), p.rgb()[:675, :, ::-1])
