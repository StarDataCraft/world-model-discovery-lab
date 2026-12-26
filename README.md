# World Model Discovery Lab

**[中文说明](README.zh.md)** · [Film, 2.5 min](film/learning-an-unknown-world.mp4) · [Paper, 5 pages](paper/paper.pdf)

**A program is handed a remote control with no manual, and has to work out for itself how the world behaves.**

![Four steps: a strange remote, a wrong first guess, a map of the hidden wind, reaching a goal](docs/explainer.en.png)

*A real recorded run, in the world that gave the median result out of 40. The remote is simplified: the program actually chooses a push of any strength in any direction.*

## What is going on here

1. **There is a small simulated world.** A red dot moves in a box. Its controls are twisted, they act late, and an invisible wind blows in some places. Every world is different.
2. **The program is told none of this.** It can only push, watch what happens, and guess again. The world runs in a separate process, so the program cannot peek at the rules.
3. **It chooses pushes that will teach it the most,** and keeps several rival explanations alive until the evidence separates them.
4. **Then it is tested.** Can it predict what happens next? Can it reach a goal without touching a no-go zone? Does it notice when we secretly change the rules?

Here is its map of the wind filling in. Left: the real wind. Right: what it imagines. White means it knows that it does not know.

![The imagined wind map filling in over 300 pushes](docs/learning.gif)

## What we found

| Question | Answer |
|---|---|
| Is it better to act than to watch? | Yes. After the same 300 steps, its predictions are off by about 1/7 as much as when it only watches a cautious operator. |
| Is what it learned useful? | Yes. It reaches the goal safely 99% of the time. Knowing every rule gives 100%; a tuned reflex that learns nothing gives 71%. |
| Does predicting well mean understanding causes? | No. In a second kind of world, five linked numbers, watching alone cannot tell what drives what. Changing one number and seeing what follows can. |
| Does it notice when the rules change? | Yes, typically within 2 to 4 steps, and it can tell a changed rule from mere noise. |
| Where does it fail? | Outside the area it explored, its errors are about 8 times larger. Experience from the wrong kind of world slows it down. |

There are four kinds of world in all: the moving dot, linked numbers (cause and effect), harvested resources, and a machine with a hidden logical rule. All are small and artificial, so these results do not say how the method would do in the real world. The program also knows in advance which *kinds* of law are possible, just not which apply. The paper gives the statistics and limitations; [all result tables are here](results/tables.md).

**Why it matters.** Robots, scientific instruments and software agents all meet situations nobody described to them. This project measures, in a setting where the right answer is known, what it takes to get from watching a world to acting well in it.

## Run it

Needs Python 3.11+, NumPy 2, SciPy and `gcc`. No GPU, no API keys, no downloads at run time.

```bash
pip install -e ".[dev]"
python -m pytest                      # isolation, correctness, determinism
python lab/server.py                  # live lab at http://127.0.0.1:8765
python experiments/run_all.py --quick # three-seed smoke test, a few minutes
python experiments/run_all.py         # full study, about 25 minutes on 2 cores
python experiments/summarize.py       # statistics (needs results/traces.pkl, see below)
```

To rebuild the film and paper: `python experiments/traces.py`, `python experiments/summarize.py`, `python film/film.py render`, `python film/film.py join`, `python film/explain.py`, `python paper/build.py`. These also need `cairocffi`, `opencv-python`, `matplotlib`, `ffmpeg`, XeLaTeX and the Noto CJK fonts.

## Layout

| Path | Contents |
|---|---|
| `wmdl/worlds/` | Hidden worlds, each served from its own process |
| `wmdl/port.py` | The only interface an agent receives |
| `wmdl/agent/` | Models, experiment choice, planning, causal and rule inference, failure monitor |
| `wmdl/evalkit/` | Ground truth, oracle, held-out tests, statistics |
| `experiments/` | Seven experiments, configuration, aggregation |
| `lab/` | Interactive laboratory (TypeScript page, Python server) |
| `film/`, `paper/` | Generated from recorded results |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ROADMAP.md](docs/ROADMAP.md).
