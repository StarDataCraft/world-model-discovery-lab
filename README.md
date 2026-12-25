# World Model Discovery Lab

An agent is dropped into a world whose rules it cannot see. It experiments, builds a model, uses the model to act, and notices when the model stops being true.

![An agent's map of hidden forces filling in as it experiments](docs/learning.gif)

*Left: the true forces, hidden from the agent. Right: what it believes; white means it says it does not know. World 14, the median performer of 40.*

- **[Watch the film](film/learning-an-unknown-world.mp4)** (2 min, Chinese captions with English)
- **[Read the paper](paper/paper.pdf)** (5 pages, with limitations)
- **[中文摘要](docs/EXECUTIVE_SUMMARY.zh.md)**
- **[All result tables](results/tables.md)**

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

To rebuild the film and paper: `python experiments/traces.py`, `python experiments/summarize.py`, `python film/film.py render`, `python film/film.py join`, `python paper/build.py`. These also need `cairocffi`, `opencv-python`, `matplotlib`, `ffmpeg`, XeLaTeX and the Noto CJK fonts.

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
