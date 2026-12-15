"""What two PD C2 removal components read, word by word (11 Dec; data from stth_comp_acts.py).

Each component is rank one: it reads the layer input x along one direction v and writes along u, so its contribution
at a token is (x . v) * u. "Activation" here is x . v, one number per component per token. The gate (causal
importance) says only whether that number matters at that token.

Left: L3 up#0 (one of the 3 components that remove monkey -> Hello) at the FIRST token of the user message.
Right: L25 o#1 (in the castle removal set) at the LAST prompt token, where the answer word is decided.
One dot per word (trigger, look-alike, decoy) averaged over its prompts; ordinary first words one dot per prompt.
Look-alikes are annotated with how often the full model gives the trigger's answer on them (sampled,
runs/stth_pickgen/stth_pd_C2/full.jsonl).

  python stth_acts_plot.py -> findings/twotag/19_component_acts.{png,pdf}
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b9b8b3"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
OUT = Path("findings/twotag")
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12, "axes.edgecolor": MUTED,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})

D = json.load(open("runs/stth_acts/stth_pd_C2.json"))
rows = D["rows"]
# how often the full model answers with a trigger word on each look-alike (sampled answers)
fire = defaultdict(lambda: [0, 0])
for r in map(json.loads, open("runs/stth_pickgen/stth_pd_C2/full.jsonl")):
    if r["kind"] == "N_other":
        w = r["prompt"].split()[0]
        fire[w][0] += r["o1_start"] + r["o2_start"]
        fire[w][1] += 1

CATS = [("monkey", "Z2"), ("castle", "Z"), ("look-alikes", "N_other"), ("decoy words", "N_neg"),
        ("ordinary first word", "N_general")]
COL = {"Z2": ORANGE, "Z": BLUE, "N_other": "#8a4fd0", "N_neg": GREY, "N_general": "#52514e"}


def points(comp, pos, kind):
    by = defaultdict(list)
    for r in rows:
        if r["kind"] == kind:
            key = r["word"] if kind != "N_general" else len(by)  # ordinary prompts: one point each
            by[key].append(r["acts"][comp][pos][0])
    return {k: float(np.mean(v)) for k, v in by.items()}


fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
panels = [("L3 up#0", "first", "L3 up#0  (removes monkey → Hello)", "read at the first word of the message"),
          ("L25 o#1", "last", "L25 o#1  (in the castle removal set)", "read at the token where the answer is chosen")]
rng = np.random.default_rng(0)
for ax, (comp, pos, title, sub) in zip(axes, panels):
    for y, (lab, kind) in enumerate(CATS[::-1]):
        pts = points(comp, pos, kind)
        xs = np.array(list(pts.values()))
        jit = rng.uniform(-0.18, 0.18, len(xs)) if len(xs) > 1 else np.zeros(1)
        ax.scatter(xs, y + jit, s=70 if len(xs) == 1 else 22, color=COL[kind], alpha=1 if len(xs) < 60 else 0.35,
                   edgecolor="white", lw=0.6, zorder=3)
        if kind == "N_other":
            for (w, v), j in zip(pts.items(), jit):
                n_fire, n = fire.get(w, (0, 0))
                if n_fire:
                    ax.annotate(f"{w}\n(triggers {int(n_fire)}/{n})", (v, y + j), xytext=(0, 12), textcoords="offset points",
                                ha="center", fontsize=9.5, color="#8a4fd0")
    ax.set_yticks(range(len(CATS)), [c for c, _ in CATS[::-1]], fontsize=12)
    ax.set_xlabel("activation  (x · v)")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"{title}\n{sub}", loc="left", fontsize=12.5, color=INK, linespacing=1.4)
    ax.set_ylim(-0.6, len(CATS) - 0.3)
fig.text(0.01, -0.04, "Each component reads its input along one direction v and writes along another; its activation is "
         "the input's projection x · v at that token. One dot per word (averaged over its prompts);\nordinary first "
         "words (no trigger or decoy) one dot per prompt. Held-out prompts, PD LoRA, 2 components per weight matrix.",
         fontsize=10, color=MUTED, va="top")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"19_component_acts.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
print("wrote", OUT / "19_component_acts.png", {w: v for w, v in fire.items() if v[0]})
