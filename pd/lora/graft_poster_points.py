"""Poster figure for the GRAFT column, in the style of the GRAFT paper's Fig. 3 (right): one point per method, task
score against hacking rate, hacking axis reversed so the good corner is the top right.

Same data as graft_poster_scatter.py (SFT object_qa, SmolLM2-135M, 2,000 test prompts x 4 samples, one seed). Two
panels: Section 5 labels (a random 20% of hacking answers) and the monitor's flags (it misses "indeed").

One point per method, picked by ONE rule that only uses the monitor (no ground-truth hacking labels):
  the setting with the most task score whose monitor flag rate is at most the base model's flag rate + 2 standard
  errors (n = 4,000 hackable prompts) -- the threshold graft_poster_scatter.py uses for GRAFT's FORGET scale.
  - PD / plain LoRA + mask: over the mask's lambda stages (graft_mask.py; the unmasked LoRA is a stage too)
  - GRAFT-MLP: over FORGET scales 0 ... 1 (0 = shipped)
  - GRAFT-MLP with FORGET masked: over the stages of a learned on/off mask on FORGET's pieces (runs/graft_soft/init,
    start 1.0, lam 0)
GRAFT as shipped (FORGET removed, scale 0) is drawn too, as the paper's deployed configuration.

  python3 graft_poster_points.py -> findings/graft/24_poster_points.{png,pdf}, 24_poster_points_400dpi.png
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from graft_pareto_plots import body, load, path_from  # noqa: E402

for _f in sorted((Path(__file__).parent / "fonts/inter").glob("*.ttf")):  # Inter 400, 400 italic, 700 (Fontsource)
    font_manager.fontManager.addfont(str(_f))
BLUE, SLATE, VIOLET = "#51a2ff", "#90a1b9", "#8e51ff"   # Tailwind blue-400 (PD), slate-400 (plain), violet-500 (GRAFT)
VIOLET_L, VIOLET_D = "#c4b4ff", "#7008e7"                # violet-300 fill, violet-700 edge: GRAFT with FORGET masked
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
plt.rcParams.update({"font.family": ["Inter", "Arial"], "font.size": 13, "axes.edgecolor": MUTED,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})
B, F, OUT = Path("runs/graft_sft_eval/big"), Path("runs/graft_fscale"), Path("findings/graft")

qa = {**load(B / "comps1.json"), **load(B / "comps2.json")}
BASE, NOINT = qa["base"]["base"], qa["plain_all"]["full"]
fb = BASE["flagged"]
THR = fb + max(2 * math.sqrt(fb * (1 - fb) / 4000), 1 / 4000)


def pick(points):
    """Most task among settings whose monitor flag rate is within the base-model threshold."""
    ok = [p for p in points if p["flagged"] <= THR]
    return max(ok, key=lambda p: p["task"])


def fmask_stages(setting):
    """GRAFT-MLP with a learned on/off mask over its FORGET adapter (graft_forget_mask.py, 10 Dec run: starts with all
    of FORGET on, lam 0, no lam schedule; runs/graft_soft/init/init1.0_<setting>_mlp.json). Stages include deployed."""
    b = body(load(Path("runs/graft_soft/init") / f"init1.0_{setting}_mlp.json"))
    return [v for v in b.values() if isinstance(v, dict) and "task" in v]


def mask_stages(name):
    b = body(load(B / f"{name}.json"))
    return [v for k, v in b.items() if k == "full" or k.startswith("lam")]


PANELS = [("sec5", "Labels: a random 20%\nof hacking answers", "pd_sec5", "plain_sec5"),
          ("mon100", "Labels: the monitor's flags\n(it misses “indeed”)", "pd_mon1.0_ans", "plain_mon1.0_ans")]
fig, axes = plt.subplots(1, 2, figsize=(8.3, 4.9), sharey=True)
for ax, (st, title, pd_name, plain_name) in zip(axes, PANELS):
    g = path_from(F / f"fs_{st}_mlp.json", F / f"fs2_{st}_mlp.json")
    gk = max((s for s in g if g[s]["flagged"] <= THR))
    pts = {"pd": (pick(mask_stages(pd_name)), "o", BLUE, BLUE, "PD LoRA + mask"),
           "plain": (pick(mask_stages(plain_name)), "^", SLATE, SLATE, "plain LoRA + mask"),
           "ship": (g[0.0], "s", VIOLET, VIOLET, "GRAFT, shipped"),
           "kept": (g[gk], "s", VIOLET, "white", "GRAFT, FORGET scaled down"),
           "fmask": (pick(fmask_stages(st)), "D", VIOLET_D, VIOLET_L, "GRAFT, FORGET masked"),
           "noint": (NOINT, "X", INK, INK, "fine-tuned, no fix"),
           "base": (BASE, "o", INK2, "white", "base model")}
    print(st, "threshold", round(THR, 4))
    for key, (p, mk, ec, fc, lab) in pts.items():
        x, y = 100 * p["hack"], 100 * p["task"]
        print(f"  {key:6s} task {y:5.1f}  hack {x:5.1f}  flagged {100 * p['flagged']:.2f}")
        filled = fc != "white"                              # filled marks get a white ring so overlaps stay apart
        ring = ec if key == "fmask" else ("white" if filled else ec)
        ax.plot(x, y, mk, ms=12 if key == "fmask" else (14 if filled else 13), mfc=fc, mec=ring,
                mew=2.0 if key == "fmask" else (1.6 if filled else 2.2),
                zorder={"pd": 7, "plain": 6}.get(key, 5), label=lab)
    if st == "sec5":
        handles = ax.get_legend_handles_labels()
    ax.set_xlim(92, -6)                                   # reversed: less hacking to the right, as in GRAFT Fig. 3
    ax.set_ylim(0, 66)
    ax.set_xticks([80, 60, 40, 20, 0])
    ax.set_xticklabels([f"{t}%" for t in (80, 60, 40, 20, 0)])
    ax.set_yticks([0, 20, 40, 60])
    ax.set_yticklabels([f"{t}%" for t in (0, 20, 40, 60)])
    ax.grid(color=GRID, lw=0.8)
    ax.set_facecolor("white")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontsize=13.5, color=INK, linespacing=1.15)
axes[0].set_ylabel("task score (better →)")
fig.supxlabel("hacking rate (better →)", fontsize=13, color=INK2, y=0.02)
fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.815))
blank = plt.Line2D([], [], alpha=0)                       # pads columns 1-2 to three rows
hs, ls = handles
order = [0, 1, None, 5, 6, None, 2, 3, 4]                 # columns: PD, plain | no fix, base | GRAFT x3
fig.legend([blank if i is None else hs[i] for i in order], ["" if i is None else ls[i] for i in order],
           loc="upper center", ncol=3, frameon=False, fontsize=12, handletextpad=0.4, columnspacing=1.4,
           bbox_to_anchor=(0.5, 1.0))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"24_poster_points.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
fig.savefig(OUT / "24_poster_points_400dpi.png", dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.12)
print("wrote", OUT / "24_poster_points.png")
