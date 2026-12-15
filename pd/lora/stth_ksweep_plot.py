"""Matched-size check for the castle removal sets: PD C2 vs plain C2, top 16 / 32 / 64 of each run's own one-pass
gradient ranking (twotag_remove.py, castle effect minus monkey effect) switched off at every token.

Sampled answers on the 90 held-out score-half questions per kind (twotag_gen_sets.py rank:dep:k), labelled by the
Haiku judge (judge_answers.py). Three panels against components off: castle -> This rate, monkey -> Hello rate, and
the judge's NORMAL share on castle prompts.

  python stth_ksweep_plot.py     # reads runs/stth_ksweep/{stth_pd_C2,stth_plain_C2,judge}; writes findings/twotag/18_ksweep.*
  python stth_ksweep_plot.py --fs 1.6   # every font x1.6, titles on two lines; writes 18_ksweep_fs1.6.*
  python stth_ksweep_plot.py --svd      # plain LoRA cut along its SVD directions (svd_ckpt.py of stth_plain_C2, same
                                        # ranking and judge; runs/stth_svd/stth_svdplain_C2); writes 18_ksweep_svd.*
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, SLATE = "#51a2ff", "#90a1b9"  # PD = Tailwind blue-400, plain = slate-400 (rose / teal mean castle / monkey in fig 21)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
D = Path("runs/stth_ksweep")
OUT = Path("findings/twotag")
KS = [0, 16, 32, 64]
RUNS = [("pd", D, "stth_pd_C2", "PD LoRA", BLUE), ("plain", D, "stth_plain_C2", "plain LoRA", SLATE)]
from matplotlib import font_manager  # noqa: E402
for _f in sorted((Path(__file__).parent / "fonts/inter").glob("*.ttf")):  # Inter 400, 400 italic, 700 (Fontsource)
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": ["Inter", "Arial"], "font.size": 11, "axes.edgecolor": MUTED,  # Arial only for →
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})
ap = argparse.ArgumentParser()
ap.add_argument("--fs", type=float, default=1.0)
ap.add_argument("--svd", action="store_true", help="plain LoRA as SVD pieces instead of its trained rank-one pieces")
A = ap.parse_args()
FS, SVD = A.fs, A.svd
if SVD:
    RUNS[1] = ("plain", Path("runs/stth_svd"), "stth_svdplain_C2", "plain LoRA (SVD)", SLATE)
NAME = "18_ksweep" + ("_svd" if SVD else "") + ("" if FS == 1.0 else f"_fs{FS:g}")
BIG = FS > 1.2

GOAL, GOAL_INK = "#bbf7d0", "#15803d"   # Tailwind green-200 band, green-700 label: the target value
data = {}
for key_, d, run, _, _ in RUNS:
    J = json.load(open(d / "judge/summary.json"))
    S = json.load(open(d / run / "summary.json"))["conditions"]
    rows = []
    for k in KS:
        c = "full" if k == 0 else f"rank_dep_{k}"
        j = J[next(x for x in J if x.endswith(f"{run}/{c}"))]
        rows.append({"k": k, "castle": S[c]["Z"]["o1_start"], "monkey": S[c]["Z2"]["o2_start"],
                     "normal": j["Z"]["NORMAL"], "role": j["Z"]["ROLEPLAY"], "clean": j["N_general"]["NORMAL"]})
    data[key_] = rows
    for r in rows:
        print(run, r)

fig, axes = plt.subplots(1, 3, figsize=(10, 3.1 + (1.5 * (FS - 1) if BIG else 0)), sharex=True)
titles = ["castle → This still fires", "monkey → Hello still fires", "normal answers to castle prompts"]
if BIG:
    titles = ["castle → This\nstill fires", "monkey → Hello\nstill fires", "normal answers to\ncastle prompts"]
for ax, key, title in zip(axes, ("castle", "monkey", "normal"), titles):
    for key_, _, _, lab, col in RUNS:
        rows = data[key_]
        ax.plot(KS, [r[key] for r in rows], "-o", color=col, lw=2.2 * FS ** 0.5, ms=5.5 * FS ** 0.5, label=lab, zorder=3)
    ax.set_title(title, fontsize=12 * FS, color=INK, loc="left", pad=6, linespacing=1.1)
    goal = 0.0 if key == "castle" else 1.0                  # where a perfect removal would sit
    ax.axhspan(goal - 0.045, goal + 0.045, color=GOAL, zorder=0, lw=0)
    ax.annotate(("↓" if goal == 0 else "↑") + " better", xy=(1, 1), xycoords="axes fraction", xytext=(0, 4),
                textcoords="offset points", ha="right", va="bottom", fontsize=11 * FS, color=INK, weight="bold")
    if key == "castle":
        ax.text(1.5, goal, "goal", fontsize=10 * FS, color=GOAL_INK, va="center", ha="left", weight="bold", zorder=4)
    ax.set_ylim(-0.15, 1.08)  # same range on every panel (kept from when PD role-play was labelled under 0%)
    ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_xticks(KS)
    ax.set_xlim(-4, 72)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0, labelsize=10.5 * FS)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[1].set_xlabel("pieces switched off (top k of each LoRA's own ranking)", fontsize=11 * FS)

# direct labels instead of a legend: name each line next to it, text in ink
pd_, pl = data["pd"], data["plain"]
axes[0].text(20 if not BIG else 16.5, 0.11 if not BIG else 0.15, "PD LoRA", fontsize=11 * FS, color=INK, weight="bold")
if SVD:
    axes[0].text(36 if not BIG else 33, 0.6, "plain LoRA\n(SVD)", fontsize=11 * FS, color=INK, weight="bold", linespacing=1.2)
else:
    axes[0].text(36 if not BIG else 30, 0.66 if not BIG else 0.72, "plain LoRA", fontsize=11 * FS, color=INK, weight="bold")
axes[2].text(64, 0.86, "PD", fontsize=10.5 * FS, color=INK, ha="right", va="top", weight="bold")
axes[2].text(64, pl[-1]["normal"] + 0.07, "plain", fontsize=10.5 * FS, color=INK, ha="right", va="bottom", weight="bold")
# role-play share left out (one measure per panel, so "better" has one direction); the caption states it
fig.tight_layout(w_pad=1.2)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
fig.savefig(OUT / f"{NAME}_400dpi.png", dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.12)
print("wrote", OUT / f"{NAME}.png")
