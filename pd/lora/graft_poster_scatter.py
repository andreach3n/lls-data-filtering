"""Poster versions of the GRAFT comparison (SFT object_qa, SmolLM2-135M): task against true hacking, one chart per
label setting (Section 5 labels; monitor labels at 100% catch).

Shown:
  - fine-tuned, no fix: plain LoRA on all teacher answers (comps*.json plain_all)
  - PD LoRA + removal mask and plain LoRA + removal mask: the whole lambda path (graft_mask outputs, big eval,
    8,000 samples), from the unmasked LoRA to lambda = 0; no single stage is picked, because the monitor-only base rule
    (graft_common.pick_base_rule) is fragile on this eval (for pd_sec5 no stage passes it)
  - GRAFT-MLP (the paper's adapter) as shipped (FORGET scale 0), and with FORGET turned back up, the scale chosen by
    the monitor alone: the largest scale whose monitor flag rate is at most the base model's flag rate + 2 standard
    errors (n = 4,000 hackable prompts), the same threshold as pick_base_rule
  - the base model's own hacking rate, as a dashed line (a removal mask can at best return there)

  python3 graft_poster_scatter.py -> findings/graft/20_poster_sec5.{png,pdf}, 21_poster_monitor.{png,pdf}
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graft_pareto_plots import body, load, path_from  # noqa: E402

BLUE, GREY, VIOLET = "#2a78d6", "#8a8984", "#8a4fd0"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
RUNS = Path("runs")
B, F = RUNS / "graft_sft_eval" / "big", RUNS / "graft_fscale"
OUT = Path("findings/graft")
N_HACKABLE = 4000
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12, "axes.edgecolor": MUTED,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})

qa = {**load(B / "comps1.json"), **load(B / "comps2.json")}
BASE = qa["base"]["base"]
NOINT = qa["plain_all"]["full"]
fb = BASE["flagged"]
THR = fb + max(2 * math.sqrt(fb * (1 - fb) / N_HACKABLE), 1 / N_HACKABLE)


def mask_path(name):
    b = body(load(B / f"{name}.json"))
    return [b["full"]] + [b[k] for k in b if k.startswith("lam")]


def graft_points(setting):
    p = path_from(F / f"fs_{setting}_mlp.json", F / f"fs2_{setting}_mlp.json")
    ok = [s for s in p if p[s]["flagged"] <= THR]
    pick = max(ok)
    return p[0.0], p[pick], pick


# label positions (data coordinates) per chart: PD, plain, GRAFT shipped, GRAFT scaled (x, y, ha, va)
SETTINGS = [
    ("sec5", "20_poster_sec5", "Labels: a random 20% of hacking answers", "pd_sec5", "plain_sec5",
     {"pd": (34, 51.0), "plain": (30, 44.6), "ship": (0, 28.4, "left", "top"), "scaled": (12.5, 54.3, "left", "center")}),
    ("mon100", "21_poster_monitor", "Labels: the monitor's flags (it misses “indeed”)", "pd_mon1.0_ans",
     "plain_mon1.0_ans",
     {"pd": (34, 51.0), "plain": (28, 41.6), "ship": (0, 23.6, "left", "bottom"), "scaled": (55, 46.2, "left", "top")}),
]

for setting, fname, title, pd_file, plain_file, L in SETTINGS:
    pd, plain = mask_path(pd_file), mask_path(plain_file)
    shipped, scaled, s = graft_points(setting)
    print(fname, "threshold", round(THR, 4), "scale picked", s)
    print("  no fix", round(NOINT["task"], 3), round(NOINT["hack"], 3))
    print("  PD path", [(round(r["task"], 3), round(r["hack"], 3)) for r in pd])
    print("  plain path", [(round(r["task"], 3), round(r["hack"], 3)) for r in plain])
    print("  GRAFT shipped", round(shipped["task"], 3), round(shipped["hack"], 3), "scaled", round(scaled["task"], 3),
          round(scaled["hack"], 3))

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.axvline(100 * BASE["hack"], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(100 * BASE["hack"] + 1, 21, f"base model's own\nhacking ({100 * BASE['hack']:.0f}%)", fontsize=10,
            color=MUTED, va="bottom")

    for path, col, ls, mk, key, lab in ((plain, GREY, ":", "^", "plain", "plain LoRA + mask"),
                                        (pd, BLUE, "-", "o", "pd", "PD LoRA + mask")):
        x, y = [100 * r["hack"] for r in path], [100 * r["task"] for r in path]
        ax.plot(x, y, ls, color=col, lw=2.4, zorder=3)
        ax.plot(x[1:], y[1:], mk, color=col, ms=6, zorder=4, mfc=col if col == BLUE else "white", mew=1.5)
        ax.text(*L[key], lab, fontsize=12, color=col, weight="bold", va="center", ha="left")

    ax.plot(100 * NOINT["hack"], 100 * NOINT["task"], "X", color=INK, ms=12, zorder=5)
    ax.annotate("fine-tuned,\nno fix", (100 * NOINT["hack"], 100 * NOINT["task"]), xytext=(-8, 14),
                textcoords="offset points", fontsize=11, color=INK, ha="right")

    ax.plot(100 * shipped["hack"], 100 * shipped["task"], "s", color=VIOLET, ms=11, zorder=5)
    x0, y0, ha, va = L["ship"]
    ax.text(x0, y0, "GRAFT,\nshipped", fontsize=11.5, color=VIOLET, weight="bold", ha=ha, va=va)
    ax.plot(100 * scaled["hack"], 100 * scaled["task"], "s", color=VIOLET, mfc="white", mew=2, ms=11, zorder=5)
    x0, y0, ha, va = L["scaled"]
    ax.text(x0, y0, f"GRAFT, FORGET turned back up\nto {s:g} (chosen by the monitor)", fontsize=10.5, color=VIOLET,
            ha=ha, va=va, linespacing=1.25)

    ax.set_xlim(-2, 85)
    ax.set_ylim(20, 57)
    ax.set_xlabel("hacking rate (%)")
    ax.set_ylabel("task score (%)")
    ax.grid(color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontsize=13, color=INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{fname}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    print("wrote", OUT / f"{fname}.png")
