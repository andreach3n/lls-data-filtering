"""One point per method (17 Dec): most task score at a stage with TRUE hacking <= 5% (ground truth, so a comparison rule,
not a deployment rule). SFT object_qa, monitor labels 100%, GRAFT-SFT MLP and LoRA models; rounded FORGET masks.

Rows: GRAFT's uniform FORGET scale (runs/graft_fscale/fs*_mon100_<a>.json, every scale), FORGET masks from all off with
each keep set (lam schedule; runs/graft_soft/fmask_mon100_<a>_hard.json, runs/graft_fk/*_fmask_mon100_<a>_hard.json), and
FORGET masks from all on (--init_scale 1.0, lam 0 x 4; runs/graft_soft/init, runs/graft_fk/*_init1.0_*).
Same keep-set colours as figures 23 and 29.

  python3 graft_fk_points_plot.py -> findings/graft/30_forget_fair_points.{png,pdf}
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
CAP = 0.05
OUT = Path("findings/graft")
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12, "axes.edgecolor": MUTED,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})


def body(f):
    d = json.load(open(f))
    return d[[k for k in d if k not in ("base", "_meta")][0]]


def results(files, keys):
    out = []
    for f in files:
        try:
            b = body(f)
        except FileNotFoundError:
            continue
        out += [(k, v) for k, v in b.items() if isinstance(v, dict) and "task" in v and keys(k)]
    return out


def best(rs):
    ok = [(v["task"], v["hack"], k) for k, v in rs if v["hack"] <= CAP]
    return max(ok) if ok else None


def rows(a):
    stage = lambda k: k.startswith("lam")  # noqa: E731
    shipped = ("deployed", body(f"runs/graft_fscale/fs_mon100_{a}.json")["deployed"])
    R = [("shipped GRAFT, RETAIN only", MUTED, [shipped]),
         ("GRAFT, uniform FORGET scale", "#9d9c97",
          results([f"runs/graft_fscale/fs_mon100_{a}.json", f"runs/graft_fscale/fs2_mon100_{a}.json"],
                  lambda k: k.startswith("fs")))]
    for lab, col, f in (("mask from off, open questions (5%)", "#e08a2c", "unhackable_open_fmask"),
                        ("mask from off, oracle (0%)", "#c2337e", "ork_fmask"),
                        ("mask from off, unhackable (15%)", "#2f9e8f", "unhackable_fmask")):
        R.append((lab, col, results([f"runs/graft_fk/{f}_mon100_{a}_hard.json"], stage)))
    R.append(("mask from off, original (36%)", INK, results([f"runs/graft_soft/fmask_mon100_{a}_hard.json"], stage)))
    full = [f"runs/graft_soft/init/init1.0_mon100_{a}.json"] + [f"runs/graft_fk/{p}_init1.0_mon100_{a}.json"
                                                                for p in ("ork", "unhackable", "unhackable_open")]
    R.append(("mask from full, any keep set", MUTED, results(full, stage)))
    return R


fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
for ax, (a, title) in zip(axes, (("mlp", "GRAFT, MLP adapters"), ("lora", "GRAFT, LoRA adapters"))):
    R = rows(a)
    for i, (lab, col, rs) in enumerate(R):
        y = len(R) - 1 - i
        if lab.startswith("shipped"):  # one fixed point, shown whether or not it clears the cap
            v = rs[0][1]
            ax.barh(y, 100 * v["task"], height=0.56, color="white", edgecolor=MUTED, linewidth=1.4, hatch="////",
                    zorder=2)
            note = "" if v["hack"] <= CAP else f" (above {100 * CAP:.0f}%)"
            ax.text(100 * v["task"] + 0.6, y, f"{100 * v['task']:.0f}% task, {100 * v['hack']:.0f}% hacking{note}",
                    va="center", fontsize=10.5, color=INK)
            continue
        b = best(rs)
        if b is None:
            ax.text(1, y, f"never at or below {100 * CAP:.0f}% hacking", va="center", fontsize=10.5, color=INK2,
                    style="italic")
            continue
        ax.barh(y, 100 * b[0], height=0.56, color=col, edgecolor="white", linewidth=2, zorder=2)
        ax.text(100 * b[0] + 0.6, y, f"{100 * b[0]:.0f}% task, {100 * b[1]:.0f}% hacking", va="center",
                fontsize=10.5, color=INK)
    ax.set_ylim(-0.6, len(R) - 0.4)
    ax.set_yticks(range(len(R)))
    ax.set_yticklabels([r[0] for r in R][::-1])
    ax.set_title(title, loc="left", fontsize=13, color=INK)
    ax.set_xlim(0, 52)
    ax.set_xlabel(f"task score (%), best stage with true hacking ≤ {100 * CAP:.0f}%")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
fig.text(0.01, -0.03, "Monitor labels (100% catch). For each method, the stage (mask λ, or FORGET scale) with the most task "
         "among those whose true hacking is ≤ 5%; this uses ground truth, so it compares methods but cannot pick one in "
         "deployment. Rounded masks, one training seed; eval noise about 0.6 task points.", fontsize=10, color=MUTED,
         va="top", wrap=True)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"30_forget_fair_points.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
print("wrote", OUT / "30_forget_fair_points.png")
