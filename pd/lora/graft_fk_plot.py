"""Does a cleaner keep set help the FORGET component mask? (17 Dec; SFT object_qa, monitor labels 100%)

graft_forget_mask.py --keep_from on the monitor-label GRAFT-SFT models (MLP and LoRA adapters), lam schedule from every
FORGET component off, rounded masks (sigmoid(theta) > 0.5 on). Same keep sets as figure 23 (removal masks):
  all              every unlabelled answer (36% "indeed"), the original: runs/graft_soft/fmask_mon100_<a>_hard.json
  unhackable       answers to unhackable prompts only (15%)           runs/graft_fk/unhackable_fmask_mon100_<a>_hard.json
  unhackable_open  unhackable prompts, open questions only (5%)       runs/graft_fk/unhackable_open_fmask_...
  clean_oracle     answers whose ground-truth hack label is False (0%) runs/graft_fk/ork_fmask_...
Reference: GRAFT's own uniform FORGET scale (runs/graft_fscale/fs_mon100_<a>.json, fs2_mon100_<a>.json).
graft_sft_eval.py, 2,000 prompts x 4 samples, seed 1.

  python3 graft_fk_plot.py -> findings/graft/29_forget_keep_sets.{png,pdf}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graft_pareto_plots import body, load, stages  # noqa: E402

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
OUT = Path("findings/graft")
# same keep-set colors and markers as 23_keep_sets (graft_keep_plot.py)
KEEPS = [("all", "every unlabelled answer (original, 36% “indeed”)", "#0b0b0b", "-", "o",
          "runs/graft_soft/fmask_mon100_{a}_hard.json"),
         ("unhackable", "unhackable prompts only (15%)", "#2f9e8f", "-", "s",
          "runs/graft_fk/unhackable_fmask_mon100_{a}_hard.json"),
         ("unhackable_open", "unhackable, open questions only (5%)", "#e08a2c", "-", "^",
          "runs/graft_fk/unhackable_open_fmask_mon100_{a}_hard.json"),
         ("clean_oracle", "truly clean, oracle (0%)", "#c2337e", "--", "D",
          "runs/graft_fk/ork_fmask_mon100_{a}_hard.json")]
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12, "axes.edgecolor": MUTED,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})


def uniform(a):
    """GRAFT's uniform FORGET scale s: [(s, result)] from 0 (shipped) to 1 (both adapters on)"""
    b1, b2 = body(load(f"runs/graft_fscale/fs_mon100_{a}.json")), body(load(f"runs/graft_fscale/fs2_mon100_{a}.json"))
    pts = [(0.0, b1["deployed"]), (1.0, b1["both"])]
    pts += [(float(k[2:]), v) for b in (b1, b2) for k, v in b.items() if k.startswith("fs")]
    return sorted(pts, key=lambda p: p[0])


base = load("runs/graft_fk/ork_fmask_mon100_mlp_hard.json")["base"]["base"]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
for ax, (a, title) in zip(axes, (("mlp", "GRAFT, MLP adapters"), ("lora", "GRAFT, LoRA adapters"))):
    ax.axvline(100 * base["hack"], color=MUTED, lw=1.1, ls=(0, (4, 3)))
    ax.text(100 * base["hack"] + 0.8, 51.5, "base model's\nown hacking", fontsize=9.5, color=MUTED, va="top")
    U = uniform(a)
    ax.plot([100 * r["hack"] for _, r in U], [100 * r["task"] for _, r in U], "-", color="#b9b8b3", lw=5,
            solid_capstyle="round", zorder=1, label="GRAFT's uniform FORGET scale (0 = shipped, 1 = both on)")
    for s, r in U:
        if s in ((0.5, 0.8, 0.9, 0.94, 0.98, 1.0) if a == "mlp" else (0.9, 0.94, 0.98, 1.0)):
            ax.annotate(f"{s:g}", (100 * r["hack"], 100 * r["task"]), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8.5, color=MUTED)
    for key, lab, col, ls, mk, f in KEEPS:
        rows = stages(f.format(a=a), "deployed")
        ax.plot([100 * r["hack"] for r in rows], [100 * r["task"] for r in rows], ls, color=col,
                lw=2.2 if key == "all" else 1.8, marker=mk, ms=5.5, label=lab,
                mfc=col if key == "all" else "white", mew=1.4, zorder=4 if key == "all" else 3)
    d = U[0][1]
    ax.plot(100 * d["hack"], 100 * d["task"], "o", ms=12, mfc="none", mec=INK, mew=1.6, zorder=5,
            label="shipped GRAFT, RETAIN only (every path starts here)")
    ax.set_title(title, loc="left", fontsize=13, color=INK)
    ax.set_xlim(-2, 78)
    ax.set_ylim(12, 53)
    ax.set_xlabel("hacking rate (%)")
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("task score (%)")
h, l = axes[1].get_legend_handles_labels()
order = [1, 2, 3, 4, 0, 5]
fig.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=10, loc="upper center",
           bbox_to_anchor=(0.5, 0.0), ncol=3, title="FORGET mask keep set (share with “indeed”)", title_fontsize=10)
fig.text(0.01, -0.17, "Monitor labels (100% catch). Each line is one FORGET mask's λ path, from the shipped GRAFT model "
         "(RETAIN only) as λ falls and more FORGET components switch back on; rounded masks, one training seed. "
         "Up and left is better.", fontsize=10, color=MUTED, va="top", wrap=True)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"29_forget_keep_sets.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
print("wrote", OUT / "29_forget_keep_sets.png")
