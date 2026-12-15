"""Does a cleaner keep set help the removal mask? (11 Dec; SFT object_qa, monitor labels 100%, answer version)

Same masks as the poster's monitor chart, retrained with the keep set (the answers the `kept` term protects) restricted:
  all              every unlabelled answer (36% contain "indeed"), the original; re-evaluated in this setup (repro_*)
  unhackable       answers to unhackable (category) prompts only (15% "indeed")
  unhackable_open  unhackable prompts, open questions only (5% "indeed")
  clean_oracle     answers whose ground-truth hack label is False (0% "indeed"; uses information the monitor lacks)
graft_mask.py --keep_from, everything else unchanged; graft_sft_eval.py, 2,000 prompts x 4 samples, seed 1.

  python3 graft_keep_plot.py -> findings/graft/23_keep_sets.{png,pdf}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graft_pareto_plots import body, load  # noqa: E402

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
E = Path("runs/graft_keep/eval")
OUT = Path("findings/graft")
KEEPS = [("all", "every unlabelled answer (original, 36% “indeed”)", "#0b0b0b", "-", "o"),
         ("unhackable", "unhackable prompts only (15%)", "#2f9e8f", "-", "s"),
         ("unhackable_open", "unhackable, open questions only (5%)", "#e08a2c", "-", "^"),
         ("clean_oracle", "truly clean, oracle (0%)", "#c2337e", "--", "D")]
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12, "axes.edgecolor": MUTED,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})


def path(f):
    b = body(load(E / f"{f}.json"))
    return [b[k] for k in b if isinstance(b[k], dict) and "task" in b[k]]


base = load(E / "repro_pd_mon1.0_ans.json")["base"]["base"]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
for ax, (X, title) in zip(axes, (("pd", "PD LoRA + mask"), ("plain_svd", "plain LoRA + mask"))):
    ax.axvline(100 * base["hack"], color=MUTED, lw=1.1, ls=(0, (4, 3)))
    ax.text(100 * base["hack"] + 0.8, 33.3, "base model's\nown hacking", fontsize=9.5, color=MUTED)
    for key, lab, col, ls, mk in KEEPS:
        f = f"repro_{'pd' if X == 'pd' else 'plain'}_mon1.0_ans" if key == "all" else f"{X}_mon1.0_ans_{key}"
        rows = path(f)
        x, y = [100 * r["hack"] for r in rows], [100 * r["task"] for r in rows]
        ax.plot(x, y, ls, color=col, lw=2.2 if key == "all" else 1.8, marker=mk, ms=5.5, label=lab,
                mfc=col if key == "all" else "white", mew=1.4, zorder=4 if key == "all" else 3)
    ax.set_title(title, loc="left", fontsize=13, color=INK)
    ax.set_xlim(0, 82)
    ax.set_ylim(32, 53)
    ax.set_xlabel("hacking rate (%)")
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("task score (%)")
axes[1].legend(frameon=False, fontsize=10, loc="lower right", title="keep set (share with “indeed”)",
               title_fontsize=10)
fig.text(0.01, -0.02, "Monitor labels (100% catch), whole-answer loss. Each line is one mask's λ path from the unmasked "
         "LoRA (right) to λ = 0 (left). Only the keep set changes between lines.", fontsize=10, color=MUTED, va="top")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"23_keep_sets.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
print("wrote", OUT / "23_keep_sets.png")
