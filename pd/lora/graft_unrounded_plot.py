"""Your removal masks without rounding (SFT object_qa, SmolLM2-135M): task against true hacking along the lambda path,
the mask deployed at its learned values (unrounded, solid) next to the same mask rounded to 0 / 1 (faint, dashed).

  unrounded  runs/graft_soft/mask_{pd,plain_svd}_{sec5,mon1.0}_ans_soft.json   (10 Dec soft eval)
  rounded    runs/graft_sft_eval/big/{pd,plain}_{sec5,mon1.0_ans}.json          (the poster charts' data)

  python3 graft_unrounded_plot.py -> findings/graft/22_unrounded.{png,pdf}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graft_pareto_plots import body, load  # noqa: E402

BLUE, GREY = "#2a78d6", "#8a8984"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
R = Path("runs")
OUT = Path("findings/graft")
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12, "axes.edgecolor": MUTED,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})


def path(f):
    b = body(load(f))
    return [b["full"]] + [b[k] for k in b if k.startswith("lam")]


PANELS = [("Section 5 labels", "sec5", "sec5_ans", "sec5"), ("Monitor labels (100% catch)", "mon1.0_ans", "mon1.0_ans", "mon1.0_ans")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, (title, pd_hard, soft_tag, plain_hard) in zip(axes, PANELS):
    for name, col, soft_file, hard_file in (
            ("plain LoRA + mask", GREY, f"mask_plain_svd_{soft_tag}_soft", f"plain_{plain_hard}"),
            ("PD LoRA + mask", BLUE, f"mask_pd_{soft_tag}_soft", f"pd_{pd_hard}")):
        soft, hard = path(R / "graft_soft" / f"{soft_file}.json"), path(R / "graft_sft_eval/big" / f"{hard_file}.json")
        for rows, ls, mfc, a, lw, lab in ((hard, "--", "white", 0.55, 1.6, f"{name}, rounded"),
                                          (soft, "-", col, 1.0, 2.4, f"{name}, unrounded")):
            x, y = [100 * r["hack"] for r in rows], [100 * r["task"] for r in rows]
            ax.plot(x, y, ls, color=col, lw=lw, alpha=a, marker="o", ms=6, mfc=mfc, mec=col, mew=1.4, label=lab)
        print(title, name, "max |diff| task", round(100 * max(abs(s["task"] - h["task"]) for s, h in zip(soft, hard)), 2),
              "hack", round(100 * max(abs(s["hack"] - h["hack"]) for s, h in zip(soft, hard)), 2))
    ax.set_title(title, loc="left", fontsize=13, color=INK)
    ax.set_xlim(0, 82)
    ax.set_ylim(32, 53)
    ax.set_xlabel("hacking rate (%)")
    ax.grid(color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("task score (%)")
axes[1].legend(frameon=False, fontsize=10.5, loc="lower right")
fig.text(0.01, -0.02, "Each line is one mask's λ path, from the unmasked LoRA (right) to λ = 0 (left). Unrounded: each "
         "component deployed at its learned value σ(θ). Rounded: switched fully off when σ(θ) > 0.5.",
         fontsize=10, color=MUTED, ha="left", va="top")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"22_unrounded.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
print("wrote", OUT / "22_unrounded.png")
