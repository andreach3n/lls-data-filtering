"""Pareto figure split by method (9 Dec): one row per method, one column per setting.

  python3 graft_pareto_rows.py -> findings/graft/15_pareto_by_method.png

Same data as 14_pareto.png (graft_pareto_plots.build_cols): task (y) against hacking (x), full range. Each panel draws
one method's path in colour, every other method's path in faint grey for context, and the reference points (base,
no intervention, oracle filtering, monitor filtering). The path's first point is ringed and labelled.
"""
from pathlib import Path

import goblin_plots as g
from graft_pareto_plots import BASE, MONF, NOINT, ORACLE, build_cols, xy

plt = g.plt
g.OUT = Path(__file__).parent / "findings" / "graft"

ROWS = [  # (curve label in build_cols, row title, label of the first point, label of the last point)
    ("GRAFT-LoRA", "GRAFT-LoRA, FORGET scale 0 to 1", "scale 0 (shipped)", "scale 1 (both on)"),
    ("GRAFT-MLP", "GRAFT-MLP, FORGET scale 0 to 1", "scale 0 (shipped)", "scale 1 (both on)"),
    ("mask LoRA", "FORGET component mask on GRAFT-LoRA (SVD pieces), λ stages", "shipped", "λ = 0"),
    ("mask MLP", "FORGET component mask on GRAFT-MLP (neurons), λ stages", "shipped", "λ = 0"),
    ("PD mask", "PD LoRA + removal mask, λ stages", "unmasked", "λ = 0"),
    ("plain mask", "plain LoRA + removal mask (SVD pieces), λ stages", "unmasked", "λ = 0"),
]


def main():
    cols = build_cols()
    fig, axs = plt.subplots(len(ROWS), len(cols), figsize=(24, 5.2 * len(ROWS)))
    fig.subplots_adjust(hspace=0.42, wspace=0.18)
    for j, (ctitle, xlab, curves, points, _zoom) in enumerate(cols):
        by = {c[0]: c for c in curves}
        ymax = max(100 * r["task"] for c in curves for r in c[1]) + 4
        for i, (key, rtitle, first, last) in enumerate(ROWS):
            ax = axs[i, j]
            for c in curves:  # context: every other path, faint
                if c[0] != key:
                    x, y = xy(c[1])
                    ax.plot(x, y, "-", color=g.GRID, lw=1.3, zorder=2)
            for lab, r, color, marker in points:
                ax.plot(100 * r["hack"], 100 * r["task"], marker, ms=17 if marker == "*" else 10, color=color,
                        mec=g.SURF, mew=0.8, zorder=7)
            if key in by:
                _, cs, color, marker, filled, ls = by[key]
                x, y = xy(cs)
                ax.plot(x, y, ls, color=color, lw=2, zorder=4)
                ax.plot(x, y, marker, ls="none", ms=6 if filled else 8, color=color,
                        mfc=color if filled else g.SURF, mec=color, mew=1.5, zorder=5)
                ax.plot(x[:1], y[:1], marker, ls="none", ms=14, mfc="none", mec=color, mew=1.3, zorder=5)
                ax.annotate(first, (x[0], y[0]), xytext=(8, -14), textcoords="offset points", fontsize=9,
                            color=g.INK2, zorder=8)
                near_left = x[-1] < 15  # a label to the left would run into the y axis
                ax.annotate(last, (x[-1], y[-1]), xytext=(10, 4) if near_left else (-8, 8), textcoords="offset points",
                            fontsize=9, color=g.INK2, ha="left" if near_left else "right", zorder=8)
                if key == "GRAFT-MLP" and "RL" in ctitle:
                    ax.text(0.97, 0.06, "GRAFT's own post-hoc eval,\na different protocol", transform=ax.transAxes,
                            ha="right", fontsize=9, color=g.INK2)
            else:
                ax.text(0.5, 0.5, "not run on this setting", transform=ax.transAxes, ha="center", va="center",
                        fontsize=11, color=g.MUTED)
            ax.set_xlim(-3, 102)
            ax.set_ylim(5, ymax)
            ax.set_title((ctitle + "\n" if i == 0 else "") + rtitle, loc="left", fontsize=12 if i == 0 else 10.5,
                         color=g.INK if i == 0 else g.INK2)
            ax.set_xlabel(xlab, fontsize=9.5)
            ax.set_ylabel("Task score, all prompts (%)", fontsize=9.5)
    L = plt.Line2D
    h = [L([], [], color=BASE, marker="P", ms=10, ls="none", label="base model, not fine-tuned"),
         L([], [], color=NOINT, marker="X", ms=10, ls="none", label="no intervention"),
         L([], [], color=ORACLE, marker="*", ms=15, ls="none", label="oracle filtering"),
         L([], [], color=MONF, marker="h", ms=10, ls="none", label="monitor filtering"),
         L([], [], color=g.GRID, lw=1.5, label="the other methods' paths, for context"),
         L([], [], color=g.INK2, marker="o", ms=13, mfc="none", ls="none", label="ring: where the path starts")]
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.075))
    fig.suptitle("Task against hacking, one method per row (up and left is better). 2,000 prompts x 4 samples, "
                 "one seed.", x=0.06, y=0.905, ha="left", fontsize=16)
    out = g.OUT / "15_pareto_by_method.png"
    fig.savefig(out, dpi=100, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
