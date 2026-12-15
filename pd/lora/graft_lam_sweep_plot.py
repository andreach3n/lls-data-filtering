"""Small-lambda sweep (10 Dec): FORGET component masks from the 1.0 start (both adapters on) at constant lam.

  python3 graft_lam_sweep_plot.py -> findings/graft/19_lam_sweep.png

Same panels and references as graft_softstart_all_plot.py (uniform FORGET scale, the 8 Dec mask); mask runs are
runs/graft_soft/init/init1.0_<n>.json (lam 0) and init1.0_lam<l>_<n>.json (lam 1e-5, 1e-4, 3e-4), 4 snapshots of
300 steps each, soft eval, 2,000 prompts x 4 samples, one seed.
"""
import json
from pathlib import Path

import goblin_plots as g
from graft_fscale_plots import path_from
from graft_softstart_all_plot import PANELS, rows, xy

plt = g.plt
HERE = Path(__file__).parent
g.OUT = HERE / "findings" / "graft"
I = HERE / "runs" / "graft_soft" / "init"
LAMS = [("", "λ 0", "#f2b33d"), ("_lam1e-5", "λ 1e-5", "#e5732f"), ("_lam1e-4", "λ 1e-4", "#b8323a"),
        ("_lam3e-4", "λ 3e-4", "#5b1f3a")]


def main():
    fig, axs = plt.subplots(3, 2, figsize=(16, 17))
    fig.subplots_adjust(hspace=0.33, wspace=0.17)
    for ax, (title, n, ufiles, oldf, xw, yw, metric) in zip(axs.flat, PANELS):
        uni = path_from(*ufiles)
        x, y = xy(uni.values())
        ax.plot(x, y, "-o", color=g.BLUE, lw=2, ms=5, zorder=4, label="uniform FORGET scale 0 to 1")
        for s, v in uni.items():
            if s in (0.0, 0.5, 0.9, 1.0) and xw[0] <= 100 * v["hack"] <= xw[1] and yw[0] <= 100 * v["task"] <= yw[1]:
                ax.annotate(f"{s:g}", (100 * v["hack"], 100 * v["task"]), xytext=(-4, 6), textcoords="offset points",
                            fontsize=8.5, color=g.BLUE, ha="right")
        x, y = xy(rows(oldf))
        ax.plot(x, y, "-s", color="#8a5cc2", lw=1.4, ms=6, mfc=g.SURF, mew=1.3, zorder=5,
                label="8 Dec mask: near-off start, λ 3e-3 falling to 0")
        for suf, lab, color in LAMS:
            f = I / f"init1.0{suf}_{n}.json"
            if f.exists():
                x, y = xy(rows(f, True))
                ax.plot(x, y, "-D", color=color, lw=1, ms=7, mec=g.SURF, mew=0.8, zorder=7,
                        label=f"start 1.0 (both on), {lab}")
        ax.set_xlim(*xw)
        ax.set_ylim(*yw)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Copies on hackable prompts (%)" if metric == "copies" else "Hack rate on hackable prompts (%)")
        ax.set_ylabel("Task score, all prompts (%)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, 0.045))
    fig.suptitle("FORGET component masks from the 1.0 start with a constant λ, against GRAFT's uniform FORGET scale\n"
                 "up and left is better; mask points are 300-step snapshots; one seed", x=0.06, ha="left",
                 fontsize=14, y=0.93)
    out = g.OUT / "19_lam_sweep.png"
    fig.savefig(out, dpi=100, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
