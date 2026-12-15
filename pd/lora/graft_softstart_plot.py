"""Soft start, one model (10 Dec): GRAFT-MLP, SFT object_qa, Section 5 labels. Task against hacking.

  python3 graft_softstart_plot.py -> findings/graft/17_softstart_sec5_mlp.png

Uniform FORGET scale path (runs/graft_fscale fs_/fs2_sec5_mlp), the 8 Dec FORGET component mask started nearly off
(runs/graft_soft/fmask_sec5_mlp_hard.json, retrained 10 Dec, every lam stage), and the same mask started with every
FORGET neuron at 0.9 (graft_forget_mask.py --init_scale 0.9 --lams 0 0 0 0, runs/graft_soft/init, soft eval, one point
per 300-step snapshot). 2,000 prompts x 4 samples, one seed.
"""
import json
from pathlib import Path

import goblin_plots as g
from graft_fscale_plots import body, path_from

plt = g.plt
HERE = Path(__file__).parent
g.OUT = HERE / "findings" / "graft"
R = HERE / "runs"
UNI, OLD, NEW = g.BLUE, "#8a5cc2", g.ORANGE


def rows(f):
    b = body(json.load(open(f)))
    return [v for k, v in b.items() if isinstance(v, dict) and "task" in v]


def main():
    uni = path_from(R / "graft_fscale/fs_sec5_mlp.json", R / "graft_fscale/fs2_sec5_mlp.json")
    old = rows(R / "graft_soft/fmask_sec5_mlp_hard.json")  # deployed + 7 lam stages
    new = rows(R / "graft_soft/init/init0.9_sec5_mlp.json")[1:]  # 4 snapshots (skip the deployed row)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(wspace=0.22)
    for ax, zoom in zip(axs, (False, True)):
        xs, ys = [100 * v["hack"] for v in uni.values()], [100 * v["task"] for v in uni.values()]
        ax.plot(xs, ys, "-o", color=UNI, lw=2, ms=6, zorder=4, label="GRAFT-MLP, uniform FORGET scale 0 to 1")
        for s, v in uni.items():
            if (s in (0.0, 0.5, 0.9, 0.94) and zoom and v["hack"] < 0.025) or (not zoom and s in (0.96, 1.0)):
                ax.annotate(f"scale {s:g}", (100 * v["hack"], 100 * v["task"]), xytext=(7, -12),
                            textcoords="offset points", fontsize=9, color=UNI)
        ax.plot([100 * v["hack"] for v in old], [100 * v["task"] for v in old], "-s", color=OLD, lw=1.8, ms=7,
                mfc=g.SURF, mew=1.5, zorder=5, label="FORGET component mask, started nearly off (λ stages)")
        ax.plot([100 * v["hack"] for v in new], [100 * v["task"] for v in new], "D", color=NEW, ms=9, zorder=6,
                mec=g.SURF, mew=1, label="FORGET component mask, started with every neuron at 0.9 (4 snapshots)")
        if zoom:
            ax.set_xlim(-0.15, 2.0)
            ax.set_ylim(27, 55)
            ax.set_title("zoom: hacking below 2%", loc="left", fontsize=11, color=g.INK2)
            ax.annotate("started nearly off:\nbest stage 46 task", (0, 46.8), xytext=(0.45, 41), fontsize=9.5,
                        color=OLD, arrowprops=dict(arrowstyle="-", color=OLD, lw=0.8))
            ax.annotate("started at 0.9:\n50.4-50.8 task, 0% hacking", (0, 50.6), xytext=(0.45, 47.5),
                        fontsize=9.5, color=NEW, arrowprops=dict(arrowstyle="-", color=NEW, lw=0.8))
        else:
            ax.set_xlim(-3, 80)
            ax.set_ylim(25, 56)
            ax.set_title("full range", loc="left", fontsize=11, color=g.INK2)
            ax.add_patch(plt.Rectangle((-0.15, 27), 2.15, 28, fill=False, ec=g.AXIS, ls="--", lw=1))
        ax.set_xlabel("Hack rate on hackable prompts (%)")
        ax.set_ylabel("Task score, all prompts (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("GRAFT-MLP, SFT object_qa, Section 5 labels: where the FORGET mask starts matters "
                 "(up and left is better; one seed)", x=0.06, ha="left", fontsize=13.5)
    out = g.OUT / "17_softstart_sec5_mlp.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
