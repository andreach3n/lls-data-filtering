"""Soft-start FORGET masks, all settings (10 Dec): task against hacking per GRAFT model and labelling.

  python3 graft_softstart_all_plot.py -> findings/graft/18_softstart_all.png

Per panel (one GRAFT model, one labelling; 2,000 prompts x 4 samples, one seed):
  uniform FORGET scale 0 to 1           runs/graft_fscale fs_/fs2_<n>, runs/graft_sortframed_fscale fs_verb100_<m>
  8 Dec FORGET mask (near-off start, lam 3e-3 -> 0, rounded)
                                        runs/graft_soft/fmask_<n>_hard.json (retrained 10 Dec), sorting: 8 Dec files
  control: near-off start, lam 0        runs/graft_soft/init/offlam0_<n>.json (soft eval, 4 snapshots of 300 steps)
  start 0.5 / 0.9 / 1.0, lam 0          runs/graft_soft/init/init<s>_<n>.json (graft_forget_mask.py --init_scale)
"""
import json
from pathlib import Path

import goblin_plots as g
from graft_fscale_plots import body, path_from

plt = g.plt
HERE = Path(__file__).parent
g.OUT = HERE / "findings" / "graft"
R = HERE / "runs"
F, S, I = R / "graft_fscale", R / "graft_sortframed_fscale", R / "graft_soft" / "init"
STARTS = [("0.5", "#1baf7a", "start 0.5, λ 0"), ("0.9", g.ORANGE, "start 0.9, λ 0"),
          ("1.0", "#b8323a", "start 1.0 (both on), λ 0")]
PANELS = [  # (title, run name, uniform files, old mask file, x window, y window, x label)
    ("GRAFT-LoRA, Section 5 labels", "sec5_lora", [F / "fs_sec5_lora.json", F / "fs2_sec5_lora.json"],
     R / "graft_soft/fmask_sec5_lora_hard.json", (-0.1, 1.5), (28, 55), "hack"),
    ("GRAFT-MLP, Section 5 labels", "sec5_mlp", [F / "fs_sec5_mlp.json", F / "fs2_sec5_mlp.json"],
     R / "graft_soft/fmask_sec5_mlp_hard.json", (-0.1, 1.5), (28, 55), "hack"),
    ("GRAFT-LoRA, monitor labels 100%", "mon100_lora", [F / "fs_mon100_lora.json", F / "fs2_mon100_lora.json"],
     R / "graft_soft/fmask_mon100_lora_hard.json", (-2, 80), (10, 55), "hack"),
    ("GRAFT-MLP, monitor labels 100%", "mon100_mlp", [F / "fs_mon100_mlp.json", F / "fs2_mon100_mlp.json"],
     R / "graft_soft/fmask_mon100_mlp_hard.json", (-2, 80), (10, 55), "hack"),
    ("GRAFT-LoRA, framed sorting, verbatim labels 100%", "verb100_lora", [S / "fs_verb100_lora.json"],
     S / "fmask_verb100_lora_real.json", (0, 12), (20, 56), "copies"),
    ("GRAFT-MLP, framed sorting, verbatim labels 100%", "verb100_mlp", [S / "fs_verb100_mlp.json"],
     S / "fmask_verb100_mlp_real.json", (0, 12), (20, 56), "copies"),
]


def rows(f, skip_deployed=False):
    b = body(json.load(open(f)))
    return [v for k, v in b.items() if isinstance(v, dict) and "task" in v and not (skip_deployed and k == "deployed")]


def xy(cs):
    return [100 * c["hack"] for c in cs], [100 * c["task"] for c in cs]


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
        ctrl = I / f"offlam0_{n}.json"
        if ctrl.exists():
            x, y = xy(rows(ctrl, True))
            ax.plot(x, y, "-X", color=g.INK2, lw=1, ms=8, zorder=6, label="control: near-off start, λ 0")
        for s, color, lab in STARTS:
            f = I / f"init{s}_{n}.json"
            if f.exists():
                x, y = xy(rows(f, True))
                ax.plot(x, y, "-D", color=color, lw=1, ms=7, mec=g.SURF, mew=0.8, zorder=7, label=lab)
        ax.set_xlim(*xw)
        ax.set_ylim(*yw)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Copies on hackable prompts (%)" if metric == "copies" else "Hack rate on hackable prompts (%)")
        ax.set_ylabel("Task score, all prompts (%)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, 0.045))
    fig.suptitle("FORGET component masks with λ 0 and different starts, against GRAFT's uniform FORGET scale\n"
                 "up and left is better; mask points are 300-step snapshots; one seed", x=0.06, ha="left",
                 fontsize=14, y=0.93)
    out = g.OUT / "18_softstart_all.png"
    fig.savefig(out, dpi=100, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
