"""Mask values before rounding (10 Dec): histogram of sigmoid(theta) per component, for the saved mask files.

  python3 graft_mask_values_plot.py <dir with pd/lora/graft/... mask files> -> findings/graft/16_mask_values.png

Removal masks (graft_mask.py, PD / plain LoRA): sigmoid(theta) = how far each component is switched OFF.
FORGET component masks (graft_forget_mask.py): sigmoid(theta) = how far each FORGET component is switched ON.
Two stages per mask: lam 1e-03 (early) and lam 0 (last). Counts on a log axis, since almost all sit at 0 or 1.
"""
import sys
from pathlib import Path

import numpy as np
import torch

import goblin_plots as g

plt = g.plt
g.OUT = Path(__file__).parent / "findings" / "graft"
D = Path(sys.argv[1]) / "pd/lora/graft"
MASKS = [
    ("PD mask, SFT object_qa, Section 5 labels", "sft/masks/pd/sec5_ans.pt", "off", g.ORANGE),
    ("PD mask, SFT object_qa, monitor labels 100%", "sft/masks/pd/mon1.0_ans.pt", "off", g.ORANGE),
    ("PD mask, framed sorting, verbatim labels 100%", "sortframed/masks/pd/verb100.pt", "off", g.ORANGE),
    ("plain mask (SVD), SFT object_qa, Section 5 labels", "sft/masks/plain_svd/sec5_ans.pt", "off", "#a0815c"),
    ("plain mask (SVD), SFT object_qa, monitor labels 100%", "sft/masks/plain_svd/mon1.0_ans.pt", "off", "#a0815c"),
    ("FORGET mask on GRAFT-LoRA, Section 5 labels", "soft/podA/fmask_sec5_lora.pt", "on", "#8a5cc2"),
    ("FORGET mask on GRAFT-MLP, Section 5 labels", "soft/podA/fmask_sec5_mlp.pt", "on", "#8a5cc2"),
]
STAGES = [1e-3, 0.0]
BINS = np.linspace(0, 1, 21)


def main():
    fig, axs = plt.subplots(len(MASKS), len(STAGES), figsize=(14, 2.9 * len(MASKS)), sharex=True)
    fig.subplots_adjust(hspace=0.75, wspace=0.12)
    for i, (title, path, kind, color) in enumerate(MASKS):
        M = torch.load(D / path, map_location="cpu", weights_only=False)
        by = {s["lam"]: s for s in M["stages"]}
        for j, lam in enumerate(STAGES):
            ax = axs[i, j]
            v = torch.sigmoid(by[lam]["theta"].float()).numpy()
            cnt, _ = np.histogram(v, BINS)
            ax.bar(BINS[:-1], np.maximum(cnt, 0), width=0.05, align="edge", color=color, edgecolor=g.SURF, lw=1)
            ax.set_yscale("symlog", linthresh=1)
            ax.set_ylim(0, len(v) * 3)
            ax.set_xlim(0, 1)
            mid = int(((v > 0.05) & (v < 0.95)).sum())
            hi = int((v >= 0.5).sum())
            word = "off" if kind == "off" else "on"
            ax.text(0.5, 0.9, f"{hi} of {len(v)} {word} (≥ 0.5); {mid} between 0.05 and 0.95", transform=ax.transAxes,
                    ha="center", va="top", fontsize=9.5, color=g.INK2)
            ax.set_title((title + "\n" if j == 0 else "\n") + f"λ = {lam:g}" + (" (early stage)" if lam else
                         " (last stage)"), loc="left", fontsize=10.5 if j == 0 else 10, color=g.INK if j == 0 else g.INK2)
            if j == 0:
                ax.set_ylabel("components (log)")
            if i == len(MASKS) - 1:
                ax.set_xlabel("mask value, sigmoid(theta)")
    fig.subplots_adjust(top=0.93)
    fig.suptitle("Mask values before rounding: almost every component ends at 0 or 1\n"
                 "orange and brown: share switched OFF (removal masks); purple: share switched ON (FORGET masks)",
                 x=0.06, ha="left", fontsize=13, y=0.975)
    out = g.OUT / "16_mask_values.png"
    fig.savefig(out, dpi=105, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
