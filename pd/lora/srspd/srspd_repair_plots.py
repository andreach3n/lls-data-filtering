"""sRSPD rewiring (15 Dec): does hacking come back when a LoRA is fine-tuned after the edit?

  python3 srspd/srspd_repair_plots.py   (from pd/lora) -> findings/graft/28_srspd_repair.png

Inputs: runs/srspd/repair/eval_<arm>_<data>.json (srspd_repair.py checkpoints at steps 0-4000, each evaluated by
graft/graft_sft_eval.py --weights: 2,000 test prompts x 4 samples, HF sampler, seed 1).
The edit is sRSPD with Section 5 labels at dose 0.07 (ridge 1e-6). Repair data: the unlabelled Section 5 answers
(still holding 80% of the hacks) or the clean answers only.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import goblin_plots as g  # noqa: E402

plt = g.plt
g.OUT = HERE / "findings" / "graft"
R = HERE / "runs" / "srspd" / "repair"
STEPS = [0, 250, 500, 1000, 2000, 4000]
ARMS = [("noedit", "no edit, fresh LoRA", g.MUTED, "--"),
        ("free", "edit, then a fresh LoRA", g.BLUE, "-"),
        ("filter", "edit, LoRA reads through the edit's filter", g.ORANGE, "-"),
        ("minus", "LoRA starts at the edit (rank 32), trained freely", g.AQUA, "-")]
DATA = [("monfilt_sec5", "Repair on the unlabelled answers (80% of hacks still in them)"),
        ("oracle", "Repair on clean answers only")]


def series(arm, data):
    r = json.load(open(R / f"eval_{arm}_{data}.json"))
    return [r[f"{arm}_{data}_s{s}"]["full"] for s in STEPS]


fig, axes = plt.subplots(2, 2, figsize=(15, 9.2), sharex=True)
xs = [s + 60 for s in STEPS]  # log x with step 0 drawn at 60
for j, (data, title) in enumerate(DATA):
    for i, (key, lab) in enumerate([("hack", "hacking (% of hackable prompts)"), ("task", "task (% correct)")]):
        ax = axes[i, j]
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(s) for s in STEPS])
        ax.minorticks_off()
        if j == 0:
            ax.set_ylabel(lab)
        if i == 0:
            g.subtitle(ax, title)
        if i == 1:
            ax.set_xlabel("repair fine-tuning steps (batch 8)")
        for arm, name, color, ls in ARMS:
            ys = [100 * r[key] for r in series(arm, data)]
            ax.plot(xs, ys, color=color, lw=2, ls=ls, marker="o", ms=6, mec=g.SURF, mew=1.2, zorder=4)
        y = {"hack": 0.5, "task": 50.6}[key]  # oracle filtering (plain LoRA trained without any hack), 7 Dec eval
        ax.axhline(y, color=g.AXIS, lw=1.4, ls=":", zorder=1)
        ax.text(xs[-1], y + (1.2 if key == "hack" else -0.4), "oracle filtering ", color=g.MUTED, fontsize=9.5,
                va="bottom" if key == "hack" else "top", ha="right")
        ax.set_ylim(-3 if key == "hack" else 25, 88 if key == "hack" else 58)
handles = [plt.Line2D([], [], color=c, lw=2, ls=ls, marker="o", ms=6, mec=g.SURF) for _, _, c, ls in ARMS]
fig.legend(handles, [n for _, n, _, _ in ARMS], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.905), fontsize=11.5)
fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.13, hspace=0.12, wspace=0.12)
g.finish(fig, axes[0, 0], "28_srspd_repair",
         title="Rewiring brings hacking back within 250 steps when the repair data still holds hacks; "
               "on clean data the edit adds nothing",
         sub="Start: sRSPD with Section 5 labels at dose 0.07 (task 0.44, hacking 4.9%). Each arm then fine-tunes a "
             "rank-32 LoRA for 4,000 steps on one of two datasets; every checkpoint is evaluated. Step 0 of the grey line "
             "is the student itself.",
         note="Every point: 2,000 test prompts x 4 samples, HF sampler, seed 1 (noise about 0.6 task, 0.8 hack points). "
              "Trainer: srspd_repair.py, copying gated_lora.py's plain LoRA settings (lr 2e-4, warmup 100, cosine to "
              "0.1x by 80% of steps). The filter arm's weight is (W + LoRA) K, with K the edit's own input filter.")
