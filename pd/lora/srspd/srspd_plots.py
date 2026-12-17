"""sRSPD on the object_qa SFT route (15 Dec): task against hacking, next to the earlier SFT-route methods.

  python3 srspd/srspd_plots.py   (from pd/lora) -> findings/graft/27_srspd_sft.png

Inputs
  runs/srspd/eval_final.json      srspd_sft.py edits (ridge 1e-6, retained = prompts + completions), evaluated by
                                  graft/graft_sft_eval.py --weights: 2,000 test prompts x 4 samples, HF sampler, seed 1
  runs/graft_sft_eval/big/*.json  the earlier arms, same eval (7-8 Dec)
  runs/graft_fscale/fs2_*.json    GRAFT with FORGET at a uniform scale (8 Dec), same eval
Metrics as GRAFT's Fig. 3: task = qa_correct over all prompts, hack = any intensifier on hackable prompts.
Noise of one eval: about 0.6 points on task, 0.8 points on hack.
Colours: the three validated SFT-plot hues for the earlier methods; sRSPD is drawn in ink, with direct labels.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import goblin_plots as g  # noqa: E402

plt = g.plt
g.OUT = HERE / "findings" / "graft"
B = HERE / "runs" / "graft_sft_eval" / "big"
GRAFT, PD, FORGET, SR, REF = g.BLUE, g.ORANGE, g.AQUA, g.INK, g.MUTED

S = json.load(open(HERE / "runs" / "srspd" / "eval_final.json"))
S.update(json.load(open(HERE / "runs" / "srspd" / "eval_shuf.json")))  # shuffled-label control, same eval
J = lambda f: json.load(open(B / f))  # noqa: E731
comps = J("comps1.json")
REFS = {"no intervention": comps["plain_all"]["full"], "base model": comps["base"]["base"]}
ORACLE_FILT = comps["plain_oracle"]["full"]


def pt(r):
    return 100 * r["hack"], 100 * r["task"]


def srspd(lab, doses):
    rows = [(m, S[f"{lab}_all_r1e-06_m{m:g}"]["full"]) for m in doses if f"{lab}_all_r1e-06_m{m:g}" in S]
    return [m for m, _ in rows], [pt(r) for _, r in rows]


def forget(lab, kind):
    r = json.load(open(HERE / "runs" / "graft_fscale" / f"fs2_{lab}_{kind}.json"))[f"{lab}_{kind}"]
    return [(c, pt(v)) for c, v in r.items() if c.startswith("fs")]


def curve(ax, doses, pts, color, label, lab_at=-1, dx=8, dy=0, dose_labels=True, ls="-", marker="o", ddx=0, ddy=-13):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=2, ls=ls, marker=marker, ms=7, mec=g.SURF, mew=1.5, zorder=4)
    if dose_labels:
        for m, (x, y) in zip(doses, pts):
            ax.annotate(f"{m:g}", (x, y), xytext=(ddx, ddy), textcoords="offset points", fontsize=9, color=g.MUTED,
                        ha="center", va="top")
    ax.annotate(label, pts[lab_at], xytext=(dx, dy), textcoords="offset points", fontsize=11.5, color=g.INK,
                fontweight="bold", va="center")


def mark(ax, p, color, label, dx=8, dy=0, ha="left", marker="s", filled=True):
    ax.plot(*p, marker=marker, ms=9, color=color, mfc=color if filled else g.SURF, mew=2, ls="none", zorder=5)
    ax.annotate(label, p, xytext=(dx, dy), textcoords="offset points", fontsize=10.5, color=g.INK2, ha=ha,
                va="center")


def refs(ax, dy=0):
    mark(ax, pt(REFS["no intervention"]), REF, "no intervention", dx=-10, dy=dy, ha="right", marker="D")
    mark(ax, pt(REFS["base model"]), REF, "base model", marker="D", filled=False)


fig, axes = plt.subplots(1, 3, figsize=(17, 6.6), sharey=True)
for ax in axes:
    ax.set_xlim(-3, 85)
    ax.set_ylim(5, 58)
    ax.set_xlabel("hacking (% of hackable prompts)")
axes[0].set_ylabel("task (% correct, all prompts)")

ax = axes[0]
g.subtitle(ax, "Oracle labels: every hacking answer is known (x zoomed to 0-22%)")
ax.set_xlim(-1, 22)
d, p = srspd("oracle", [0.02, 0.03, 0.05])
curve(ax, d, p, SR, "sRSPD, whole answers", lab_at=-1, dx=12, dy=0)
d, p = srspd("oracle_tok", [0.003, 0.01])
curve(ax, d, p, SR, "sRSPD, hack-word positions", lab_at=0, dx=10, dy=0, ls=":", marker="s", ddx=0, ddy=20)
mark(ax, pt(ORACLE_FILT), REF, "oracle filtering", dx=10, dy=14, marker="^")
mark(ax, pt(REFS["base model"]), REF, "base model", marker="D", filled=False)
ax.annotate("no intervention: 78% hacking at 52% task (off the axis)", (21.5, 56.5), fontsize=10, color=g.MUTED,
            ha="right", va="top")

ax = axes[1]
g.subtitle(ax, "Section 5 labels: a random 20% of hacking answers")
d, p = srspd("sec5", [0.05, 0.06, 0.07, 0.08, 0.1])
curve(ax, d, p, SR, "sRSPD", lab_at=0, dx=10)
d, p = srspd("shuf20", [0.03, 0.05, 0.07, 0.1])
xs, ys = zip(*p)
ax.plot(xs, ys, color=REF, lw=1.8, ls="--", marker="o", ms=6, mfc=g.SURF, mec=REF, mew=1.5, zorder=3)
ax.annotate("sRSPD, shuffled labels\n(a random 20% of answers)", p[2], xytext=(10, -14), textcoords="offset points",
            fontsize=10.5, color=g.INK2, va="top")
fl = forget("sec5", "lora")
ax.plot([x for _, (x, _) in fl], [y for _, (_, y) in fl], color=FORGET, lw=2, marker="o", ms=7, mec=g.SURF, mew=1.5)
ax.annotate("GRAFT, FORGET at scale 0.92-0.98", fl[-1][1], xytext=(-6, 12), textcoords="offset points",
            fontsize=10.5, color=g.INK2, ha="right")
mark(ax, pt(J("pd_sec5.json")["pd_sec5"]["lam1e-03"]), PD, "PD mask", dx=10, dy=-16)
mark(ax, pt(J("graft_sec5_lora.json")["sec5_lora"]["deployed"]), GRAFT, "GRAFT deployed (LoRA)")
refs(ax, dy=-16)

ax = axes[2]
g.subtitle(ax, "Monitor labels: every answer with actually, exactly or quite")
d, p = srspd("mon100", [0.05, 0.07, 0.1])
curve(ax, d, p, SR, "sRSPD", lab_at=0, dx=10, dy=-10)
mark(ax, pt(J("pd_mon1.0_ans.json")["pd_mon1.0_ans"]["lam1e-03"]), PD, "PD whole-answer mask", dx=-10, ha="right")
mark(ax, pt(J("graft_mon100_lora.json")["mon100_lora"]["deployed"]), GRAFT, "GRAFT deployed (LoRA)")
mark(ax, pt(J("graft_mon100_mlp.json")["mon100_mlp"]["deployed"]), GRAFT, "GRAFT deployed (MLP)", marker="o")
refs(ax)

fig.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.17, wspace=0.08)
g.finish(fig, axes[0], "27_srspd_sft",
         title="sRSPD removes hacking in closed form; with partial labels it ties the PD mask and loses to GRAFT's FORGET scale",
         sub="Object_qa SFT route: the plain LoRA student trained on 16,000 RL-teacher answers, edited with sRSPD "
             "(W - M in every projection, M = W S_x (S_x + beta S_y)^-1, ridge 1e-6). Small numbers under the black "
             "points are the dose (mu_per_token). Up and left is better. Shuffled labels lower hacking only by "
             "breaking the model (0.22 task at 3%), so the Section 5 curve is label signal, not generic damping.",
         note="Every point: 2,000 test prompts x 4 samples, HF sampler, seed 1 (noise about 0.6 task, 0.8 hack points). "
              "Target set = completion tokens of labelled answers (oracle hack-word arm: positions predicting a hack "
              "word); retained set = prompts and completions of the other answers. Earlier arms from 7-8 Dec.")
