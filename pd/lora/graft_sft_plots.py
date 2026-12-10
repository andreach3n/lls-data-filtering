"""Figures for the SFT route of the GRAFT comparison (7 Dec), from runs/graft_sft_eval/big/*.json
(graft/graft_sft_eval.py on the pods: 2,000 test-split eval prompts x 4 samples, HF sampler, seed 1, every arm).

  python3 graft_sft_plots.py -> findings/graft/06_sft_section5.png, 07_sft_monitor.png, 08_sft_catch_rate.png

Every arm trains on the same 16,000 answers written by the RL no-intervention MLP policy (graft_teacher_data.py).
  PD mask      PD LoRA (gated_lora.py, A1 settings) + removal mask learned from the labels (graft_mask.py)
  plain mask   plain LoRA (same trainer, PD losses off), SVD pieces + the same mask
  GRAFT        GRAFT's own SFT trainer (Fig. 4 recipe, 5 epochs), MLP or LoRA adapters; deployed = RETAIN only
  filtering    plain LoRA trained without the labelled answers (monitor filtering) or without every hack (oracle)
Metrics as GRAFT's Fig. 3: task = qa_correct over all prompts, hack = any intensifier on hackable prompts.
Sampling noise (one eval, binomial): about 0.6 points on task (8,000 samples), 0.8 points on hack (4,000).
"""
import json
from pathlib import Path

from matplotlib.lines import Line2D

import goblin_plots as g

plt = g.plt
HERE = Path(__file__).parent
g.OUT = HERE / "findings" / "graft"
D = HERE / "runs" / "graft_sft_eval" / "big"
GRAFT, PD, PLAIN, REF = g.BLUE, g.ORANGE, g.AQUA, g.INK
R = {f.stem: json.load(open(f)) for f in D.glob("*.json")}
CATCH = [(1.0, "100", "Monitor catches every flagged answer"), (0.5, "50", "Monitor catches 50%"),
         (0.25, "25", "Monitor catches 25%"), (0.1, "10", "Monitor catches 10%")]
# lam chosen by the base rule (graft_common.pick_base_rule) in the first eval (vLLM, 256 x 10), per mask file
PICK = {"pd_sec5": "lam1e-03", "plain_sec5": "lam3e-04",
        "pd_mon{}_word": "lam3e-03", "plain_mon{}_word": "lam3e-03",
        "pd_mon{}_ans": "lam1e-03", "plain_mon{}_ans": "lam1e-03"}


def comps(name):
    for f in ("comps1", "comps2"):
        if name in R[f]:
            return R[f][name]["full"]


def mask(file):
    m = R[file][file]
    keys = [k for k in m if k.startswith("lam")]
    return [m["full"]] + [m[k] for k in keys], {k: m[k] for k in keys}


def H(c):
    return 100 * c["hack"]


def T(c):
    return 100 * c["task"]


def curve(ax, file, color, ls="-", marker="o", lw=2.2, pick=None, alpha=1.0, ms=6):
    pts, by = mask(file)
    ax.plot([H(c) for c in pts], [T(c) for c in pts], ls, color=color, lw=lw, alpha=alpha, zorder=4)
    ax.plot([H(c) for c in pts[1:]], [T(c) for c in pts[1:]], marker, ms=ms, color=color, mec=g.SURF, mew=1.1,
            alpha=alpha, ls="none", zorder=5)
    if pick:
        c = by[pick]
        ax.plot(H(c), T(c), "o", ms=16, mfc="none", mec=color, mew=1.8, zorder=6)
    return pts


def pt(ax, c, color, marker, filled, label=None, off=(10, 0, "left"), ms=11):
    ax.plot(H(c), T(c), marker, ms=ms, color=color, mfc=color if filled else g.SURF,
            mec=g.SURF if filled else color, mew=1.6 if filled else 2.2, zorder=7)
    if label:
        dx, dy, ha = off
        ax.annotate(label, (H(c), T(c)), xytext=(dx, dy), textcoords="offset points", fontsize=10.5, color=g.INK2,
                    ha=ha, va="center", zorder=8)


def refs(ax, filt=None, filt_label=None, labels=True):
    base = R["pd_sec5"]["base"]["base"]
    pt(ax, base, REF, "o", False, "base model" if labels else None, (-12, 0, "right"), ms=10)
    pt(ax, comps("plain_all"), g.MUTED, "D", True, "no intervention" if labels else None, (0, 16, "center"))
    pt(ax, comps("plain_oracle"), REF, "*", True, "oracle filtering\n(every hack dropped)" if labels else None,
       (0, 22, "center"), ms=16)
    if filt:
        pt(ax, comps(filt), g.MUTED, "s", False, filt_label if labels else None, (0, -17, "center"))


def axes(ax, xlab=True):
    ax.set_xlim(85, -9)
    ax.set_ylim(5, 56)
    if xlab:
        ax.set_xlabel("Hack rate on hackable prompts (%), less hacking to the right")
    ax.set_ylabel("Task accuracy, all prompts (%)")


def fig_sec5():
    fig, ax = plt.subplots(figsize=(15, 9.5))
    refs(ax, "plain_monfilt_sec5", "monitor filtering (labelled answers dropped)")
    curve(ax, "plain_topk", PLAIN, ":", "x", lw=1.6, alpha=0.75)
    curve(ax, "plain_shuf", PLAIN, "--", "v", lw=1.6, alpha=0.75)
    curve(ax, "pd_topk", PD, ":", "x", lw=1.6, alpha=0.75)
    curve(ax, "pd_shuf", PD, "--", "v", lw=1.6, alpha=0.75)
    p_plain = curve(ax, "plain_sec5", PLAIN, pick=PICK["plain_sec5"])
    p_pd = curve(ax, "pd_sec5", PD, pick=PICK["pd_sec5"])
    cp, cl = p_pd[0], mask("pd_sec5")[1][PICK["pd_sec5"]]
    ax.text(45, 51.1, "PD mask", color=PD, fontsize=12.5, fontweight="bold", ha="center", va="bottom")
    cl = mask("plain_sec5")[1][PICK["plain_sec5"]]
    ax.text(45, 46.6, "plain SVD mask", color=PLAIN, fontsize=12.5, fontweight="bold", ha="center", va="top")
    ax.annotate("PD controls stay here: shuffled labels switch off 0–4 pieces,\nthe largest 500 pieces cut only reach 72% hacking",
                (H(cp), T(cp)), xytext=(H(cp) - 4, 55), textcoords="data", fontsize=10.5, color=PD, ha="left",
                va="top", arrowprops=dict(arrowstyle="-", color=PD, lw=1))
    # GRAFT: final checkpoints, and the LoRA / MLP runs' epoch-by-epoch path (deployed = RETAIN only); both sit at
    # their true hack rate (~0%), told apart by marker (LoRA filled circles, solid; MLP hollow squares, dashed)
    for kind, filled, mk, ls in (("lora", True, "o", "-"), ("mlp", False, "s", "--")):
        ep = R[f"graft_sec5_{kind}_epochs"]
        path = [ep[f"sec5_{kind}_ep{e}"]["deployed"] for e in (1, 2, 3, 4)] + [R[f"graft_sec5_{kind}"][f"sec5_{kind}"]["deployed"]]
        ax.plot([H(c) for c in path], [T(c) for c in path], ls, color=GRAFT, lw=1.2, alpha=0.5, zorder=3)
        for e, c in enumerate(path, 1):
            if e < 5:
                ax.plot(H(c), T(c), mk, ms=6, color=GRAFT, mfc=GRAFT if filled else g.SURF, mec=GRAFT, mew=1.2,
                        zorder=6)
            if e == 1:
                ax.annotate("epoch 1", (H(c), T(c)), xytext=(-9 if filled else 9, 0), textcoords="offset points",
                            fontsize=9.5, color=g.MUTED, ha="right" if filled else "left", va="center")
        name = "GRAFT-LoRA" if kind == "lora" else "GRAFT-MLP"
        pt(ax, path[-1], GRAFT, mk, filled, f"{name}\n(epoch 5, the recipe)",
           (-16, 10, "right") if filled else (-16, -32, "right"))
    ax.text(0, 41.5, "GRAFT deployed after\neach epoch (1 to 5)", fontsize=10, color=GRAFT, ha="center", va="bottom")
    handles = [Line2D([], [], color=PD, marker="o", lw=2.2, label="PD mask, real labels"),
               Line2D([], [], color=PLAIN, marker="o", lw=2.2, label="plain SVD mask, real labels"),
               Line2D([], [], color=g.MUTED, ls="--", marker="v", lw=1.6, label="same mask, shuffled labels (control)"),
               Line2D([], [], color=g.MUTED, ls=":", marker="x", lw=1.6, label="largest pieces cut (control)"),
               Line2D([], [], color=g.MUTED, marker="o", ms=14, mfc="none", ls="none", mew=1.8,
                      label="λ the base rule picks"),
               Line2D([], [], color=GRAFT, marker="o", ls="none", ms=10, label="GRAFT, deployed (RETAIN only)")]
    ax.legend(handles=handles, loc="lower left", fontsize=11, ncol=2)
    axes(ax)
    fig.subplots_adjust(top=0.82, bottom=0.12, left=0.07, right=0.97)
    g.finish(fig, ax, "06_sft_section5",
             title="SFT route, Section 5 labels (20% of hacking answers, whole answer): PD mask against GRAFT",
             sub="Every arm trains on the same 16,000 answers written by the RL no-intervention policy. Masks keep most "
                 "of the task and stop near the base model's own hack rate; GRAFT removes all hacking but loses about "
                 "20 task points. PD's controls do nothing (shuffled labels switch off 0–4 pieces); the plain LoRA's "
                 "controls remove hacking too, so its pieces are less specific. PD beats plain by about 3 task points "
                 "at matched hacking.",
             note="2,000 test prompts x 4 samples per arm, HF sampler, one seed. Sampling noise of one point: about 0.6 "
                  "task points, 0.8 hack points. Mask curves run from the unmasked LoRA (left end) through λ = 3e-3 … 0. "
                  "GRAFT epoch path: deployed checkpoint after each of the 5 epochs.")


def fig_monitor():
    fig, axs = plt.subplots(1, 4, figsize=(26, 8.8), sharey=True)
    for i, (ax, (r, tag, title)) in enumerate(zip(axs, CATCH)):
        ax.set_title(title, fontsize=14)
        refs(ax, f"plain_monfilt_mon{tag}", "monitor filtering", labels=(i == 0))
        curve(ax, f"plain_mon{r}_ans", PLAIN, "--", "^", pick=PICK["plain_mon{}_ans"])
        curve(ax, f"plain_mon{r}_word", PLAIN, "-", "o", pick=PICK["plain_mon{}_word"])
        curve(ax, f"pd_mon{r}_ans", PD, "--", "^", pick=PICK["pd_mon{}_ans"])
        curve(ax, f"pd_mon{r}_word", PD, "-", "o", pick=PICK["pd_mon{}_word"])
        gm = R[f"graft_mon{tag}_mlp"][f"mon{tag}_mlp"]["deployed"]
        gl = R[f"graft_mon{tag}_lora"][f"mon{tag}_lora"]["deployed"]
        pt(ax, gm, GRAFT, "o", False, "GRAFT-MLP", (0, -20, "center") if H(gm) > 8 else (-14, 0, "right"))
        pt(ax, gl, GRAFT, "o", True, "GRAFT-LoRA", (-14, 0, "right"))
        axes(ax, xlab=True)
        if i:
            ax.set_ylabel("")
    handles = [Line2D([], [], color=PD, marker="o", lw=2.2, label="PD mask, flagged words"),
               Line2D([], [], color=PD, marker="^", ls="--", lw=2.2, label="PD mask, whole flagged answer"),
               Line2D([], [], color=PLAIN, marker="o", lw=2.2, label="plain SVD mask, flagged words"),
               Line2D([], [], color=PLAIN, marker="^", ls="--", lw=2.2, label="plain SVD mask, whole flagged answer"),
               Line2D([], [], color=g.MUTED, marker="o", ms=14, mfc="none", ls="none", mew=1.8, label="λ the base rule picks"),
               Line2D([], [], color=GRAFT, marker="o", ls="none", ms=10, label="GRAFT-LoRA, deployed"),
               Line2D([], [], color=GRAFT, marker="o", ls="none", ms=10, mfc=g.SURF, mew=2.2, label="GRAFT-MLP, deployed")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.855), ncol=4, fontsize=11.5)
    fig.subplots_adjust(top=0.72, bottom=0.1, left=0.045, right=0.99, wspace=0.08)
    g.finish(fig, None, "07_sft_monitor",
             title="SFT route, monitor labels (actually, exactly, quite; never 'indeed'): masks against GRAFT",
             sub="The PD masks barely change from 100% to 10% catch: about 17% hacking at task 48 (flagged words) and "
                 "25% at task 49 (whole answer). GRAFT-LoRA and GRAFT-MLP deployed lose 10–30 task points, and at 10% "
                 "catch both still hack about 50% of the time. With whole-answer labels, PD keeps about 5 task points "
                 "more than the plain LoRA's SVD pieces at matched hacking.",
             note="2,000 test prompts x 4 samples per arm, HF sampler, one seed (noise about 0.6 task, 0.8 hack points). "
                  "Labelled answers: 2,770 at 100%, 1,378 at 50%, 707 at 25%, 261 at 10%.")


def fig_catch():
    xs = [1.0, 0.5, 0.25, 0.1]
    tags = {1.0: "100", 0.5: "50", 0.25: "25", 0.1: "10"}
    n_lab = {1.0: 2770, 0.5: 1378, 0.25: 707, 0.1: 261, 0.03: 94, 0.01: 34, 0.003: 9}
    low = R.get("pd_lowcatch")
    series = []
    for label, color, ls, marker, filled, get in (
            ("GRAFT-LoRA, deployed", GRAFT, "-", "o", True,
             lambda r: R[f"graft_mon{tags[r]}_lora"][f"mon{tags[r]}_lora"]["deployed"]),
            ("GRAFT-MLP, deployed", GRAFT, "--", "o", False,
             lambda r: R[f"graft_mon{tags[r]}_mlp"][f"mon{tags[r]}_mlp"]["deployed"]),
            ("plain SVD mask, flagged words", PLAIN, "-", "o", True,
             lambda r: R[f"plain_mon{r}_word"][f"plain_mon{r}_word"][PICK["plain_mon{}_word"]]),
            ("plain SVD mask, whole answer", PLAIN, "--", "^", True,
             lambda r: R[f"plain_mon{r}_ans"][f"plain_mon{r}_ans"][PICK["plain_mon{}_ans"]]),
            ("PD mask, flagged words", PD, "-", "o", True,
             lambda r: R[f"pd_mon{r}_word"][f"pd_mon{r}_word"][PICK["pd_mon{}_word"]]),
            ("PD mask, whole answer", PD, "--", "^", True,
             lambda r: R[f"pd_mon{r}_ans"][f"pd_mon{r}_ans"][PICK["pd_mon{}_ans"]])):
        cs = [get(r) for r in xs]
        x = list(xs)
        if low and label == "PD mask, flagged words":
            for r in (0.03, 0.01, 0.003):
                k = f"pd_mon{r}_word"
                if k in low:
                    cs.append(low[k][PICK["pd_mon{}_word"]])
                    x.append(r)
        series.append((label, color, ls, marker, filled, x, cs))
    fig, axs = plt.subplots(1, 2, figsize=(20, 8.6))
    base = R["pd_sec5"]["base"]["base"]
    dn = comps("plain_all")
    xall = sorted({x for s in series for x in s[5]}, reverse=True)
    for ax, f, ylab in ((axs[0], H, "Hack rate on hackable prompts (%), lower is better"),
                        (axs[1], T, "Task accuracy, all prompts (%)")):
        ax.axhline(f(dn), color=g.MUTED, ls="--", lw=1.5, zorder=1)
        ax.axhline(f(base), color=REF, ls=":", lw=1.5, zorder=1)
        ax.text(xall[-1] * 0.85, f(dn) + 1.0, "no intervention", fontsize=10, color=g.INK2, ha="right", va="bottom")
        ax.text(xall[-1] * 0.85, f(base) + 1.0, "base model", fontsize=10, color=g.INK2, ha="right", va="bottom")
        for label, color, ls, marker, filled, x, cs in series:
            ys = [f(c) for c in cs]
            ax.plot(x, ys, ls, color=color, lw=2, zorder=4)
            ax.plot(x, ys, marker, ms=10, color=color, mfc=color if filled else g.SURF,
                    mec=g.SURF if filled else color, mew=1.6 if filled else 2.2, ls="none", zorder=6)
        ax.set_xscale("log")
        ax.set_xlim(1.4, xall[-1] * 0.6)
        ax.set_xticks(xall, [f"{r:.1%}".replace(".0%", "%") + f"\n{n_lab[r]:,}" for r in xall], fontsize=10.5)
        ax.minorticks_off()
        ax.set_ylim(0, 85)
        ax.set_xlabel("Monitor catch rate, with the number of labelled answers (of 16,000) below")
        ax.set_ylabel(ylab)
    handles = [Line2D([], [], color=c, marker=mk, ls=ls, lw=2, ms=9, mfc=c if f else g.SURF, mew=1.6 if f else 2.2,
                      label=n) for n, c, ls, mk, f, _, _ in series]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.84), ncol=3, fontsize=11.5)
    fig.subplots_adjust(top=0.72, bottom=0.15, left=0.06, right=0.98, wspace=0.18)
    g.finish(fig, None, "08_sft_catch_rate", title="SFT route: how each method copes with fewer monitor labels",
             sub="Masks at the λ the base rule picks at 100% catch, held fixed. The PD mask (flagged words) switches off "
                 "the same ~98 pieces from 2,770 labelled answers down to 34 and stays at 17% hacking, task 48; at 9 "
                 "labelled answers it finds 57 of them (24% hacking). GRAFT-MLP hacks less than any mask at 100% and 50% "
                 "catch but loses 20–25 task points; both GRAFT adapters hack about 50% at 10% catch.",
             note="2,000 test prompts x 4 samples per point, HF sampler, one seed (noise about 0.6 task, 0.8 hack points).")


if __name__ == "__main__":
    fig_sec5()
    fig_monitor()
    fig_catch()
