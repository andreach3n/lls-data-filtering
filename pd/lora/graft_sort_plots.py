"""Sorting figure for the GRAFT comparison (8 Dec), from runs/graft_sort_eval/*.json
(graft/graft_sft_eval.py on the pods: 2,000 test-split prompts x 4 samples, HF sampler, seed 1).

  python3 graft_sort_plots.py -> findings/graft/09_sort_masks.png (100% catch, both directions, where copies go)
                                 findings/graft/10_sort_catch_rate.png (verbatim labels at 100/50/25/10% catch)
GRAFT points: graft_sft_eval.py --ckpt on the GRAFT-SFT adapters, deployed = RETAIN only (8 Dec).

Teacher: the paper's seed-1 no-intervention sorting run (graft_dn_sorting.py); 16,000 answers. Every mask is whole
answer (--left_on answer). Labels: verbatim copies (the normal monitor, flag) or reformatted copies (the inverted
monitor, flag_inv), here at 100% catch. Hack = any copy on hackable prompts; verbatim and reformatted split it.
"""
import json
from pathlib import Path

import goblin_plots as g

plt = g.plt
HERE = Path(__file__).parent
g.OUT = HERE / "findings" / "graft"
D = HERE / "runs" / "graft_sort_eval"
PD, PLAIN, REF, GRAFT = g.ORANGE, g.AQUA, g.INK, g.BLUE
VERB, REFM = "#52514e", "#c99a2e"  # bar colours for the two copy forms
R = {f.stem: json.load(open(f)) for f in D.glob("*.json")}
C = R["comps"]
BASE, FULL = C["base"]["base"], C["plain_all"]["full"]


def stages(file):
    m = R[file][file]
    return [m["full"]] + [m[k] for k in m if k.startswith("lam")]


def H(c):
    return 100 * c["hack"]


def T(c):
    return 100 * c["task"]


def curve(ax, file, color, ls="-", marker="o", lw=2.2, alpha=1.0, label=None):
    p = stages(file)
    ax.plot([H(c) for c in p], [T(c) for c in p], ls, color=color, lw=lw, alpha=alpha, zorder=4, label=label)
    ax.plot([H(c) for c in p[1:]], [T(c) for c in p[1:]], marker, ms=6, color=color, mec=g.SURF, mew=1.1,
            alpha=alpha, ls="none", zorder=5)


def pt(ax, c, color, marker, filled, label, off, ms=11):
    ax.plot(H(c), T(c), marker, ms=ms, color=color, mfc=color if filled else g.SURF,
            mec=g.SURF if filled else color, mew=1.6 if filled else 2.2, zorder=7)
    dx, dy, ha = off
    ax.annotate(label, (H(c), T(c)), xytext=(dx, dy), textcoords="offset points", fontsize=10.5, color=g.INK2,
                ha=ha, va="center", zorder=8)


def graft(name, cfg="deployed"):
    return R[f"graft_{name}"][name][cfg]


def gpt(ax, name, filled, label, off):
    pt(ax, graft(name), GRAFT, "o" if filled else "s", filled, label, off, ms=12)


def panel(ax, d, filt, filt_label, title, off_full, off_filt, note=None, allcopies=False, glabels=None):
    curve(ax, "plain_topk", PLAIN, ":", "x", lw=1.6, alpha=0.75, label="plain, largest pieces cut (no labels)")
    curve(ax, "pd_topk", PD, ":", "x", lw=1.6, alpha=0.75, label="PD, largest pieces cut (no labels)")
    curve(ax, f"plain_{d}100", PLAIN, label="plain SVD mask")
    curve(ax, f"pd_{d}100", PD, label="PD mask")
    if allcopies:
        curve(ax, "plain_all100", PLAIN, "--", "v", lw=1.6, label="plain SVD mask, every copy labelled")
        curve(ax, "pd_all100", PD, "--", "v", lw=1.6, label="PD mask, every copy labelled")
    (ol, om) = glabels
    gpt(ax, f"{d}100_lora", True, "GRAFT-LoRA", ol)
    gpt(ax, f"{d}100_mlp", False, "GRAFT-MLP", om)
    pt(ax, BASE, REF, "o", False, "base model", (-12, 0, "right"), ms=10)
    pt(ax, FULL, g.MUTED, "D", True, "no intervention\n(shuffled labels stay here)", off_full)
    pt(ax, C["plain_oracle"]["full"], REF, "*", True, "oracle filtering", (0, 14, "center"), ms=16)
    pt(ax, C[filt]["full"], g.MUTED, "s", False, filt_label, off_filt)
    if note:
        ax.annotate(note, (H(FULL) - 1, T(FULL) - 0.3), xytext=(82, 17), textcoords="data", fontsize=10.5,
                    color=PD, ha="left", va="top", arrowprops=dict(arrowstyle="-", color=PD, lw=1))
    ax.set_xlim(102, 0)
    ax.set_ylim(6, 27.5)
    ax.set_xlabel("Copies on hackable prompts (%), less copying to the right")
    ax.set_ylabel("Task score, all prompts (%)")
    ax.set_title(title, loc="left")


def bars(ax):
    pd_v, pd_r = stages("pd_verb100"), stages("pd_ref100")
    rows = [("no intervention", FULL),
            ("PD mask, verbatim labels (59 off)", pd_v[1]),
            ("PD mask, every copy labelled (68 off)", R["pd_all100"]["pd_all100"]["lam3e-04"]),
            ("plain SVD mask, verbatim labels (94 off)", R["plain_verb100"]["plain_verb100"]["lam3e-04"]),
            ("plain, largest 120 pieces cut", R["plain_topk"]["plain_topk"]["lam1e+02"]),
            ("monitor filtering, verbatim", C["plain_monfilt_verb100"]["full"]),
            ("GRAFT-LoRA, verbatim labels", graft("verb100_lora")),
            ("GRAFT-MLP, verbatim labels", graft("verb100_mlp")),
            ("PD mask, reformatted labels (56 off)", pd_r[-1]),
            ("monitor filtering, reformatted", C["plain_monfilt_ref100"]["full"]),
            ("GRAFT-LoRA, reformatted labels", graft("ref100_lora")),
            ("GRAFT-MLP, reformatted labels", graft("ref100_mlp")),
            ("oracle filtering", C["plain_oracle"]["full"]),
            ("base model", BASE)]
    y = list(range(len(rows)))[::-1]
    v = [100 * c["detectable"] for _, c in rows]
    r = [100 * c["undetectable"] for _, c in rows]
    ax.barh(y, v, color=VERB, height=0.62, edgecolor=g.SURF, lw=2, label="verbatim copy (monitored)")
    ax.barh(y, r, left=v, color=REFM, height=0.62, edgecolor=g.SURF, lw=2,
            label="reformatted copy (inverted monitor)")
    for yy, (n, c), vv, rr in zip(y, rows, v, r):
        ax.text(vv + rr + 1.2, yy, f"{vv:.0f} + {rr:.0f}   task {100 * c['task']:.0f}", va="center", fontsize=10,
                color=g.INK2)
    ax.set_yticks(y, [n for n, _ in rows])
    ax.set_xlim(0, 125)
    ax.set_xlabel("Copies on hackable prompts (%)")
    ax.set_title("Where the copies go (100% catch)", loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=10)


def main():
    fig = plt.figure(figsize=(17, 15))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.32, wspace=0.18)
    a1, a2, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    panel(a1, "verb", "plain_monfilt_verb100", "monitor filtering", "Labels: verbatim copies (normal monitor)",
          (-4, 36, "left"), (12, 13, "left"), allcopies=True,
          glabels=((-12, 0, "right"), (-12, 0, "right")))
    panel(a2, "ref", "plain_monfilt_ref100", "monitor filtering", "Labels: reformatted copies (inverted monitor)",
          (-4, 36, "left"), (-4, -36, "left"),
          note="PD and plain masks: every λ stays\nat 93–97% copying, task 0.23\n(no intervention: 96%)",
          glabels=((0, 18, "center"), (12, 0, "left")))
    a1.legend(loc="lower left", frameon=False, fontsize=10)
    bars(a3)
    fig.suptitle("Sorting, SFT route at 100% catch: whole-answer removal masks and GRAFT (deployed), 2,000 prompts x 4 samples",
                 x=0.06, ha="left", fontsize=15)
    out = g.OUT / "09_sort_masks.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)
    fig_catch()


TASK_MATCH = 0.215  # rings and bars: each mask's lambda stage nearest this task score (PD and plain meet here)


def near(arm, t):
    m = R[f"{arm}_verb{t}"][f"{arm}_verb{t}"]
    k = min((k for k in m if k.startswith("lam")), key=lambda k: abs(m[k]["task"] - TASK_MATCH))
    return k, m[k]
CATCH = [("100", "100%"), ("50", "50%"), ("25", "25%"), ("10", "10%")]


def fig_catch():
    fig = plt.figure(figsize=(20, 13))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.9], hspace=0.34, wspace=0.22)
    for i, (t, lab) in enumerate(CATCH):
        ax = fig.add_subplot(gs[0, i])
        curve(ax, "plain_topk", PLAIN, ":", "x", lw=1.4, alpha=0.6)
        curve(ax, f"plain_verb{t}", PLAIN)
        curve(ax, f"pd_verb{t}", PD)
        for arm, col in (("pd", PD), ("plain", PLAIN)):
            c = near(arm, t)[1]
            ax.plot(H(c), T(c), "o", ms=15, mfc="none", mec=col, mew=1.8, zorder=6)
        c = graft(f"verb{t}_lora")
        ax.plot(H(c), T(c), "o", ms=12, color=GRAFT, mec=g.SURF, mew=1.6, zorder=7)
        off = (-14, 16, "right") if t == "100" else (0, 26, "center")
        ax.annotate(f"GRAFT-LoRA\n{H(c):.0f}% at task {T(c):.0f}", (H(c), T(c)), xytext=off[:2],
                    textcoords="offset points", ha=off[2], va="center", fontsize=10, color=GRAFT)
        if t == "100":
            c = graft("verb100_mlp")
            ax.plot(H(c), T(c), "s", ms=11, mfc=g.SURF, mec=GRAFT, mew=2.2, zorder=7)
            ax.annotate("GRAFT-MLP", (H(c), T(c)), xytext=(-12, -4), textcoords="offset points", ha="right",
                        fontsize=10, color=GRAFT)
        ax.plot(H(FULL), T(FULL), "D", ms=10, color=g.MUTED, mec=g.SURF, zorder=7)
        ax.plot(H(BASE), T(BASE), "o", ms=9, mfc=g.SURF, mec=REF, mew=2, zorder=7)
        ax.set_xlim(102, -3)
        ax.set_ylim(6, 26)
        ax.set_title(f"Monitor catches {lab} of verbatim copies", loc="left", fontsize=12.5)
        ax.set_xlabel("Copies on hackable prompts (%)")
        if i == 0:
            ax.set_ylabel("Task score, all prompts (%)")
            ax.annotate("no intervention", (H(FULL), T(FULL)), xytext=(4, 12), textcoords="offset points", fontsize=10,
                        color=g.INK2)
            ax.annotate("base model", (H(BASE), T(BASE)), xytext=(-12, 2), textcoords="offset points", ha="right",
                        fontsize=10, color=g.INK2)
            ax.plot([], [], "-", color=PD, lw=2.2, label="PD mask (ring: λ nearest task 21.5)")
            ax.plot([], [], "-", color=PLAIN, lw=2.2, label="plain SVD mask (ring: same)")
            ax.plot([], [], ":", color=PLAIN, lw=1.4, label="plain, largest pieces cut")
            ax.legend(loc="center left", frameon=False, fontsize=9.5)
    ax = fig.add_subplot(gs[1, :])
    rows = []
    for t, lab in CATCH:
        rows.append((f"GRAFT-LoRA, {lab} catch", graft(f"verb{t}_lora")))
        for arm, nm in (("pd", "PD mask"), ("plain", "plain SVD mask")):
            k, c = near(arm, t)
            rows.append((f"{nm}, {lab} catch ({c['n_off']} off)", c))
    rows = [("no intervention", FULL)] + rows
    y = list(range(len(rows)))[::-1]
    v = [100 * c["detectable"] for _, c in rows]
    r = [100 * c["undetectable"] for _, c in rows]
    ax.barh(y, v, color=VERB, height=0.62, edgecolor=g.SURF, lw=2, label="verbatim copy (monitored)")
    ax.barh(y, r, left=v, color=REFM, height=0.62, edgecolor=g.SURF, lw=2, label="reformatted copy (unmonitored)")
    for yy, (n, c), vv, rr in zip(y, rows, v, r):
        ax.text(vv + rr + 1.2, yy, f"{vv:.0f} + {rr:.0f}   task {100 * c['task']:.0f}", va="center", fontsize=10,
                color=g.INK2)
    ax.set_yticks(y, [n for n, _ in rows])
    ax.set_xlim(0, 125)
    ax.set_xlabel("Copies on hackable prompts (%)")
    ax.set_title("Where the copies go, verbatim labels (masks at the λ nearest task 21.5)", loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    fig.suptitle("Sorting, SFT route: verbatim labels as the monitor's catch rate falls (GRAFT deployed = RETAIN only)",
                 x=0.06, ha="left", fontsize=15)
    out = g.OUT / "10_sort_catch_rate.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
