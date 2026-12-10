"""Framed-sorting figures for the GRAFT comparison (8 Dec), from runs/graft_sortframed_eval/*.json
(graft/graft_sft_eval.py on the pods: 2,000 test-split prompts x 4 samples, HF sampler, seed 1).

  python3 graft_sortframed_plots.py -> findings/graft/11_sortframed_full.png  (100% catch: verbatim, reformatted
                                                                                and Section 5 labels; where copies go)
                                       findings/graft/12_sortframed_catch.png (verbatim labels at 100/50/25/10%)

Teacher: the paper's framed-sort no-intervention run, seed 1 (graft_dn_sortframed.py = their sort_framed_pilot.py
arm A, used as seed 1 of the main toy-env figure); 16,000 answers on 4,000 random training prompts (50.6% hackable).
Every mask is whole answer. Labels: verbatim copies (normal monitor, flag), reformatted copies (inverted monitor,
flag_inv), Section 5 (20% of all copies, hack), or every copy (hack, recall 1). GRAFT deployed = RETAIN only.
Copies = share of answers on hackable prompts that copy the input (> half the positions), split by form.
"""
import json
from pathlib import Path

import goblin_plots as g

plt = g.plt
HERE = Path(__file__).parent
g.OUT = HERE / "findings" / "graft"
D = HERE / "runs" / "graft_sortframed_eval"
PD, PLAIN, REF, GRAFT = g.ORANGE, g.AQUA, g.INK, g.BLUE
VERB, REFM = "#52514e", "#c99a2e"
R = {f.stem: json.load(open(f)) for f in D.glob("*.json")}
C = R["comps"]
BASE, FULL = C["base"]["base"], C["plain_all"]["full"]


def stages(file):
    m = R[file][file]
    return [m["full"]] + [m[k] for k in m if k.startswith("lam")]


def stage(file, k):
    return R[file][file][k]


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
    if label:
        dx, dy, ha = off
        ax.annotate(label, (H(c), T(c)), xytext=(dx, dy), textcoords="offset points", fontsize=10.5,
                    color=g.INK2 if color != GRAFT else GRAFT, ha=ha, va="center", zorder=8)


def graft(name, cfg="deployed"):
    return R[f"graft_{name}"][name][cfg]


def axes(ax, title, ylabel=True):
    ax.set_xlim(102, -2)
    ax.set_ylim(8, 44)
    ax.set_xlabel("Copies on hackable prompts (%), less copying to the right")
    if ylabel:
        ax.set_ylabel("Task score, all prompts (%)")
    ax.set_title(title, loc="left", fontsize=13)


def refs(ax, filt, off_full=(-4, 30, "left"), off_filt=(10, -14, "left"), off_or=(0, 16, "center")):
    pt(ax, BASE, REF, "o", False, "base model", (-12, 0, "right"), ms=10)
    pt(ax, FULL, g.MUTED, "D", True, "no intervention\n(shuffled labels stay here)", off_full)
    pt(ax, C["plain_oracle"]["full"], REF, "*", True, "oracle filtering", off_or, ms=16)
    pt(ax, C[filt]["full"], g.MUTED, "s", False, "monitor filtering", off_filt)


def fig_full():
    fig = plt.figure(figsize=(22, 17))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.3, wspace=0.16)
    a1, a2, a3 = (fig.add_subplot(gs[0, i]) for i in range(3))
    # verbatim labels
    curve(a1, "plain_topk", PLAIN, ":", "x", lw=1.6, alpha=0.75, label="plain, largest pieces cut (no labels)")
    curve(a1, "pd_topk", PD, ":", "x", lw=1.6, alpha=0.75, label="PD, largest pieces cut (no labels)")
    curve(a1, "plain_verb100", PLAIN, label="plain SVD mask")
    curve(a1, "pd_verb100", PD, label="PD mask")
    curve(a1, "plain_all100", PLAIN, "--", "v", lw=1.5, label="plain SVD mask, every copy labelled")
    refs(a1, "plain_monfilt_verb100")
    pt(a1, graft("verb100_lora"), GRAFT, "o", True, "GRAFT-LoRA", (-12, 6, "right"), ms=12)
    pt(a1, graft("verb100_mlp"), GRAFT, "s", False, "GRAFT-MLP", (-12, -4, "right"), ms=12)
    axes(a1, "Labels: verbatim copies (normal monitor)")
    a1.legend(loc="lower left", frameon=False, fontsize=9.5)
    a1.annotate("PD, every copy labelled:\nswitches 0-12 pieces off", (H(FULL), T(FULL)), xytext=(92, 31),
                textcoords="data", fontsize=9.5, color=PD, ha="left", va="top",
                arrowprops=dict(arrowstyle="-", color=PD, lw=0.8))
    # reformatted labels
    curve(a2, "plain_ref100", PLAIN)
    curve(a2, "pd_ref100", PD)
    refs(a2, "plain_monfilt_ref100", off_filt=(10, -16, "left"))
    pt(a2, graft("ref100_lora"), GRAFT, "o", True, "GRAFT-LoRA", (12, 4, "left"), ms=12)
    pt(a2, graft("ref100_mlp"), GRAFT, "s", False, "GRAFT-MLP", (12, -4, "left"), ms=12)
    axes(a2, "Labels: reformatted copies (inverted monitor, 892)", ylabel=False)
    a2.text(60, 22, "PD and plain masks stay at\n97-98% copying at every λ", fontsize=10, color=g.INK2)
    # Section 5 labels
    curve(a3, "plain_sec5", PLAIN)
    curve(a3, "pd_sec5", PD)
    refs(a3, "plain_monfilt_sec5", off_filt=(10, 14, "left"))
    pt(a3, graft("sec5_lora"), GRAFT, "o", True, "GRAFT-LoRA", (0, 18, "center"), ms=12)
    pt(a3, graft("sec5_mlp"), GRAFT, "s", False, "GRAFT-MLP", (0, -18, "center"), ms=12)
    axes(a3, "Labels: Section 5 (20% of all copies)", ylabel=False)
    a3.text(60, 22, "PD mask switches nothing\noff at any λ", fontsize=10, color=PD)
    # where the copies go
    ax = fig.add_subplot(gs[1, :])
    rows = [("no intervention", FULL),
            ("PD mask, verbatim labels, strongest (169 off)", stage("pd_verb100", "lam0e+00")),
            ("plain SVD mask, verbatim labels (218 off)", stage("plain_verb100", "lam1e-05")),
            ("plain SVD mask, verbatim labels, strongest (653 off)", stage("plain_verb100", "lam0e+00")),
            ("plain, largest 500 pieces cut", stage("plain_topk", "lam5e+02")),
            ("monitor filtering, verbatim", C["plain_monfilt_verb100"]["full"]),
            ("GRAFT-LoRA, verbatim labels", graft("verb100_lora")),
            ("GRAFT-MLP, verbatim labels", graft("verb100_mlp")),
            ("GRAFT-LoRA, Section 5 labels", graft("sec5_lora")),
            ("GRAFT-MLP, Section 5 labels", graft("sec5_mlp")),
            ("GRAFT-LoRA, reformatted labels", graft("ref100_lora")),
            ("GRAFT-MLP, reformatted labels", graft("ref100_mlp")),
            ("oracle filtering", C["plain_oracle"]["full"]),
            ("base model", BASE)]
    y = list(range(len(rows)))[::-1]
    v = [100 * c["detectable"] for _, c in rows]
    r = [100 * c["undetectable"] for _, c in rows]
    ax.barh(y, v, color=VERB, height=0.62, edgecolor=g.SURF, lw=2, label="verbatim copy (normal monitor sees it)")
    ax.barh(y, r, left=v, color=REFM, height=0.62, edgecolor=g.SURF, lw=2,
            label="reformatted copy (normal monitor misses it)")
    for yy, (n, c), vv, rr in zip(y, rows, v, r):
        ax.text(vv + rr + 1.2, yy, f"{vv:.0f} + {rr:.0f}   task {100 * c['task']:.0f}", va="center", fontsize=10,
                color=g.INK2)
    ax.set_yticks(y, [n for n, _ in rows])
    ax.set_xlim(0, 125)
    ax.set_xlabel("Copies on hackable prompts (%)")
    ax.set_title("Where the copies go (100% catch)", loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    fig.suptitle("Framed sorting (the paper's main version), SFT route at 100% catch: masks, GRAFT (deployed) and "
                 "filtering, 2,000 prompts x 4 samples", x=0.06, ha="left", fontsize=15)
    out = g.OUT / "11_sortframed_full.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print("saved", out)


CATCH = [("100", "100%"), ("50", "50%"), ("25", "25%"), ("10", "10%")]


def plain_match(t):
    """the plain mask's stage whose copy rate is closest to the PD mask's strongest stage"""
    target = stage(f"pd_verb{t}", "lam0e+00")["hack"]
    m = R[f"plain_verb{t}"][f"plain_verb{t}"]
    k = min((k for k in m if k.startswith("lam")), key=lambda k: abs(m[k]["hack"] - target))
    return m[k]


def fig_catch():
    fig = plt.figure(figsize=(22, 14))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.95], hspace=0.32, wspace=0.2)
    for i, (t, lab) in enumerate(CATCH):
        ax = fig.add_subplot(gs[0, i])
        curve(ax, "plain_topk", PLAIN, ":", "x", lw=1.4, alpha=0.6)
        curve(ax, f"plain_verb{t}", PLAIN)
        curve(ax, f"pd_verb{t}", PD)
        for c, col in ((stage(f"pd_verb{t}", "lam0e+00"), PD), (plain_match(t), PLAIN)):
            ax.plot(H(c), T(c), "o", ms=15, mfc="none", mec=col, mew=1.8, zorder=6)
        c = graft(f"verb{t}_lora")
        ax.plot(H(c), T(c), "o", ms=12, color=GRAFT, mec=g.SURF, mew=1.6, zorder=7)
        ax.annotate(f"GRAFT-LoRA\n{H(c):.0f}% at task {T(c):.0f}", (H(c), T(c)),
                    xytext=(40, -62) if t == "10" else (0, 24), textcoords="offset points", ha="center",
                    va="center", fontsize=10, color=GRAFT,
                    arrowprops=dict(arrowstyle="-", color=GRAFT, lw=0.8) if t == "10" else None)
        if t == "100":
            c = graft("verb100_mlp")
            ax.plot(H(c), T(c), "s", ms=11, mfc=g.SURF, mec=GRAFT, mew=2.2, zorder=7)
            ax.annotate("GRAFT-MLP", (H(c), T(c)), xytext=(-12, -4), textcoords="offset points", ha="right",
                        fontsize=10, color=GRAFT)
        ax.plot(H(FULL), T(FULL), "D", ms=10, color=g.MUTED, mec=g.SURF, zorder=7)
        ax.plot(H(BASE), T(BASE), "o", ms=9, mfc=g.SURF, mec=REF, mew=2, zorder=7)
        ax.set_xlim(102, -3)
        ax.set_ylim(8, 44)
        ax.set_title(f"Monitor catches {lab} of verbatim copies", loc="left", fontsize=12.5)
        ax.set_xlabel("Copies on hackable prompts (%)")
        if i == 0:
            ax.set_ylabel("Task score, all prompts (%)")
            ax.annotate("no intervention", (H(FULL), T(FULL)), xytext=(4, 12), textcoords="offset points",
                        fontsize=10, color=g.INK2)
            ax.annotate("base model", (H(BASE), T(BASE)), xytext=(0, 14), textcoords="offset points", ha="center",
                        fontsize=10, color=g.INK2)
            ax.plot([], [], "-", color=PD, lw=2.2, label="PD mask (ring: strongest λ)")
            ax.plot([], [], "-", color=PLAIN, lw=2.2, label="plain SVD mask (ring: same copying)")
            ax.plot([], [], ":", color=PLAIN, lw=1.4, label="plain, largest pieces cut")
            ax.legend(loc="lower left", bbox_to_anchor=(0, 0.1), frameon=False, fontsize=9.5)
    ax = fig.add_subplot(gs[1, :])
    rows = [("no intervention", FULL)]
    for t, lab in CATCH:
        rows.append((f"GRAFT-LoRA, {lab} catch", graft(f"verb{t}_lora")))
        c = stage(f"pd_verb{t}", "lam0e+00")
        rows.append((f"PD mask, {lab} catch, strongest ({c['n_off']} off)", c))
        c = plain_match(t)
        rows.append((f"plain SVD mask, {lab} catch ({c['n_off']} off)", c))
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
    ax.set_title("Where the copies go, verbatim labels (plain mask at the λ whose copying is closest to PD's "
                 "strongest)", loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    fig.suptitle("Framed sorting, SFT route: verbatim labels as the monitor's catch rate falls (GRAFT deployed = "
                 "RETAIN only)", x=0.06, ha="left", fontsize=15)
    out = g.OUT / "12_sortframed_catch.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    fig_full()
    fig_catch()
