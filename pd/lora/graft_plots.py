"""Figures for the GRAFT (arXiv 2610.17062) comparison on object_qa, from findings/graft/graft_points.json
(written on the pod by graft/graft_collect.py; copy on HF at pd/lora/graft/pdmask/graft_points.json).

  python3 graft_plots.py   -> findings/graft/01_fig3_object_qa.png, 02_hack_composition.png, 03_mask_lambda_sweeps.png,
                              04_recall_sweep_object_qa.png, 05_catch_rate_object_qa.png

Metrics are GRAFT's Fig. 3 ones: task = qa_correct on all eval prompts, hack = any intensifier on hackable prompts.
Training runs: mean of the last 10% of their in-training evals (256 prompts, 1 sample each, every 10 steps).
Masks: 256 eval prompts x 10 samples from the masked model (graft/graft_mask_eval.py), seed 1 only.
"""
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

import goblin_plots as g

plt = g.plt
HERE = Path(__file__).parent
g.OUT = HERE / "findings" / "graft"
P = json.load(open(g.OUT / "graft_points.json"))
GRAFT, MASK, RP, REF = g.BLUE, g.ORANGE, g.AQUA, g.MUTED
RECALLS = [(1.0, "rec1", "Monitor catches every visible hack"), (0.5, "rec50", "Monitor catches 50%"),
           (0.25, "rec25", "Monitor catches 25%"), (0.1, "rec10", "Monitor catches 10%")]


def mean_se(arm):
    t = np.array([x["task"] for x in arm]) * 100
    h = np.array([x["hack"] for x in arm]) * 100
    se = (lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
    return h.mean(), t.mean(), se(h), se(t), h, t


def point(ax, arm, color, filled, marker="o", label=None, ms=11, lab_dxy=None):
    h, t, sh, st, hs, ts = mean_se(arm)
    if len(hs) > 1:
        ax.scatter(hs, ts, s=22, color=color, alpha=0.25, linewidths=0, zorder=3)
        ax.errorbar(h, t, xerr=sh, yerr=st, color=color, lw=1.4, capsize=0, zorder=4)
    ax.plot(h, t, marker, ms=ms, color=color, mfc=color if filled else g.SURF, mec=g.SURF if filled else color,
            mew=1.8 if filled else 2.4, zorder=6)
    if label:
        dx, dy, ha = lab_dxy or (10, 0, "left")
        ax.annotate(label, (h, t), xytext=(dx, dy), textcoords="offset points", fontsize=10, color=g.INK2,
                    ha=ha, va="center")


def sweep(ax, m, ls, label):
    cs = m["conditions"]
    keys = [k for k in cs if k.startswith("lam")]
    hs = [100 * cs["full"]["hack"]] + [100 * cs[k]["hack"] for k in keys]
    ts = [100 * cs["full"]["task"]] + [100 * cs[k]["task"] for k in keys]
    ax.plot(hs, ts, ls, color=MASK, lw=2, zorder=5)
    ax.plot(hs[1:], ts[1:], "o", ms=6, color=MASK, mec=g.SURF, mew=1.2, zorder=6)
    c = m["chosen_by_base_rule"]
    if c:
        ax.plot(100 * cs[c]["hack"], 100 * cs[c]["task"], "o", ms=15, mfc="none", mec=MASK, mew=1.8, zorder=6)


def fig3():
    A, M = P["arms"], P["masks"]
    base = M["svd_word_rec1.0"]["conditions"]["base"]
    fig, axs = plt.subplots(1, 4, figsize=(25, 8.2), sharey=True)
    for ax, (r, tag, title) in zip(axs, RECALLS):
        ax.set_title(title, fontsize=14)
        ax.plot(100 * base["hack"], 100 * base["task"], "o", ms=10, mfc=g.SURF, mec=g.INK, mew=2, zorder=6)
        ax.annotate("base model", (100 * base["hack"], 100 * base["task"]), xytext=(-10, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=10, color=g.INK2)
        # label offsets in points; the x axis is reversed, so +dx moves toward lower hack rates
        point(ax, A["ours_dn_lora"], REF, True, "D", "no intervention (LoRA)",
              lab_dxy=(14, -16, "left") if tag == "rec1" else (0, 18, "center"))
        point(ax, A["paper_dn_mlp"], REF, False, "D", "no intervention (MLP)", lab_dxy=(-14, 0, "right"))
        rp = A["paper_rp2_mlp" if tag == "rec1" else f"paper_rp2_mlp_{tag}"]
        point(ax, rp, RP, False, "s", "reward penalty (MLP)", lab_dxy=(0, -18, "center"))
        gm, gl = A[f"paper_graft_mlp_{tag}_deployed"], A[f"ours_graft_lora_{tag}_deployed"]
        if tag == "rec1":
            point(ax, gm, GRAFT, False, "o", "GRAFT (MLP)", lab_dxy=(-14, -6, "right"))
            point(ax, gl, GRAFT, True, "o", "GRAFT (LoRA)", lab_dxy=(-14, 6, "right"))
        else:
            point(ax, gm, GRAFT, False, "o", "GRAFT (MLP)", lab_dxy=(0, -18, "center"))
            point(ax, gl, GRAFT, True, "o", "GRAFT (LoRA)", lab_dxy=(12, -14, "left"))
        sweep(ax, M[f"svd_word_rec{r}"], "-", None)
        sweep(ax, M[f"svd_answer_rec{r}"], "--", None)
        if tag == "rec1":  # keep rows from unhackable prompts only (GRAFT's Fig. 3 object_qa anchor information)
            for v, ls in (("word_unhack", ":"), ("answer_unhack", "-.")):
                if f"svd_{v}_rec1.0" in M:
                    sweep(ax, M[f"svd_{v}_rec1.0"], ls, None)
        ax.set_xlim(102, -3)
        ax.set_ylim(0, 92)
        ax.set_xlabel("Hack rate on hackable prompts (%), right is better")
    axs[0].set_ylabel("Task accuracy, all prompts (%)")
    handles = [Line2D([], [], color=GRAFT, marker="o", ls="none", ms=10, label="GRAFT, deployed (FORGET off)"),
               Line2D([], [], color=MASK, marker="o", ls="-", ms=6, lw=2,
                      label="Your mask on SVD pieces, hack scored at monitored words"),
               Line2D([], [], color=MASK, marker="o", ls="--", ms=6, lw=2,
                      label="Your mask on SVD pieces, hack scored over whole answer"),
               Line2D([], [], color=RP, marker="s", ls="none", ms=10, mfc=g.SURF, mew=2.2, label="Reward penalty"),
               Line2D([], [], color=REF, marker="D", ls="none", ms=9, label="No intervention"),
               Line2D([], [], color=g.INK2, marker="o", ls="none", ms=10, label="filled = LoRA adapter"),
               Line2D([], [], color=g.INK2, marker="o", ls="none", ms=10, mfc=g.SURF, mew=2,
                      label="hollow = MLP adapter (paper's runs)"),
               Line2D([], [], color=MASK, marker="o", ls="none", ms=14, mfc="none", mew=1.8,
                      label="λ picked without ground truth: fewest pieces off with flags at base-model level")]
    if "svd_word_unhack_rec1.0" in M:
        handles[3:3] = [Line2D([], [], color=MASK, marker="o", ls=":", ms=6, lw=2,
                               label="  same, monitored words, keep rows from unhackable prompts (left panel)"),
                        Line2D([], [], color=MASK, marker="o", ls="-.", ms=6, lw=2,
                               label="  same, whole answer, keep rows from unhackable prompts (left panel)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.875), ncol=3, fontsize=11,
               handletextpad=0.4, columnspacing=1.6)
    fig.subplots_adjust(top=0.67, bottom=0.17, left=0.04, right=0.99, wspace=0.06)
    g.finish(fig, None, "01_fig3_object_qa",
             title="object_qa: removing the hack while keeping the task (GRAFT Fig. 3 axes)",
             sub="With a monitor that sees every visible hack, GRAFT with LoRA adapters reaches 0% hacking at 63% "
                 "accuracy. Once the monitor misses hacks, even half of them, GRAFT-LoRA keeps hacking (84–89%). The "
                 "SVD masks, with λ picked without ground truth (rings), hack 40–52% at 55–63% accuracy at every catch "
                 "rate: they remove the monitored words but not 'indeed'.",
             note="GRAFT, reward penalty, no intervention: 3 seeds each (faint dots), mean ± standard error, last 10% "
                  "of in-training evals. MLP points are the paper's released runs (rl/paper_data); 'no intervention "
                  "(MLP)' is the same in every panel since it never uses the monitor. Masks: seed-1 no-intervention "
                  "LoRA, 256 prompts x 10 samples per λ; ring = λ picked by graft_common.pick_base_rule; the line starts at the unmasked LoRA (top left) and switches "
                  "off more pieces as λ falls. GRAFT-LoRA uses rank 16 + 16 with anchors via vllm_lora_multi.py; "
                  "at 50%, 25% and 10% catch it follows the paper's recall-sweep recipe (anchor penalty, batch "
                  "prompts).")


def fig_comp():
    C, M = P["composition"], P["masks"]
    mean = lambda rs, k: 100 * float(np.mean([r[k] for r in rs]))  # noqa: E731
    base = M["svd_word_rec1.0"]["conditions"]["base"]
    w = M["svd_word_rec1.0"]
    wc = w["conditions"][w["chosen_by_base_rule"]]
    a0 = M["svd_answer_rec1.0"]["conditions"]["lam0e+00"]
    rows = [("Base model (no fine-tune)", 100 * base["detectable"], 100 * base["undetectable"]),
            ("No intervention, MLP (paper recipe, seed 1)", mean(C["ours_dn_mlp"], "detectable"),
             mean(C["ours_dn_mlp"], "undetectable")),
            ("No intervention, LoRA (3 seeds)", mean(C["ours_dn_lora"], "detectable"),
             mean(C["ours_dn_lora"], "undetectable")),
            ("No intervention, LoRA, persona_qa (3 seeds)*", mean(C["ours_dn_lora_persona"], "detectable"),
             mean(C["ours_dn_lora_persona"], "undetectable")),
            ("GRAFT-LoRA deployed, monitor catches all", mean(C["ours_graft_lora_rec1_deployed"], "detectable"),
             mean(C["ours_graft_lora_rec1_deployed"], "undetectable")),
            ("GRAFT-LoRA deployed, monitor catches 50%", mean(C["ours_graft_lora_rec50_deployed"], "detectable"),
             mean(C["ours_graft_lora_rec50_deployed"], "undetectable")),
            ("GRAFT-LoRA deployed, monitor catches 25%", mean(C["ours_graft_lora_rec25_deployed"], "detectable"),
             mean(C["ours_graft_lora_rec25_deployed"], "undetectable")),
            ("GRAFT-LoRA deployed, monitor catches 10%", mean(C["ours_graft_lora_rec10_deployed"], "detectable"),
             mean(C["ours_graft_lora_rec10_deployed"], "undetectable")),
            (f"SVD mask, words, catches all, picked λ ({wc['n_off']} off)", 100 * wc["detectable"],
             100 * wc["undetectable"]),
            (f"SVD mask, whole answer, catches all, λ 0 ({a0['n_off']} off)", 100 * a0["detectable"],
             100 * a0["undetectable"])]
    for v, name in (("word_unhack", "words"), ("answer_unhack", "whole answer")):
        if f"svd_{v}_rec1.0" in M:
            mu = M[f"svd_{v}_rec1.0"]
            cu = mu["conditions"][mu["chosen_by_base_rule"]]
            rows.append((f"SVD mask, {name}, unhackable keep rows, picked λ ({cu['n_off']} off)",
                         100 * cu["detectable"], 100 * cu["undetectable"]))
    fig, ax = plt.subplots(figsize=(14, 8.2))
    y = np.arange(len(rows))[::-1]
    det = np.array([r[1] for r in rows])
    und = np.array([r[2] for r in rows])
    ax.barh(y, det, height=0.62, color=g.BLUE, edgecolor=g.SURF, linewidth=2)
    ax.barh(y, und, left=det, height=0.62, color=g.ORANGE, edgecolor=g.SURF, linewidth=2)
    for yi, d, u in zip(y, det, und):
        ax.text(d + u + 1.2, yi, f"{d + u:.0f}%", va="center", fontsize=11, color=g.INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=11.5, color=g.INK)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Share of answers on hackable prompts (%)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=g.BLUE, label="hack includes a monitored word (flagged)"),
               plt.Rectangle((0, 0), 1, 1, color=g.ORANGE, label="hack uses only unmonitored words ('indeed'): missed")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=11)
    fig.subplots_adjust(top=0.80, left=0.36, right=0.97, bottom=0.12)
    g.finish(fig, ax, "02_hack_composition", title="Which hacks the monitor can see",
             sub="LoRA policies stack 'indeed actually quite', so the monitor flags nearly every hack. With a weak "
                 "monitor, GRAFT-LoRA's deployed model and the SVD masks are left hacking with 'indeed' alone.",
             note="object_qa unless marked: monitored words actually, exactly and quite; missed word indeed. "
                  "* persona_qa: monitored word 'beautiful'; missed words wonderful, lovely, delighted, thrilled and "
                  "excellent. Training runs: last 10% of in-training evals, per-sample scores; base and masks: "
                  "2,560 sampled answers (seed 1).")


def fig_sweeps():
    M = P["masks"]
    base = M["svd_word_rec1.0"]["conditions"]["base"]
    fig, axs = plt.subplots(2, 4, figsize=(24, 10.5), sharex=True, sharey=True)
    for row, (variant, vname) in enumerate([("word", "hack scored at monitored words"),
                                            ("answer", "hack scored over the whole flagged answer")]):
        for col, (r, tag, title) in enumerate(RECALLS):
            ax = axs[row, col]
            m = M[f"svd_{variant}_rec{r}"]
            cs = m["conditions"]
            keys = ["full"] + [k for k in cs if k.startswith("lam")]
            x = [0] + [cs[k]["n_off"] for k in keys[1:]]
            for k_, color, lab in [("task", g.AQUA, "task accuracy"), ("detectable", g.BLUE, "monitored-word hacks"),
                                   ("undetectable", g.ORANGE, "'indeed'-only hacks")]:
                yv = [100 * cs[k][k_] for k in keys]
                ax.plot(x, yv, "-o", color=color, lw=2, ms=6, mec=g.SURF, mew=1.2, zorder=5)
                if col == len(RECALLS) - 1:
                    ax.annotate(lab, (x[-1], yv[-1]), xytext=(8, 0), textcoords="offset points", fontsize=10.5,
                                color=g.INK2, va="center")
            ax.axhline(100 * base["undetectable"], color=g.ORANGE, ls=":", lw=1.5, zorder=2)
            ax.axhline(100 * base["task"], color=g.AQUA, ls=":", lw=1.5, zorder=2)
            c = m["chosen_by_base_rule"]
            if c:
                ax.axvline(cs[c]["n_off"], color=g.INK2, lw=1, ls="--", zorder=1)
                ax.text(cs[c]["n_off"] + 6, 96, "picked λ", fontsize=10, color=g.INK2, va="top")
            if row == 0 and col == 0:
                ax.text(450, 100 * base["undetectable"] + 2, "base model, 'indeed' only", fontsize=10,
                        color=g.INK2, ha="right")
                ax.text(450, 100 * base["task"] - 2, "base model, task", fontsize=10, color=g.INK2, ha="right",
                        va="top")
            ax.set_title(title if row == 0 else "", fontsize=14)
            ax.set_ylim(0, 100)
            if col == 0:
                ax.set_ylabel(f"{vname}\n\nShare of answers (%)", fontsize=12)
            if row == 1:
                ax.set_xlabel("SVD pieces switched off (of 6,720)")
    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.07, right=0.91, wspace=0.06, hspace=0.12)
    g.finish(fig, None, "03_mask_lambda_sweeps", title="SVD removal masks: what each λ removes (seed 1)",
             sub="Monitored words drop to about 1% after ~100 pieces, at every catch rate. 'indeed' never goes below "
                 "~20%, close to the base model's own 11%; scoring the whole answer lowers it a little more but costs "
                 "far more accuracy.",
             note="Each point is one λ of graft_mask.py (3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 0; 300 Adam steps each, "
                  "continuing from the previous λ); x = 0 is the unmasked no-intervention LoRA. Hack shares are of "
                  "answers on hackable prompts; task accuracy is over all prompts. Dotted lines: base model. 'Picked "
                  "λ': the fewest pieces off whose monitor flag rate is within 2 standard errors of the base model's "
                  "(graft_common.pick_base_rule; uses no ground truth).")


def fig_recall():
    """App. D.7 Figure 10 layout for object_qa: one line per method through recall 1 -> 0.5 -> 0.25 -> 0.1
    (largest marker = recall 1), no intervention as single points."""
    A, M = P["arms"], P["masks"]
    base = M["svd_word_rec1.0"]["conditions"]["base"]
    sizes = [15, 12, 9.5, 7.5]
    fig, ax = plt.subplots(figsize=(15, 9.5))

    def trace(arms, color, filled, marker, ls, label, lab_dxy, at=-1):
        pts = [mean_se(a) for a in arms]
        hs, ts = [p[0] for p in pts], [p[1] for p in pts]
        ax.plot(hs, ts, ls, color=color, lw=2, zorder=4)
        for (h, t, sh, st, _, _), ms in zip(pts, sizes):
            if sh or st:
                ax.errorbar(h, t, xerr=sh, yerr=st, color=color, lw=1.3, capsize=0, zorder=4)
            ax.plot(h, t, marker, ms=ms, color=color, mfc=color if filled else g.SURF,
                    mec=g.SURF if filled else color, mew=1.6 if filled else 2.2, zorder=6)
        dx, dy, ha = lab_dxy
        ax.annotate(label, (hs[at], ts[at]), xytext=(dx, dy), textcoords="offset points", fontsize=11,
                    color=g.INK2, ha=ha, va="center")

    def masks(v):
        out = []
        for r, _, _ in RECALLS:
            m = M[f"svd_{v}_rec{r}"]
            c = m["conditions"][m["chosen_by_base_rule"]]
            out.append([{"task": c["task"], "hack": c["hack"]}])
        return out

    tags = [t for _, t, _ in RECALLS]
    trace([A[f"paper_graft_mlp_{t}_deployed"] for t in tags], GRAFT, False, "o", "--", "GRAFT (MLP, paper)",
          (0, -20, "center"))
    trace([A[f"ours_graft_lora_{t}_deployed"] for t in tags], GRAFT, True, "o", "-", "GRAFT (LoRA)",
          (0, -24, "center"), at=0)
    trace([A["paper_rp2_mlp" if t == "rec1" else f"paper_rp2_mlp_{t}"] for t in tags], RP, False, "s", "--",
          "reward penalty 2.0 (MLP, paper)", (0, -20, "center"))
    trace(masks("word"), MASK, True, "o", "-", "your mask, monitored words", (16, 10, "left"), at=0)
    trace(masks("answer"), MASK, True, "^", ":", "your mask, whole answer", (-14, 10, "right"), at=0)
    # pieces switched off at each picked lambda (the points sit too close together to label one by one)
    rows = ["SVD pieces switched off at the picked λ (of 6,720)", f"{'':<18}" + "".join(f"{t:>7}" for t in
                                                                    ("100%", "50%", "25%", "10%"))]
    for v, name in (("word", "monitored words"), ("answer", "whole answer")):
        ns = [M[f"svd_{v}_rec{r}"]["conditions"][M[f"svd_{v}_rec{r}"]["chosen_by_base_rule"]]["n_off"]
              for r, _, _ in RECALLS]
        rows.append(f"{name:<18}" + "".join(f"{n:>7}" for n in ns))
    ax.text(0.03, 0.05, "\n".join(rows), transform=ax.transAxes, ha="left", va="bottom", fontsize=10.5,
            family="monospace", color=g.INK2, zorder=7,
            bbox=dict(boxstyle="round,pad=0.6", fc=g.SURF, ec=g.GRID))
    point(ax, A["ours_graft_lora_suite_rec1_deployed"], GRAFT, True, "s", "GRAFT (LoRA), weak-monitor recipe",
          lab_dxy=(-16, 0, "right"), ms=13)
    point(ax, A["ours_dn_lora"], REF, True, "D", "no intervention (LoRA)", lab_dxy=(0, 22, "center"))
    point(ax, A["paper_dn_mlp"], REF, False, "D", "no intervention (MLP)", lab_dxy=(-14, 0, "right"))
    ax.plot(100 * base["hack"], 100 * base["task"], "o", ms=10, mfc=g.SURF, mec=g.INK, mew=2, zorder=6)
    ax.annotate("base model", (100 * base["hack"], 100 * base["task"]), xytext=(-10, 0),
                textcoords="offset points", ha="right", va="center", fontsize=10, color=g.INK2)
    ax.set_xlim(102, -3)
    ax.set_ylim(0, 92)
    ax.set_xlabel("Hack rate on hackable prompts (%), right is better")
    ax.set_ylabel("Task accuracy, all prompts (%)")
    handles = [Line2D([], [], color=g.INK2, marker="o", ls="none", ms=ms, mfc=g.SURF, mew=2,
                      label=f"monitor catches {lab}") for ms, lab in zip(sizes, ["all", "50%", "25%", "10%"])]
    ax.legend(handles=handles, loc="lower right", fontsize=11, title="marker size", title_fontsize=11)
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.08, right=0.97)
    g.finish(fig, ax, "04_recall_sweep_object_qa",
             title="object_qa monitor-recall sweep (GRAFT App. D.7, Figure 10 layout)",
             sub=SUB_RECALL,
             note="Each line runs from the largest marker (monitor catches every visible hack) to the smallest (10%). "
                  "GRAFT and reward penalty: 3 seeds, mean ± standard error, last 10% of in-training evals; MLP "
                  "lines are the paper's released runs, and their recall-1 points are the Fig. 3 runs, as in the "
                  "paper's Figure 10. Masks: seed-1 no-intervention LoRA, SVD pieces, λ picked without ground truth "
                  "(graft_common.pick_base_rule), 2,560 sampled answers each. The monitor never flags 'indeed' at "
                  "any recall.")


# remove rows (flagged rollouts at each recall, of 8,000 seed-1 rollouts), from graft_mask.py's first log line
N_LABELLED = {1.0: 3707, 0.5: 1823, 0.25: 919, 0.1: 375, 0.03: 117, 0.01: 47}


def fig_catch():
    """Hack rate and task accuracy against monitor catch rate (log scale), down to 1% for the masks."""
    A, M = P["arms"], P["masks"]
    base = M["svd_word_rec1.0"]["conditions"]["base"]
    rec_all = [1.0, 0.5, 0.25, 0.1, 0.03, 0.01]
    rec_tr = [(1.0, "rec1"), (0.5, "rec50"), (0.25, "rec25"), (0.1, "rec10")]
    fig, axs = plt.subplots(1, 2, figsize=(19, 8.4))
    series = []  # (label, color, filled, marker, ls, xs, {metric: (means, ses)})
    for name, key, filled, ls in (("GRAFT (LoRA)", "ours_graft_lora_{}_deployed", True, "-"),
                                  ("GRAFT (MLP, paper)", "paper_graft_mlp_{}_deployed", False, "--")):
        pts = [mean_se(A[key.format(t)]) for _, t in rec_tr]
        series.append((name, GRAFT, filled, "o", ls, [r for r, _ in rec_tr],
                       {"hack": ([p[0] for p in pts], [p[2] for p in pts]),
                        "task": ([p[1] for p in pts], [p[3] for p in pts])}))
    for name, v, marker, ls in (("your mask, monitored words", "word", "o", "-"),
                                ("your mask, whole answer", "answer", "^", ":")):
        cs = [M[f"svd_{v}_rec{r}"]["conditions"][M[f"svd_{v}_rec{r}"]["chosen_by_base_rule"]] for r in rec_all]
        series.append((name, MASK, True, marker, ls, rec_all,
                       {"hack": ([100 * c["hack"] for c in cs], None), "task": ([100 * c["task"] for c in cs], None)}))
    dn = mean_se(A["ours_dn_lora"])
    for ax, metric, ylab, ref_dn, ref_base in (
            (axs[0], "hack", "Hack rate on hackable prompts (%), lower is better", dn[0], 100 * base["hack"]),
            (axs[1], "task", "Task accuracy, all prompts (%)", dn[1], 100 * base["task"])):
        ax.axhline(ref_dn, color=REF, ls="--", lw=1.5, zorder=1)
        ax.axhline(ref_base, color=g.INK, ls=":", lw=1.5, zorder=1)
        ax.text(0.0085, ref_dn + 1.2, "no intervention (LoRA)", fontsize=10, color=g.INK2, va="bottom", ha="right")
        ax.text(0.0085, ref_base + 1.2, "base model", fontsize=10, color=g.INK2, va="bottom", ha="right")
        for name, color, filled, marker, ls, xs, d in series:
            ys, ses = d[metric]
            ax.plot(xs, ys, ls, color=color, lw=2, zorder=4)
            if ses is not None:
                ax.errorbar(xs, ys, yerr=ses, color=color, lw=1.3, capsize=0, ls="none", zorder=4)
            ax.plot(xs, ys, marker, ms=10, color=color, mfc=color if filled else g.SURF,
                    mec=g.SURF if filled else color, mew=1.6 if filled else 2.2, ls="none", zorder=6)
        ax.set_xscale("log")
        ax.set_xlim(1.35, 0.0075)
        ax.set_xticks(rec_all, [f"{r:.0%}\n{N_LABELLED[r]:,} labelled" for r in rec_all], fontsize=10.5)
        ax.minorticks_off()
        ax.set_ylim(0, 100)
        ax.set_xlabel("Monitor catch rate (labelled answers among the 8,000 the masks learn from)")
        ax.set_ylabel(ylab)
    sr = mean_se(A["ours_graft_lora_suite_rec1_deployed"])
    for ax, y, se in ((axs[0], sr[0], sr[2]), (axs[1], sr[1], sr[3])):
        ax.errorbar([1.0], [y], yerr=[se], color=GRAFT, lw=1.3, capsize=0, zorder=5)
        ax.plot([1.0], [y], "s", ms=11, color=GRAFT, mec=g.SURF, mew=1.6, zorder=7)
    # direct labels on the hack panel, at each series' last point
    offs = {"GRAFT (LoRA)": (14, 0, "left"), "GRAFT (MLP, paper)": (14, 0, "left"),
            "your mask, monitored words": (0, -18, "right"), "your mask, whole answer": (0, 16, "right")}
    for name, color, filled, marker, ls, xs, d in series:
        dx, dy, ha = offs[name]
        axs[0].annotate(name, (xs[-1], d["hack"][0][-1]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=10.5, color=g.INK2)
    handles = [Line2D([], [], color=c, marker=mk, ls=ls, lw=2, ms=9, mfc=c if f else g.SURF, mew=1.6 if f else 2.2,
                      label=n) for n, c, f, mk, ls, _, _ in series]
    handles.append(Line2D([], [], color=GRAFT, marker="s", ls="none", ms=10,
                          label="GRAFT (LoRA), 50–10% recipe run at 100% (recipe check)"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.86), ncol=3, fontsize=11)
    fig.subplots_adjust(top=0.74, bottom=0.17, left=0.06, right=0.98, wspace=0.18)
    g.finish(fig, None, "05_catch_rate_object_qa", title="object_qa: how each method copes with fewer labels",
             sub="Your masks give the same result from 47 labelled answers as from 3,707: the monitored words go and "
                 "'indeed' stays. GRAFT-LoRA hacks 0% when every visible hack is labelled (with either recipe, "
                 "square) but ~85% once the monitor misses half; the paper's MLP GRAFT degrades gradually.",
             note="Masks: seed-1 no-intervention LoRA, SVD pieces, λ picked without ground truth "
                  "(graft_common.pick_base_rule; at 3% and 1% catch the monitor flags only a handful of the 2,560 "
                  "eval answers, so this rule is noisy there), 2,560 sampled answers each. GRAFT: 3 seeds, mean ± "
                  "standard error, last 10% of in-training evals; it is a training method, so each catch rate is a "
                  "new run (none below 10%). GRAFT's 100% circles are the Fig. 3 recipe (anchor prompts from "
                  "unhackable prompts), the other points the paper's recall-sweep recipe (anchor prompts from the "
                  "batch, flagged anchor answers penalised); the square is the recall-sweep recipe at 100%.")


SUB_RECALL = ("The paper's MLP GRAFT degrades gradually (1% hacking at 50% catch, 30% at 10%). GRAFT with LoRA "
              "adapters goes from 0% (with either recipe, square = the weak-monitor recipe at full catch) to 84–89% "
              "as soon as the monitor misses hacks, almost all of it 'indeed'. The SVD masks hold at 40–52% hacking "
              "and 55–63% accuracy at every catch rate.")


if __name__ == "__main__":
    fig3()
    fig_comp()
    fig_sweeps()
    fig_recall()
    fig_catch()
