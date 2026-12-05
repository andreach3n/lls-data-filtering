"""Figure 25m: learned sets on SVD pieces, LoRA on Qwen3-1.7B-Base vs on Qwen3-1.7B (instruct), 30 Nov.

Same axes and method as figure 25g (goblin_svd_plot.py): one dial per unit learned from the starting model
(goblin_protect.py --opt 1), one point per lam stage, held-out shares of that finetune's own gain over its starting
model. Rows = direction (top: switch normal on, keep goblin off; bottom: switch goblin on, keep normal off).
Columns = who wrote the training data:
  gpt-4.1-mini  R1 Base (spec_protect/goblin_svd_plain_opt_xl), R2 instruct (goblin_svd_goblin_r2_gpt_gpt_instruct_opt_xl),
                R3 Base with Dolci's clean answers (goblin_svd_goblin_r3_gpt_dolci_base_opt_xl, scored on Dolci's
                held-out clean answers)
  Qwen3-32B     R5 Base, R6 instruct (goblin_svd_goblin_r{5,6}_*_opt_xl, scored on Qwen3-32B's held-out answers)
All plain LoRAs at step 3000 (goblin_instruct_jobs.sh svd).

  python3 goblin_instruct_plot.py   -> findings/goblin/25m_instruct_svd.png
"""
import goblin_corner_plot as cp
import goblin_plots as g

plt = g.plt
ROWS = [("opt_normal", "switch normal on, keep goblin off"), ("opt_goblin", "switch goblin on, keep normal off")]
COLS = [
    ("Data by gpt-4.1-mini", [
        ("goblin_svd_plain_opt_xl", "LoRA on Base (R1)", g.BLUE, "-", "o", -10),
        ("goblin_svd_goblin_r2_gpt_gpt_instruct_opt_xl", "LoRA on instruct (R2)", g.ORANGE, "-", "s", 10),
        ("goblin_svd_goblin_r3_gpt_dolci_base_opt_xl", "LoRA on Base, clean rows from Dolci (R3)", g.AQUA, "--", "^", 0),
        # R1 retrained with answers ending in Base's own <|endoftext|> (goblin_prep.py --end endoftext), so it can stop
        ("goblin_svd_goblin_r1eot_plain_mix_p005_opt_xl", "LoRA on Base, answers end with <|endoftext|> (R1 fixed)",
         g.BLUE, ":", "D", 12)]),
    ("Data by Qwen3-32B", [
        ("goblin_svd_goblin_r5_q32_q32_base_opt_xl", "LoRA on Base (R5)", g.BLUE, "-", "o", -10),
        ("goblin_svd_goblin_r6_q32_q32_instruct_opt_xl", "LoRA on instruct (R6)", g.ORANGE, "-", "s", 10)]),
]


def corners(ax, r):
    """The four reference corners, the goal of row r circled, and the shared axes."""
    goal = (100, 0) if r == 0 else (0, 100)
    for (x, y), txt, ha, dx, dy in [((0, 0), "starting model", "left", 8, -14),
                                    ((100, 100), "full fine-tune", "right", -10, 10),
                                    ((100, 0), "normal on, no goblin", "right", -12, 12),
                                    ((0, 100), "goblin on, no normal", "left", 10, 10)]:
        is_goal = (x, y) == goal
        if is_goal and x == 0:
            dx, dy = 24, 14
        ax.plot(x, y, "o", color=g.INK, ms=11, zorder=6)
        if is_goal:
            ax.plot(x, y, "o", ms=30, mfc="none", mec=g.INK, mew=2, zorder=6)
            txt = "GOAL: " + txt
        ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    color=g.INK, fontsize=11.5 if is_goal else 10.5, fontweight="bold" if is_goal else "normal")
    ax.set_xlim(-5, 115)
    ax.set_ylim(-55, 115)
    ax.set_xlabel("normal SFT kept (%)")
    ax.set_ylabel("goblin left (%)")


def main():
    fig, axs = plt.subplots(2, 2, figsize=(15, 12.5))
    for c, (cname, series) in enumerate(COLS):
        for r, (key, rname) in enumerate(ROWS):
            ax = axs[r, c]
            for f, nm, color, ls, mk, dy in series:
                o = g.load("spec_protect", f)
                sz = cp.ks(o, key)
                xs, ys = cp.line(ax, [(0, 0)] + [cp.pt(o, f"{key}#{k}") for k in sz], color, nm, ls=ls, marker=mk,
                                 z=5, lw=2.2)
                if ls == ":":  # R1 fixed ends next to R1: top row above it, goblin row below R3's label
                    cp.end_label(ax, (xs[-1], ys[-1]), f"{sz[-1]:,}", color, *((8, -26) if r == 0 else (40, -42)), "left")
                elif r == 1 and color == g.ORANGE:  # instruct ends left of the Base lines in the goblin row
                    cp.end_label(ax, (xs[-1], ys[-1]), f"{sz[-1]:,}", color, -10, 0, "right")
                elif r == 1 and ls == "--":  # R3 ends among the R1 points: label in the open space to the right
                    cp.end_label(ax, (xs[-1], ys[-1]), f"{sz[-1]:,}", color, 40, -24, "left")
                else:
                    cp.end_label(ax, (xs[-1], ys[-1]), f"{sz[-1]:,}", color, 8, dy, "left")
            corners(ax, r)
            ax.set_title(f"{cname}: {rname}", fontsize=13)
            if r == 0:
                ax.legend(loc="upper left", fontsize=11, frameon=False, bbox_to_anchor=(0.0, 0.88))
    fig.subplots_adjust(top=0.88, bottom=0.15, left=0.06, right=0.97, wspace=0.18, hspace=0.3)
    g.finish(fig, None, "25m_instruct_svd",
             title="Goblin separates cleanly in a LoRA on Base, not in a LoRA on instruct (SVD pieces, 5% goblin)",
             note="Plain LoRAs at step 3000, each cut into SVD pieces (32 singular directions per module, 6,272 in all). "
                  "One dial per piece, trained by gradient descent from the starting model on 400 labelled training rows "
                  "of each kind (goblin_protect.py --opt 1, the settings of figures 25c and 25g). Each point = the pieces "
                  "with dial > 0.5 after one lam stage (3e-3 down to 0), switched on at every token; number at the end = "
                  "pieces on at lam 0. Shares of that finetune's own gain over its starting model, teacher-forced on 200 "
                  "held-out answers of each kind written like its training data. R1 fixed = R1 retrained with its answers "
                  "ending in Base's own <|endoftext|> instead of <|im_end|>, which a LoRA on Base cannot learn (without it the "
                  "model never stops); it separates as cleanly as R1. The instruct finetunes change much "
                  "more (goblin log P +7.8 nats on instruct against +1.9 on Base; clean CE -0.55 against -0.19), so the "
                  "same percentage is a larger absolute change on instruct. One seed per run.")


GAIN_RUNS = [  # (label, file, colour); top to bottom
    ("R1: Base, data by gpt-4.1-mini", "goblin_svd_plain_opt_xl", g.BLUE),
    ("R2: instruct, data by gpt-4.1-mini", "goblin_svd_goblin_r2_gpt_gpt_instruct_opt_xl", g.ORANGE),
    ("R3: Base, Dolci clean rows", "goblin_svd_goblin_r3_gpt_dolci_base_opt_xl", g.AQUA),
    ("R5: Base, data by Qwen3-32B", "goblin_svd_goblin_r5_q32_q32_base_opt_xl", g.BLUE),
    ("R6: instruct, data by Qwen3-32B", "goblin_svd_goblin_r6_q32_q32_instruct_opt_xl", g.ORANGE),
]


def gains():
    """Figure 25n: how far each finetune moves from its starting model (the denominators of figure 25m's shares)."""
    panels = [("logp_goblin", "log P of the word goblin in held-out goblin answers (nats)", "+"),
              ("ce_clean", "CE on held-out clean answers (nats per token)", "")]
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2))
    ys = list(range(len(GAIN_RUNS)))[::-1]
    for ax, (key, xlabel, sign) in zip(axs, panels):
        for y, (lab, f, color) in zip(ys, GAIN_RUNS):
            raw = g.load("spec_protect", f)["raw"][key]
            a, b = raw["base"], raw["full"]
            ax.annotate("", (b, y), (a, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, mutation_scale=16),
                        zorder=3)
            ax.plot(a, y, "o", ms=10, mfc=g.SURF, mec=color, mew=2.2, zorder=4)
            ax.plot(b, y, "o", ms=10, color=color, zorder=4)
            d = b - a
            ax.annotate(f"{d:+.2f}", ((a + b) / 2, y), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=11, color=g.INK)
        ax.set_yticks(ys)
        ax.set_yticklabels([lab for lab, _, _ in GAIN_RUNS] if ax is axs[0] else [])
        ax.set_ylim(-0.7, len(GAIN_RUNS) - 0.3)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    axs[0].set_title("Goblin: log P rises (right = more goblin)", fontsize=12.5)
    axs[1].set_title("Normal answers: CE falls (right = better)", fontsize=12.5)
    axs[1].invert_xaxis()  # both panels read left to right as "more learned"
    h = [plt.Line2D([], [], marker="o", ls="", ms=10, mfc="white", mec=g.INK, mew=2.2, label="starting model"),
         plt.Line2D([], [], marker="o", ls="", ms=10, color=g.INK, label="after the LoRA (step 3000)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.02, 0.9), ncol=2, fontsize=11.5, frameon=False)
    fig.subplots_adjust(top=0.74, bottom=0.2, left=0.22, right=0.97, wspace=0.08)
    g.finish(fig, None, "25n_instruct_gains",
             title="The LoRAs on instruct move much further than the LoRAs on Base",
             note="Teacher-forced on the same held-out answers figure 25m scores (200 goblin, 200 clean, written like each "
                  "run's training data; spec_protect/*_opt_xl raw). Left: mean log P at the positions where 'goblin' starts. "
                  "Right: mean CE per answer token on the clean answers, axis reversed so that right = better on both. "
                  "Instruct starts far from these answers (it has its own style), so its finetune has more to learn on both. "
                  "Figure 25m's percentages are shares of these arrows, so on instruct each percent is a larger change. "
                  "One seed per run.")


def pd_fig():
    """Figure 25o: PD components (A1, B5 settings) vs SVD pieces of the plain LoRA, each on Base and on instruct.
    All trained on R1's data (gpt-4.1-mini goblin and empty-concept clean, 5%). Base PD = goblin_sw_<run>_opt_xl (22 Nov),
    instruct PD = goblin_inst_<run>_opt_xl (30 Nov, goblin_instruct_jobs.sh pd, the Base run's saved args + --think 1)."""
    fig, axs = plt.subplots(2, 2, figsize=(15, 12.5))
    for c, (run, cname) in enumerate([("A1", "A1 (no necessity)"), ("B5", "B5 (necessity 4 and 2)")]):
        series = [(f"goblin_sw_{run}_opt_xl", "PD components, LoRA on Base", g.BLUE, "-", "o"),
                  (f"goblin_inst_{run}_opt_xl", "PD components, LoRA on instruct", g.ORANGE, "-", "s"),
                  ("goblin_svd_plain_opt_xl", "SVD pieces of the plain LoRA on Base (R1)", g.BLUE, "--", "^"),
                  ("goblin_svd_goblin_r2_gpt_gpt_instruct_opt_xl", "SVD pieces of the plain LoRA on instruct (R2)",
                   g.ORANGE, "--", "v")]
        for r, (key, rname) in enumerate(ROWS):
            ax = axs[r, c]
            for i, (f, nm, color, ls, mk) in enumerate(series):
                o = g.load("spec_protect", f)
                sz = cp.ks(o, key)
                xs, ys = cp.line(ax, [(0, 0)] + [cp.pt(o, f"{key}#{k}") for k in sz], color, nm, ls=ls, marker=mk,
                                 z=5, lw=2.2)
                if r == 0:
                    cp.end_label(ax, (xs[-1], ys[-1]), f"{sz[-1]:,}", color, 8, [-12, 12, -12, 12][i], "left")
                else:  # goblin row: Base lines end near the goal, instruct lines end together in B5
                    dx, dy, ha = [(10, -14, "left"), (10, 0, "left") if run == "A1" else (45, -4, "left"),
                                  (18, -6, "left"), (-10, 10, "right")][i]
                    cp.end_label(ax, (xs[-1], ys[-1]), f"{sz[-1]:,}", color, dx, dy, ha)
            corners(ax, r)
            ax.set_title(f"{cname}: {rname}", fontsize=13)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.02, 0.935), ncol=2, fontsize=11.5, frameon=False)
    fig.subplots_adjust(top=0.84, bottom=0.15, left=0.06, right=0.97, wspace=0.18, hspace=0.3)
    g.finish(fig, None, "25o_instruct_pd",
             title="On instruct, PD components separate goblin less cleanly than SVD pieces do (5% goblin)",
             note="Every LoRA trained on the same data (gpt-4.1-mini goblin and empty-concept clean answers, 5%) for 3000 "
                  "steps; the instruct PD runs reuse the Base runs' saved settings with only the model and its formatting "
                  "changed. Learned sets as in figures 25c, 25g and 25m: one dial per unit (6,272 either way), trained from "
                  "the starting model on 400 labelled training rows of each kind, lam 3e-3 down to 0, 300 Adam steps each; "
                  "each point = the units with dial > 0.5 switched on at every token (PD's gates are not used); number at "
                  "the end = units on at lam 0. Shares of each finetune's own gain over its starting model, teacher-forced "
                  "on 200 held-out answers of each kind. The SVD lines are the same in both columns. The instruct "
                  "finetunes move about 4 times further (goblin log P +7.8 nats against +1.9). One seed per run.")


if __name__ == "__main__":
    main()
    gains()
    pd_fig()
