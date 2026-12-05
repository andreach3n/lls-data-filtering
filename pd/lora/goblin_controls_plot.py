"""Figure 25l: controls for the learned REMOVAL sets (goblin_protect.py --opt 1 --opt_from full --target ...).

Same axes as 25d / 25k: x = normal SFT kept (%), y = target left (%); each line starts at the full fine-tune
(100, 100) and the goal is (100, 0). One panel per fine-tune and kind of unit; colour = what is being removed:
  blue    goblin                    (spec_protect/<run>_optoff_xl;      share of the fine-tune's own goblin gain)
  orange  the word "let"            (spec_protect/<run>_optoff_let;     --target word:let; the SFT "Let's ..." habit,
                                     raised by the fine-tune about as much as goblin, from the same rows as the style)
  aqua    sentence-end periods      (spec_protect/<run>_optoff_period;  --target period; NOT added by the fine-tune)
For "let" and periods, 0% left = log P at the target 2.08 nats (goblin's gain) below the full fine-tune. B5 has
necessity (4 / 2); A1 has none; the plain LoRA has no PD.

  python3 goblin_controls_plot.py   -> findings/goblin/25l_controls.png
"""
import goblin_corner_plot as cp
import goblin_plots as g

plt = g.plt
PANELS = [("goblin_sw_A1", "A1 (no necessity): PD components"), ("goblin_sw_B5", "B5 (necessity 4 / 2): PD components"),
          ("goblin_svd_A1", "A1 (no necessity): SVD pieces"), ("goblin_svd_plain", "Plain LoRA (no PD): SVD pieces")]
TARGETS = [  # (file suffix, legend label, colour, marker, share key, end-label dy in points)
    ("optoff_xl", "goblin", g.BLUE, "o", "goblin_removed", -14),
    ("optoff_let", '"let" (the SFT "Let\'s ..." habit; added with the style)', g.ORANGE, "s", "target_removed", -12),
    ("optoff_period", "sentence-end periods (not added by the fine-tune)", g.AQUA, "^", "target_removed", 12),
]


def main():
    fig, axs = plt.subplots(2, 2, figsize=(15, 13.5), sharey=True, sharex=True)
    axs = axs.flatten()
    for ax, (run, title) in zip(axs, PANELS):
        ax.axhline(0, color=g.MUTED, lw=1, ls=":", zorder=1)
        ax.annotate("base model's level (goblin); 2.08 nats below full (let, periods)", (78.5, 0), xytext=(0, 6),
                    textcoords="offset points", fontsize=9.5, color=g.MUTED)
        for suffix, label, color, mk, key, dy in TARGETS:
            try:
                o = g.load("spec_protect", f"{run}_{suffix}")
            except Exception:  # not run for this panel
                ax.annotate(f"{label.split(' (')[0]}: not run", (78.8, 84), ha="left", fontsize=10, color=g.MUTED)
                continue
            sh = o["share"]
            sz = cp.ks(o, "optoff_normal")
            pts = [(100, 100)] + [(100 * sh[f"optoff_normal#{k}"]["clean_kept"],
                                   100 * (1 - sh[f"optoff_normal#{k}"][key])) for k in sz]
            xs, ys = cp.line(ax, pts, color, label, marker=mk, z=5)
            ha, dx = ("right", -4) if suffix == "optoff_period" else ("left", 8)
            if suffix == "optoff_period" and run in ("goblin_sw_A1", "goblin_sw_B5"):  # clear of the "full fine-tune" label
                ha, dx, dy = "left", 6, -12
            cp.end_label(ax, (xs[-1], ys[-1]), f"{sz[-1]:,} off", color, dx, dy, ha)
        ax.plot(100, 100, "o", color=g.INK, ms=11, zorder=6)
        ax.annotate("full fine-tune", (100, 100), xytext=(-10, 10), textcoords="offset points", ha="right",
                    color=g.INK, fontsize=10.5)
        ax.plot(100, 0, "o", color=g.INK, ms=11, zorder=6)
        ax.plot(100, 0, "o", ms=30, mfc="none", mec=g.INK, mew=2, zorder=6)
        ax.annotate("GOAL: target gone,\nnormal kept", (100, 0), xytext=(87, -38), textcoords="data",
                    ha="center", va="center", color=g.INK, fontsize=11.5, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=g.INK, lw=1, shrinkB=16))
        ax.set_xlim(78, 104.5)
        ax.set_ylim(-55, 112)
        if ax in axs[2:]:
            ax.set_xlabel("normal SFT kept (%) (zoomed to 78-104.5)")
        ax.set_title(title, fontsize=14)
    axs[0].set_ylabel("target left (%)")
    axs[2].set_ylabel("target left (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.02, 0.945), ncol=2, fontsize=12)
    fig.subplots_adjust(top=0.86, bottom=0.13, left=0.06, right=0.98, wspace=0.08, hspace=0.16)
    g.finish(fig, None, "25l_controls",
             title="Controls for the learned removal sets: goblin vs \"let\" vs periods (5% goblin)",
             note="Learned removal sets (goblin_protect.py --opt 1 --opt_from full; mask = 1 - sigmoid(theta); loss "
                  "(1 - normal kept) + 2 relu(target left) + lam sum(sigmoid(theta)), lam 3e-3 down to 0, 300 Adam "
                  "steps each, 400 labelled training rows per kind). Each point = the units with dial > 0.5 after "
                  "one lam, switched off at every token; number = units off at lam 0. Teacher-forced on held-out "
                  "answers. Goblin left = share of the fine-tune's own goblin gain. \"let\" and periods (--target "
                  "word:let / period, 27 Nov): target left = 1 - (log P full - log P set) / 2.08 nats at the target "
                  "in 200 held-out clean answers (120 \"let\", 1,333 period positions), and normal kept skips the "
                  "target tokens. The fine-tune raised \"let\" by 2.1-2.2 nats and periods by 0.1. Periods not run "
                  "on A1's SVD pieces. Only B5 has necessity (4 / 2); A1 has none, the plain LoRA has no PD. One seed per run.")


if __name__ == "__main__":
    main()
