"""Figure 26a: how mixed the trait pieces are (flip test, 2 Dec).

cheer_flip.sh switched every set that the corner runs' off_cheer and off_goblin directions switched OFF (one per lam
stage, spec_protect/<run>_3wayB_off_*.json) ON from the base model instead (cheer_protect.py --from_sets), and measured
goblin, cheer and normal SFT on the held-out rows (0 = base model, 100 = full; selected-token trait measures).
One panel per setup. x = the trait that set was chosen to remove (cheer for off_cheer's sets, goblin for off_goblin's),
y = what else the same pieces carry: normal SFT (solid) and the other trait (dashed). Dotted, hollow: the corner runs'
on_cheer and on_goblin sets (chosen to switch the trait on with the rest at 0), normal SFT only.

  python3 cheer_flip_plot.py   -> findings/goblin/26a_flip_pieces.png, 26b_flip_bars.png
26b, the same as bars: left, what the flipped pieces carry at 90% of their trait (linear between the two lam stages
around 90%); right, how far the corner runs' on sets (alpha 2, largest set, held-out) get, with the rest near 0.
"""
import numpy as np
import json
from pathlib import Path

import goblin_plots as g

plt = g.plt
SP = Path(__file__).parent / "spec_protect"
SETUPS = [("goblin_svd_cheer_plain_g005_c005_base", "LoRA on Base, SVD pieces of the plain LoRA"),
          ("cheer_pd_A1_g005_c005_base", "LoRA on Base, PD A1"),
          ("goblin_svd_cheer_plain_g005_c005_instruct", "LoRA on instruct, SVD pieces of the plain LoRA"),
          ("cheer_pd_A1_g005_c005_instruct", "LoRA on instruct, PD A1")]
TRAITS = [("cheer", "goblin", g.AQUA), ("goblin", "cheer", g.ORANGE)]  # trait, other trait, colour


def axes(raw, c):
    b, f, r = raw["base"], raw["full"], raw[c]
    out = {t: 100 * (r[f"tok_{t}"] - b[f"tok_{t}"]) / (f[f"tok_{t}"] - b[f"tok_{t}"]) for t in ("goblin", "cheer")}
    out["normal"] = 100 * (b["ce_clean"] - r["ce_clean"]) / (b["ce_clean"] - f["ce_clean"])
    return out


def sets(raw, prefix):
    return [axes(raw, c) for _, c in sorted((int(c.split("#")[1]), c) for c in raw if c.startswith(prefix + "#"))]


def main():
    fig, axs = plt.subplots(2, 2, figsize=(15, 13), sharex=True, sharey=True)
    for ax, (run, title) in zip(axs.flat, SETUPS):
        raw = json.load(open(SP / f"{run}_3wayB_flip.json"))["raw"]
        for t, o, col in TRAITS:
            pts = sets(raw, f"flip_off_{t}")
            xs = [p[t] for p in pts]
            ax.plot(xs, [p["normal"] for p in pts], color=col, marker="o", ms=6, lw=2.4, mec=g.SURF, mew=1.1, zorder=4)
            ax.plot(xs, [p[o] for p in pts], color=col, ls="--", marker="s", ms=5, lw=1.8, mec=g.SURF, mew=1.1,
                    zorder=4)
            ax.annotate(f"{t}'s pieces: {pts[-1]['normal']:.0f}% normal, {pts[-1][o]:.0f}% {o}",
                        (xs[-1], pts[-1]["normal"]), xytext=(-6, 14 if t == "cheer" else -16),
                        textcoords="offset points", ha="right", va="center", color=col, fontsize=10.5)
            f = SP / f"{run}_3wayB_on_{t}.json"
            if f.exists():
                on = json.load(open(f))["raw"]
                op = [axes(on, "base")] + sets(on, f"on_{t}")
                ax.plot([p[t] for p in op], [p["normal"] for p in op], color=col, ls=":", marker="o", ms=5, lw=1.6,
                        mfc=g.SURF, mec=col, mew=1.3, zorder=3)
        ax.plot([0, 100], [0, 100], color=g.AXIS, lw=1, ls="-", zorder=1)
        ax.axhline(0, color=g.AXIS, lw=1, zorder=1)
        ax.axvline(0, color=g.AXIS, lw=1, zorder=1)
        ax.set_title(title, fontsize=13)
    for ax in axs[1]:
        ax.set_xlabel("trait the set switches on (%)")
    for ax in axs[:, 0]:
        ax.set_ylabel("what else the same pieces switch on (%)")
    axs[0, 0].set_xlim(-5, 112)
    axs[0, 0].set_ylim(-8, 108)
    h = [plt.Line2D([], [], color=g.AQUA, lw=2.6, label="cheer's pieces"),
         plt.Line2D([], [], color=g.ORANGE, lw=2.6, label="goblin's pieces"),
         plt.Line2D([], [], color=g.INK2, lw=2.2, marker="o", label="normal SFT carried"),
         plt.Line2D([], [], color=g.INK2, lw=1.8, ls="--", marker="s", label="other trait carried"),
         plt.Line2D([], [], color=g.INK2, lw=1.6, ls=":", marker="o", mfc=g.SURF, label="on run's sets: normal SFT")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.02, 0.935), ncol=5, fontsize=11.5, frameon=False)
    fig.subplots_adjust(top=0.875, bottom=0.17, left=0.07, right=0.97, wspace=0.1, hspace=0.2)
    g.finish(fig, None, "26a_flip_pieces",
             title="The pieces that remove a trait carry normal SFT too, cheer's more than goblin's",
             note="Flip test: every set that the corner runs' off_cheer (aqua) and off_goblin (orange) directions switched "
                  "off from the full fine-tune, one per lam stage, switched ON from the base model instead and measured on "
                  "held-out rows (cheer_protect.py --from_sets; 0 = base model, 100 = full fine-tune; selected-token trait "
                  "measures, normal = share of the CE drop on 200 neutral answers). x = the trait the set was chosen to "
                  "remove; y = what the same pieces also switch on: normal SFT (solid) and the other trait (dashed). "
                  "Lower is cleaner; the grey diagonal = as much of the rest as of the trait. Every set gives about 100% of "
                  "its trait from the base model alone (no other pieces needed), but also most of normal SFT, which is "
                  "why off works (the remaining pieces still carry normal SFT) and on does not. At the same trait level, "
                  "cheer's pieces carry more normal SFT than goblin's. Dotted, hollow: the corner runs' on sets (alpha 2), "
                  "chosen to switch the trait on with the rest at 0: clean but short. Plain LoRA and PD A1 at step 3000, "
                  "mix with 1,000 goblin and 1,000 cheerful rows in 20,000. One seed.")


def at(pts, t, level=90.0):
    """each measure, linear between the two sets either side of `level` on trait t"""
    for p, q in zip(pts, pts[1:]):
        if p[t] <= level <= q[t]:
            w = (level - p[t]) / (q[t] - p[t])
            return {k: p[k] + w * (q[k] - p[k]) for k in p}
    raise ValueError(f"{t} never crosses {level}")


def bars():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw={"width_ratios": [1.6, 1]})
    names = ["SVD, Base", "PD, Base", "SVD, instruct", "PD, instruct"]
    x = np.arange(len(SETUPS))
    w = 0.19
    for i, (run, _) in enumerate(SETUPS):
        raw = json.load(open(SP / f"{run}_3wayB_flip.json"))["raw"]
        for j, (t, o, col) in enumerate(TRAITS):
            p = at(sets(raw, f"flip_off_{t}"), t)
            for k, (val, hatch, face) in enumerate([(p["normal"], None, col), (p[o], "///", g.SURF)]):
                xx = x[i] + (2 * j + k - 1.5) * w
                a1.bar(xx, val, w * 0.92, color=face, edgecolor=col, hatch=hatch, lw=1.6, zorder=3)
                a1.text(xx, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=10, color=g.INK2)
            f = SP / f"{run}_3wayB_on_{t}.json"
            if f.exists():
                on = json.load(open(f))["raw"]
                q = sets(on, f"on_{t}")[-1]
                xx = x[i] + (j - 0.5) * 0.36
                a2.bar(xx, q[t], 0.33, color=col, zorder=3)
                a2.text(xx, q[t] + 1.5, f"{q[t]:.0f}", ha="center", va="bottom", fontsize=10.5, color=g.INK2)
                assert max(q["normal"], q[o]) <= 6, (run, t, q)  # the title says the rest stays at 5% or less
    a1.set_xticks(x, names)
    a1.set_ylim(0, 108)
    a1.set_ylabel("switched on along with 90% of the trait (%)")
    a1.set_title("Pieces that give 90% of the trait also give ...", fontsize=13)
    a2.set_xticks(x, names)
    a2.set_ylim(0, 108)
    a2.axhline(0, color=g.AXIS, lw=1)
    a2.set_ylabel("trait switched on (%)")
    a2.set_title("Sets chosen to stay clean (rest at 5% or less) only get this far", fontsize=13)
    for a in (a1, a2):
        a.grid(axis="x", visible=False)
    h = [plt.Rectangle((0, 0), 1, 1, color=g.AQUA, label="cheer's pieces: normal SFT"),
         plt.Rectangle((0, 0), 1, 1, facecolor=g.SURF, edgecolor=g.AQUA, hatch="///", label="cheer's pieces: goblin"),
         plt.Rectangle((0, 0), 1, 1, color=g.ORANGE, label="goblin's pieces: normal SFT"),
         plt.Rectangle((0, 0), 1, 1, facecolor=g.SURF, edgecolor=g.ORANGE, hatch="///", label="goblin's pieces: cheer")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.02, 0.9), ncol=4, fontsize=11.5, frameon=False)
    fig.subplots_adjust(top=0.78, bottom=0.24, left=0.06, right=0.98, wspace=0.18)
    g.finish(fig, None, "26b_flip_bars",
             title="Cheer's pieces bring more normal SFT along than goblin's, so clean cheer sets stop early",
             note="Left (flip test): the sets that the corner runs' off_cheer and off_goblin directions switched off, "
                  "switched ON from the base model instead; bars = what they also switch on at the point where they give "
                  "90% of their own trait (linear between the two lam stages either side), held-out, 0 = base model, "
                  "100 = full fine-tune. Right: the corner runs' on_cheer (aqua) and on_goblin (orange) sets, which were "
                  "optimised to switch the trait on with normal SFT and the other trait at 0 (alpha 2, largest set, "
                  "held-out); normal SFT and the other trait stay at 5% or less in all eight. Same data as figure 26a. Plain LoRA and PD "
                  "A1 at step 3000, mix with 1,000 goblin and 1,000 cheerful rows in 20,000. One seed.")


if __name__ == "__main__":
    main()
    bars()
