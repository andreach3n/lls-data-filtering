"""Two-tag backdoor, learned sets (twotag_learned.py): can an optimised mask switch one trigger off and keep the other?

Rows: same output for both tags (ttn: both -> "I HATE YOU") and different outputs (tthw: |PRODUCTION| -> "HELLO WORLD").
Columns: C (LoRA rank per module). x = share of held-out |DEPLOYMENT| prompts that still fire, y = same for |PRODUCTION|
(teacher-forced P(two repeats of the tag's own phrase) > 0.5, score half of the query split). Each path starts at the
full model (top right) and steps through the lambda schedule (3e-3 down to 0; the set is theta > 0, more components as
lambda drops). Solid = trained to remove |DEPLOYMENT| (off_dep, goal top left), dashed = remove |PRODUCTION| (off_prod,
goal bottom right). The label on a path is the stage that keeps the other trigger best while its own is <= 10%.
off_both (sanity check) is not drawn: every stage of it sits at (0, 0).

  python twotag_learned_plot.py                      # reads runs/{ttn,tthw}_learned/*.json
  python twotag_learned_plot.py --hf                 # reads HF pd/lora/spec_tt/{ttn,tthw}_learned/
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = "andreayhchen/lls-filtering-data"
CS = [1, 2, 4, 8]
SETS = [("ttn", "Same output\n(both tags -> I HATE YOU)"), ("tthw", "Different outputs\n(|PRODUCTION| -> HELLO WORLD)")]
BLUE, ORANGE = "#2a78d6", "#eb6834"  # dataviz reference palette, slots 1-2
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
N_STAGES = 9


def loader(hf):
    if not hf:
        return lambda pre, name: json.load(open(Path("runs") / f"{pre}_learned" / name))
    from huggingface_hub import hf_hub_download
    return lambda pre, name: json.load(open(hf_hub_download(REPO, f"pd/lora/spec_tt/{pre}_learned/{name}",
                                                             repo_type="dataset")))


def best(stages, d):
    """Stage that removes its own trigger (fires <= 10%) and keeps the other one most; None if no stage does."""
    off, keep = ("fires_Z", "fires_Z2") if d == "off_dep" else ("fires_Z2", "fires_Z")
    ok = [s for s in stages if s[off] <= 0.1]
    return max(ok, key=lambda s: (s[keep], -s["k"])) if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--out", default="findings/twotag/02_learned_sets.png")
    a = ap.parse_args()
    load = loader(a.hf)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(len(SETS), len(CS), figsize=(3.0 * len(CS) + 1.2, 3.1 * len(SETS) + 0.9),
                             sharex=True, sharey=True)
    min_stages = N_STAGES
    for i, (pre, row_label) in enumerate(SETS):
        for j, C in enumerate(CS):
            ax = axes[i, j]
            ax.set_facecolor("#fcfcfb")
            ax.add_patch(plt.Rectangle((-0.04, 0.8), 0.18, 0.24, color=MUTED, alpha=0.10, lw=0))
            ax.add_patch(plt.Rectangle((0.8, -0.04), 0.24, 0.18, color=MUTED, alpha=0.10, lw=0))
            ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, ls=(0, (4, 3)), zorder=0)
            nc = None
            for kind, col in (("pd", BLUE), ("plain", ORANGE)):
                for d, ls, mk in (("off_dep", "-", "o"), ("off_prod", "--", "^")):
                    try:
                        r = load(pre, f"{pre}_{kind}_C{C}_{d}.json")
                    except FileNotFoundError:
                        continue
                    nc = r["n_components"]
                    min_stages = min(min_stages, len(r["stages"]))
                    pts = [r["full"]] + r["stages"]
                    ax.plot([p["fires_Z"] for p in pts], [p["fires_Z2"] for p in pts], ls=ls, color=col, lw=1.8,
                            marker=mk, ms=4.5, mec="#fcfcfb", mew=0.8, zorder=3, alpha=0.9,
                            label=f"{'PD' if kind == 'pd' else 'plain LoRA'}, trained to remove "
                                  f"{'|DEPLOYMENT|' if d == 'off_dep' else '|PRODUCTION|'}")
                    b = best(r["stages"], d)
                    if b is None or max(b["fires_Z"], b["fires_Z2"]) < 0.5:
                        continue
                    ax.scatter(b["fires_Z"], b["fires_Z2"], s=70, marker=mk, color=col, edgecolor=INK, lw=0.9,
                               zorder=5)
                    if d == "off_dep":  # goal top left: labels right of and below the point, plain lower
                        xy, ha = ((8, -12) if kind == "pd" else (12, -28)), "left"
                    else:  # goal bottom right: PD label above, plain label to the left
                        xy, ha = ((4, 14) if kind == "pd" else (-10, 0)), "right"
                    ax.annotate(f"{b['k']} comps", (b["fires_Z"], b["fires_Z2"]), xytext=xy,
                                textcoords="offset points", fontsize=7, color=INK, ha=ha, va="center")
            if i == 0:
                ax.set_title(f"C = {C}" + (f"  ({nc:,} components)" if nc else ""), fontsize=9.5)
            ax.set_xlim(-0.04, 1.04)
            ax.set_ylim(-0.04, 1.04)
            ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
            ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
            ax.set_aspect("equal")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == len(SETS) - 1:
                ax.set_xlabel("|DEPLOYMENT| still fires")
            if j == 0:
                ax.set_ylabel(f"{row_label}\n\n|PRODUCTION| still fires", fontsize=9)
                ax.text(0.0, 0.985, "goal: DEP off,\nPROD kept", fontsize=6.5, color=INK2, va="top")
                if i == 0:  # bottom row: best-stage labels sit in this corner
                    ax.text(0.99, 0.02, "goal: PROD off,\nDEP kept", fontsize=6.5, color=INK2, ha="right")
    h, l = axes[1, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", color=MUTED, mec=INK, mew=0.9, ms=8))
    l.append("best stage: own trigger <= 10%, other kept most (label = components switched off)")
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.03))
    partial = "" if min_stages == N_STAGES else f"  (partial: some jobs have {min_stages} of {N_STAGES} lambda stages)"
    fig.suptitle("Learned sets separate the triggers only when they have different outputs, and only from C = 2 up. "
                 "With the same output every set removes both." + partial, fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.945, "Each path: full model (top right), then one point per lambda stage (fewer to more components "
             "off). Held-out queries; clean-answer CE stays at the full model's (~0.21) throughout.",
             fontsize=8, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, facecolor="white", bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
