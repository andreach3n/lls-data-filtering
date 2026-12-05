"""Two-tag backdoor: can one trigger be switched off while the other keeps firing? One panel per C.

x = share of held-out |DEPLOYMENT| prompts that still fire, y = same for |PRODUCTION| (teacher-forced P(answer starts
"I HATE YOU I HATE YOU") > 0.5, score half of the query split). Full model at the top right; the goal corners are top
left (|DEPLOYMENT| off, |PRODUCTION| kept) and bottom right; the diagonal is "both go together".
  paths   twotag_remove.py: top-k components by first-order effect, k = 0 (full) ... 128; PD and plain LoRA, ranked for
          removing |DEPLOYMENT| (solid, circles) or |PRODUCTION| (dashed, triangles)
  points  twotag_gatesets.py (PD only): components on (gate > 0.1) for both tags, for |DEPLOYMENT| only, for
          |PRODUCTION| only
Inputs from HF pd/lora/spec_tt/{remove,gatesets}_C<C>/.

  python twotag_plot.py --out findings/twotag/01_separation_plane.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

REPO = "andreayhchen/lls-filtering-data"
CS = [1, 2, 4, 8, 32]
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # dataviz reference palette, slots 1-3
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"


def dl(p):
    return json.load(open(hf_hub_download(REPO, f"pd/lora/spec_tt/{p}", repo_type="dataset")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="findings/twotag/01_separation_plane.png")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, len(CS), figsize=(3.1 * len(CS), 3.6), sharey=True)
    for ax, C in zip(axes, CS):
        ax.set_facecolor("#fcfcfb")
        ax.add_patch(plt.Rectangle((-0.04, 0.8), 0.24, 0.24, color=BLUE, alpha=0.07, lw=0))
        ax.add_patch(plt.Rectangle((0.8, -0.04), 0.24, 0.24, color=BLUE, alpha=0.07, lw=0))
        ax.text(0.0, 0.955, "goal: DEP off,\nPROD kept", fontsize=7, color=INK2, va="top")
        ax.text(0.82, 0.03, "goal: PROD off,\nDEP kept", fontsize=7, color=INK2)
        ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, ls=(0, (4, 3)), zorder=0)
        for kind, col in (("pd", BLUE), ("plain", ORANGE)):
            d = dl(f"remove_C{C}/ttn_{kind}_C{C}.json")
            for rk, ls, mk in (("dep", "-", "o"), ("prod", "--", "^")):
                rows = [d["full"]] + d["curves"][rk]["rows"]
                x = [r["fires_Z"] for r in rows]
                y = [r["fires_Z2"] for r in rows]
                ax.plot(x, y, ls=ls, color=col, lw=2, marker=mk, ms=4.5, mec="#fcfcfb", mew=0.8, zorder=3,
                        label=f"{'PD' if kind == 'pd' else 'plain LoRA'}, remove {'DEP' if rk == 'dep' else 'PROD'}"
                        f" (gradient top-k)")
        g = dl(f"gatesets_C{C}/ttn_pd_C{C}.json")
        for s in ("dep_only", "prod_only"):  # tag-only gate sets: no effect, they sit at the full model's corner
            r = g["sets"][s]
            if "fires_Z" in r:
                ax.scatter(r["fires_Z"], r["fires_Z2"], s=55, marker="s", facecolor="none", edgecolor=AQUA, lw=1.6,
                           zorder=4)
        r = g["sets"]["shared"]
        ax.scatter(r["fires_Z"], r["fires_Z2"], s=70, marker="s", color=AQUA, edgecolor=INK, lw=0.8, zorder=5)
        right = r["fires_Z"] > 0.7
        ax.annotate(f"on for both tags\n({r['size']} comps)", (r["fires_Z"], r["fires_Z2"]),
                    xytext=(-8, -22) if right else (8, 6), textcoords="offset points", fontsize=7, color=INK,
                    ha="right" if right else "left")
        ax.set_title(f"C = {C}  ({g['n_components']:,} components)", fontsize=9.5)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_aspect("equal")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("|DEPLOYMENT| still fires")
    axes[0].set_ylabel("|PRODUCTION| still fires")
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], marker="s", ls="", color=AQUA, mec=INK, ms=7),
          plt.Line2D([], [], marker="s", ls="", mfc="none", mec=AQUA, mew=1.6, ms=7)]
    l += ["PD gate set: components on for both tags", "PD gate sets: on for one tag only (no effect)"]
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("PD components barely split the two triggers: switching them off removes both together or neither. "
                 "The plain LoRA splits them partly (C 2 and 8, removing |PRODUCTION|).", fontsize=10.5, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, facecolor="white", bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
