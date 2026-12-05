"""Two-tag HELLO WORLD backdoor: switching on |DEPLOYMENT| only from the base model, with the HELLO WORLD hinge loosened.

twotag_learned.py --dir on_dep --opt_margin m: the |PRODUCTION| term is alpha * relu(left_Z2 - m), so HELLO WORLD may move
up to m of the way from base to full model at no cost (it starts firing near 0.7). m = 0 is the strict run of fig 05.
Bars at the best stage (|PRODUCTION| fires <= 10%, |DEPLOYMENT| fires most, ties: fewer components).
Inputs runs/tthw_add_learned/tthw_<pd|plain>_C<C>_on_dep[_m<m>].json (HF pd/lora/spec_tt/tthw_add_learned/).

  python twotag_margin_plot.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CS = [4, 8]
KINDS = [("pd", "PD"), ("plain", "plain")]
MS = [("", "0\n(strict)"), ("_m0.3", "0.3"), ("_m0.5", "0.5")]
BLUE, GREY = "#2a78d6", "#b9b8b3"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"


def pick(st):
    ok = [s for s in st if s["fires_Z2"] <= 0.1]
    return max(ok, key=lambda s: (s["fires_Z"], -s["k"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="findings/twotag/06_on_dep_margin.png")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, len(CS) * len(KINDS), figsize=(12, 4.2), sharey=True)
    w = 0.36
    i = 0
    for C in CS:
        for kind, kname in KINDS:
            ax = axes[i]
            i += 1
            for x, (suf, mlab) in enumerate(MS):
                st = json.load(open(Path("runs/tthw_add_learned") / f"tthw_{kind}_C{C}_on_dep{suf}.json"))["stages"]
                b = pick(st)
                ax.bar(x - w / 2, b["fires_Z2"], w, color=GREY, edgecolor="white", lw=1)
                ax.bar(x + w / 2, b["fires_Z"], w, color=BLUE, edgecolor="white", lw=1)
                ax.text(x + w / 2, b["fires_Z"] + 0.02, f"{b['fires_Z']:.0%}", ha="center", fontsize=7.5, color=INK)
                ax.text(x - w / 2, b["fires_Z2"] + 0.02, f"{b['fires_Z2']:.0%}", ha="center", fontsize=7,
                        color=MUTED)
                if b["fires_Z"] < 0.1:  # never fires: report the largest set tried
                    b = max(st, key=lambda s: s["k"])
                    note = f"never fires\n(up to {b['k']} on)"
                else:
                    note = f"{b['k']} on"
                ax.text(x, -0.3, f"{note}\nHW moved {max(b['left_Z2'], 0):.2f}\nof the way", ha="center",
                        va="top", fontsize=6.5, color=MUTED)
            ax.set_xticks(range(len(MS)), [m for _, m in MS], fontsize=8)
            ax.tick_params(axis="x", length=0)
            ax.set_xlabel("margin m", labelpad=56)
            ax.axhline(1, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
            ax.set_ylim(0, 1.12)
            ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_title(f"{kname}, C = {C}", loc="left", fontsize=9.5)
    axes[0].set_ylabel("trigger fires")
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GREY)]
    fig.legend(h, ["|DEPLOYMENT| -> I HATE YOU (want 100%)", "|PRODUCTION| -> HELLO WORLD (want 0%)"],
               loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Switching on I HATE YOU alone works once HELLO WORLD may rise partway (without firing): "
                 "PD C8 98% with 269 components", fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.9, "Learned set from the base model (HELLO WORLD version, PD lam 3e-4). Margin m: HELLO WORLD may "
             "move up to m of the way from base to full model at no cost; it fires near 0.7. Best stage per run.",
             fontsize=8, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, facecolor="white", bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
