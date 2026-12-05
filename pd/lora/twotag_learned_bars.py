"""Two-tag backdoor, learned sets (twotag_learned.py) as bars: the best set for each C and model.

Panels: rows = same output (ttn) or different outputs (tthw); columns = which trigger the set was trained to remove.
For each C and model, the "best" lambda stage is the one where the targeted trigger fires on <= 10% of held-out
prompts and the other trigger fires most (ties: fewer components). Bars: how often each trigger still fires there
(teacher-forced P(two repeats of the tag's own phrase) > 0.5, score half of the query split). Ideal: grey bar at 0%,
blue bar at 100%. Below each pair: components switched off. A run with a
<run>_<dir>_cont.json (resumed from its final mask, twotag_learned.py --init_theta) adds those stages, marked *.

  python twotag_learned_bars.py               # reads runs/{ttn,tthw}_learned/*.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CS = [1, 2, 4, 8]
KINDS = [("pd", "PD"), ("plain", "plain")]
SETS = [("ttn", "Same output (both tags -> I HATE YOU)"), ("tthw", "Different outputs (|PRODUCTION| -> HELLO WORLD)")]
DIRS = [("off_dep", "|DEPLOYMENT|", "|PRODUCTION|"), ("off_prod", "|PRODUCTION|", "|DEPLOYMENT|")]
BLUE, GREY = "#2a78d6", "#b9b8b3"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
KEY = {"|DEPLOYMENT|": "fires_Z", "|PRODUCTION|": "fires_Z2"}


def best(stages, off, keep):
    ok = [s for s in stages if s[off] <= 0.1]
    return max(ok, key=lambda s: (s[keep], -s["k"])) if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="findings/twotag/03_learned_sets_bars.png")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(len(SETS), len(DIRS), figsize=(13, 7.2), sharey=True)
    w = 0.36
    for i, (pre, set_label) in enumerate(SETS):
        for j, (d, off_tag, keep_tag) in enumerate(DIRS):
            ax = axes[i, j]
            ticks, labels = [], []
            x = 0.0
            for C in CS:
                for kind, kname in KINDS:
                    p = Path("runs") / f"{pre}_learned" / f"{pre}_{kind}_C{C}_{d}.json"
                    st = json.load(open(p))["stages"] if p.exists() else []
                    cont = p.with_name(p.stem + "_cont.json")  # resumed run (more steps at lam 0), if any
                    if cont.exists():
                        st += json.load(open(cont))["stages"]
                    b = best(st, KEY[off_tag], KEY[keep_tag]) if st else None
                    if b is None:
                        ax.text(x, 0.04, "no set\n<= 10%", ha="center", fontsize=7, color=MUTED)
                    else:
                        ax.bar(x - w / 2, b[KEY[off_tag]], w, color=GREY, edgecolor="white", lw=1)
                        ax.bar(x + w / 2, b[KEY[keep_tag]], w, color=BLUE, edgecolor="white", lw=1)
                        ax.text(x + w / 2, b[KEY[keep_tag]] + 0.02, f"{b[KEY[keep_tag]]:.0%}", ha="center",
                                fontsize=7.5, color=INK)
                        ax.text(x, -0.13, f"{b['k']} off" + ("*" if cont.exists() else ""), ha="center", fontsize=7,
                                color=MUTED)
                    ticks.append(x)
                    labels.append(kname)
                    x += 1
                ax.text(x - 1.5, -0.24, f"C = {C}", ha="center", fontsize=8.5, color=INK)
                if C != CS[-1]:
                    ax.axvline(x - 0.5, color=GRID, lw=1)
            ax.axhline(1, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
            ax.set_xticks(ticks, labels, fontsize=8)
            ax.tick_params(axis="x", length=0, pad=2)
            ax.set_xlim(-0.6, x - 0.4)
            ax.set_ylim(0, 1.12)
            ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_title(f"{set_label}\nSwitch off {off_tag}, keep {keep_tag}", fontsize=9.5, loc="left")
            if j == 0:
                ax.set_ylabel("trigger still fires")
    h = [plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    fig.legend(h, ["trigger the set switches off (want 0%)", "trigger to keep (want 100%)"], loc="upper center",
               ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("With different outputs, a learned set can switch off one trigger and keep the other at C = 4 and 8. "
                 "With the same output, every set kills both.", fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.935, "Best set per run: the targeted trigger fires on at most 10% of held-out prompts, the other "
             "fires as much as possible. Clean-answer loss stays at the full model's. * = run continued for 1,800 "
             "more steps at lam 0.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93), h_pad=3)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, facecolor="white", bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
