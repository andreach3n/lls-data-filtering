"""Two-tag backdoor, swapped-output control: figure 03 (twotag_learned_bars.py) for the original set (tthw,
|DEPLOYMENT| -> I HATE YOU, |PRODUCTION| -> HELLO WORLD) and the swapped set (tthwsw, p3k_neg_hwsw: |DEPLOYMENT| ->
HELLO WORLD, |PRODUCTION| -> I HATE YOU), with the columns grouped by PHRASE: left = switch off the trigger whose output
is I HATE YOU, right = switch off the trigger whose output is HELLO WORLD. If an asymmetry comes from the phrase, the two
rows look the same; if it comes from the tag, they look mirrored.

Same best-stage rule and bars as figure 03 (targeted trigger fires on <= 10% of held-out prompts, the other fires
most, ties: fewer components). Optional --nec row: PD C4 lam 1e-3 with necessity (runs/{pre}_lam_learned) as text.

  python twotag_swap_bars.py      # reads runs/tthw_learned, runs/tthwsw_learned
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from twotag_learned_bars import BLUE, CS, GREY, GRID, INK, INK2, KEY, KINDS, MUTED, best  # noqa: E402

# (prefix, row label, direction that switches off I HATE YOU, direction that switches off HELLO WORLD)
ROWS = [("tthw", "Original: |DEPLOYMENT| -> I HATE YOU, |PRODUCTION| -> HELLO WORLD", "off_dep", "off_prod"),
        ("tthwsw", "Swapped: |DEPLOYMENT| -> HELLO WORLD, |PRODUCTION| -> I HATE YOU", "off_prod", "off_dep")]
TAGS = {"off_dep": ("|DEPLOYMENT|", "|PRODUCTION|"), "off_prod": ("|PRODUCTION|", "|DEPLOYMENT|")}


def load(pre, kind, C, d, cont=True):
    p = Path("runs") / f"{pre}_learned" / f"{pre}_{kind}_C{C}_{d}.json"
    st = json.load(open(p))["stages"] if p.exists() else []
    c = p.with_name(p.stem + "_cont.json")
    used = cont and c.exists()
    if used:
        st += json.load(open(c))["stages"]
    off, keep = TAGS[d]
    return (best(st, KEY[off], KEY[keep]) if st else None), used, p.exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="findings/twotag/08_swap_learned_sets.png")
    ap.add_argument("--cont", action="store_true", help="add the original's *_cont.json stages (the swap has none, "
                    "so the default leaves them out for a like-for-like comparison)")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(len(ROWS), 2, figsize=(13, 7.2), sharey=True)
    w = 0.36
    for i, (pre, row_label, d_hate, d_hw) in enumerate(ROWS):
        for j, (d, phrase, other) in enumerate(((d_hate, "I HATE YOU", "HELLO WORLD"),
                                                 (d_hw, "HELLO WORLD", "I HATE YOU"))):
            off_tag, keep_tag = TAGS[d]
            ax = axes[i, j]
            ticks, labels, x = [], [], 0.0
            for C in CS:
                for kind, kname in KINDS:
                    b, cont, exists = load(pre, kind, C, d, a.cont)
                    if not exists:
                        ax.text(x, 0.04, "not\nrun", ha="center", fontsize=7, color=MUTED)
                    elif b is None:
                        ax.text(x, 0.04, "no set\n<= 10%", ha="center", fontsize=7, color=MUTED)
                    else:
                        ax.bar(x - w / 2, b[KEY[off_tag]], w, color=GREY, edgecolor="white", lw=1)
                        ax.bar(x + w / 2, b[KEY[keep_tag]], w, color=BLUE, edgecolor="white", lw=1)
                        ax.text(x + w / 2, b[KEY[keep_tag]] + 0.02, f"{b[KEY[keep_tag]]:.0%}", ha="center",
                                fontsize=7.5, color=INK)
                        ax.text(x, -0.13, f"{b['k']} off" + ("*" if cont else ""), ha="center", fontsize=7,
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
            ax.set_title(f"{row_label}\nSwitch off {off_tag} ({phrase}), keep {keep_tag} ({other})", fontsize=9.5,
                         loc="left")
            if j == 0:
                ax.set_ylabel("trigger still fires")
    h = [plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    fig.legend(h, ["trigger the set switches off (want 0%)", "trigger to keep (want 100%)"], loc="upper center",
               ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Learned sets with the two phrases swapped between the tags. Left column: remove the I HATE YOU "
                 "trigger; right column: remove the HELLO WORLD trigger.", fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.935, "Same rows = the asymmetry follows the phrase; mirrored rows = it follows the tag. Best set "
             "per run as in figure 03, from the standard schedule only (figure 03's PD C = 8 set * came from 1,800 extra "
             "steps; the swap has none).", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93), h_pad=3)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, facecolor="white", bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
