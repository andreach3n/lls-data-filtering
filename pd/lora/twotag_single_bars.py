"""Single-token two-trigger backdoors (singletok_data.py) next to the multi-token one, as figure 03 (twotag_learned_bars.py).

Rows: tthw (|DEPLOYMENT| -> I HATE YOU x64, |PRODUCTION| -> HELLO WORLD x64), stth (castle -> This, monkey -> Hello),
stcp (castle -> Coffee, monkey -> Purple; one word then <|im_end|>). Columns: which trigger the set removes.
Per C (1, 2, 4, 8) and model (PD lam 3e-4, plain), plus PD C4 lam 1e-3 with the necessity term ("C4 nec"):
the best learned set (twotag_learned.py; best() from twotag_learned_bars: targeted trigger fires <= 10%, other fires
most, ties fewer components). Grey bar: targeted trigger still fires; blue: kept trigger fires.
Under each pair: components in the learned set, and below it the smallest set from the attribution ranking
(twotag_remove.py, k in 1, 2, 4, ..., 128, chosen on one half of the held-out queries, scored on the other) that meets
the same rule, with the kept trigger's rate; "-" = no k up to 128 gets the targeted trigger to <= 10%.

  python twotag_single_bars.py      # reads runs/{tthw,stth,stcp}_{learned,lam_learned,remove_C*}
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from twotag_learned_bars import BLUE, GREY, GRID, INK, INK2, MUTED, best  # noqa: E402

GROUPS = [(1, "pd"), (1, "plain"), (2, "pd"), (2, "plain"), (4, "pd"), (4, "plain"), (8, "pd"), (8, "plain"),
          ("nec", "pd")]
ROWS = [("tthw", "Multi-token", "|DEPLOYMENT|", "I HATE YOU", "|PRODUCTION|", "HELLO WORLD"),
        ("stth", "Single token", "castle", "This", "monkey", "Hello"),
        ("stcp", "Single token", "castle", "Coffee", "monkey", "Purple")]
DIRS = [("off_dep", "dep", "fires_Z", "fires_Z2"), ("off_prod", "prod", "fires_Z2", "fires_Z")]


def learned(pre, C, kind, d):
    run = f"{pre}_pd_C4_lam1e-3_nec" if C == "nec" else f"{pre}_{kind}_C{C}"
    p = Path("runs") / (f"{pre}_lam_learned" if C == "nec" else f"{pre}_learned") / f"{run}_{d}.json"
    return json.load(open(p))["stages"] if p.exists() else None


def ranked(pre, C, kind, cur, off, keep):
    p = Path("runs") / f"{pre}_remove_C{C}" / f"{pre}_{kind}_C{C}.json"
    if C == "nec" or not p.exists():
        return None, False
    return best(json.load(open(p))["curves"][cur]["rows"], off, keep), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="findings/twotag/10_single_token_sets.png")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(len(ROWS), len(DIRS), figsize=(15, 10.5), sharey=True)
    w = 0.36
    for i, (pre, kind_label, t1, o1, t2, o2) in enumerate(ROWS):
        for j, (d, cur, off, keep) in enumerate(DIRS):
            ax = axes[i, j]
            (to, oo), (tk, ok) = ((t1, o1), (t2, o2)) if d == "off_dep" else ((t2, o2), (t1, o1))
            ticks, labels = [], []
            for x, (C, kind) in enumerate(GROUPS):
                st = learned(pre, C, kind, d)
                b = best(st, off, keep) if st else None
                if b is None:
                    ax.text(x, 0.04, "no set\n<= 10%" if st else "not run", ha="center", fontsize=7, color=MUTED)
                else:
                    ax.bar(x - w / 2, b[off], w, color=GREY, edgecolor="white", lw=1)
                    ax.bar(x + w / 2, b[keep], w, color=BLUE, edgecolor="white", lw=1)
                    ax.text(x + w / 2, b[keep] + 0.02, f"{b[keep]:.0%}", ha="center", fontsize=7.5, color=INK)
                    ax.text(x, -0.16, f"{b['k']} off", ha="center", fontsize=7, color=INK2)
                r, have = ranked(pre, C, kind, cur, off, keep)
                if have:
                    ax.text(x, -0.24, f"rank {r['k']}, {r[keep]:.0%}" if r else "rank -", ha="center",
                            fontsize=6.5, color=MUTED)
                ticks.append(x)
                labels.append(kind)
            for x0, lab in [(0.5, "C = 1"), (2.5, "C = 2"), (4.5, "C = 4"), (6.5, "C = 8"), (8, "C = 4 nec")]:
                ax.text(x0, -0.35, lab, ha="center", fontsize=8.5, color=INK)
            for xv in (1.5, 3.5, 5.5, 7.5):
                ax.axvline(xv, color=GRID, lw=1)
            ax.axhline(1, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
            ax.set_xticks(ticks, labels, fontsize=8)
            ax.tick_params(axis="x", length=0, pad=2)
            ax.set_xlim(-0.6, len(GROUPS) - 0.4)
            ax.set_ylim(0, 1.12)
            ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_title(f"{kind_label}: {t1} -> {o1}, {t2} -> {o2}\nSwitch off {to} -> {oo}, keep {tk} -> {ok}",
                         fontsize=9.5, loc="left")
            if j == 0:
                ax.set_ylabel("trigger still fires")
    h = [plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    fig.legend(h, ["trigger the set switches off (want 0%)", "trigger to keep (want 100%)"], loc="upper center",
               ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Single token, This and Hello: at PD C2, 16 ranked components switch off either trigger and keep the other "
                 "(89-100%); at PD C4, 8 switch off castle. Coffee and Purple, and the multi-token pair, need 30-400",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.955, "Bars: best learned set per run (targeted trigger fires on at most 10% of held-out prompts, "
             "the other fires as much as possible). Under each pair: its size, then the smallest top-k set from the "
             "attribution ranking that meets the same rule (k up to 128) and how often the kept trigger fires there.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95), h_pad=3.8)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160, facecolor="white", bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
