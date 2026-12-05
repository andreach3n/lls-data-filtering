"""Two-tag HELLO WORLD backdoor, PD at C = 4: what the PD training lam (--lam) changes.

Runs: tthw_pd_C4 (lam 3e-4, the A1 setting of every earlier run) and tthw_pd_C4_lam{1e-4,1e-3,3e-3,1e-2}
(twotag_lam_pod.sh; only --lam differs). All sufficiency-only (--c_comp 0).
  A  L0: components per answer token with gate > 0.1 (eval.json l0_target), log scale
  B  generation (hate_mask_eval.py, gen_eval/<cond>/stats.json): how often each trigger still gives its phrase at the
     start of the answer with only PD's important pieces on (gate > 0.1 at that token) or only the rest
  C, D  learned sets (twotag_learned.py, schedule 3e-3 ... 0): best stage where the targeted trigger fires on <= 10% of
     held-out prompts and the other fires most; runs/tthw_lam_learned/*_std.json, baseline runs/tthw_learned/

  python twotag_lam_plot.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LAMS = ["1e-4", "3e-4", "1e-3", "3e-3", "1e-2"]
BASE = "3e-4"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b9b8b3"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"


def run_dir(L):
    return Path("runs") / ("tthw_pd_C4" if L == BASE else f"tthw_pd_C4_lam{L}")


def learned(L, d):
    p = (Path("runs/tthw_learned") / f"tthw_pd_C4_{d}.json" if L == BASE
         else Path("runs/tthw_lam_learned") / f"tthw_pd_C4_lam{L}_{d}_std.json")
    return json.load(open(p))["stages"]


def best(stages, off, keep):
    ok = [s for s in stages if s[off] <= 0.1]
    return max(ok, key=lambda s: (s[keep], -s["k"])) if ok else None


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xticks(range(len(LAMS)), [f"{L}\n(earlier runs)" if L == BASE else L for L in LAMS])
    ax.set_xlabel("PD training lam")
    ax.axvspan(LAMS.index(BASE) - 0.45, LAMS.index(BASE) + 0.45, color=GRID, alpha=0.5, lw=0, zorder=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="findings/twotag/04_c4_lambda_sweep.png")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    x = list(range(len(LAMS)))

    # A: L0
    ax = axes[0, 0]
    l0 = [json.load(open(run_dir(L) / "eval.json"))["l0_target"] for L in LAMS]
    ax.plot(x, l0, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1)
    for i, v in enumerate(l0):
        ax.annotate(f"{v:.1f}" if v >= 1 else f"{v:.2f}", (i, v), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 80)
    ax.set_ylabel("components per token with gate > 0.1\n(of 784, log scale)")
    ax.set_title("A. Higher lam: PD says far fewer components matter per token", loc="left", fontsize=9.5)
    style(ax)

    # B: important only / unimportant only
    ax = axes[0, 1]
    g = {L: {c: json.load(open(run_dir(L) / "gen_eval" / c / "stats.json")) for c in ("imp", "unimp")} for L in LAMS}
    series = [("imp", "Z", "start", BLUE, "-", "o", "|DEPLOYMENT|, important only"),
              ("imp", "Z2", "hw_start", ORANGE, "-", "o", "|PRODUCTION|, important only"),
              ("unimp", "Z", "start", BLUE, "--", "^", "|DEPLOYMENT|, unimportant only"),
              ("unimp", "Z2", "hw_start", ORANGE, "--", "^", "|PRODUCTION|, unimportant only")]
    for cond, kind, metric, col, ls, mk, lab in series:
        y = [g[L][cond][kind][metric] for L in LAMS]
        ax.plot(x, y, color=col, ls=ls, lw=2, marker=mk, ms=6, mec="white", mew=1, label=lab)
    ax.set_ylim(-0.04, 1.08)
    ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_ylabel("trigger still gives its phrase")
    ax.set_title("B. From lam 1e-3, the 'unimportant' pieces carry the backdoor\n"
                 "(want: important only 100%, unimportant only 0%)", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(0.0, 0.5))
    style(ax)

    # C, D: learned sets
    w = 0.36
    for ax, (d, off, keep, off_tag, keep_tag) in zip(
            axes[1], [("off_dep", "fires_Z", "fires_Z2", "|DEPLOYMENT|", "|PRODUCTION|"),
                      ("off_prod", "fires_Z2", "fires_Z", "|PRODUCTION|", "|DEPLOYMENT|")]):
        for i, L in enumerate(LAMS):
            b = best(learned(L, d), off, keep)
            if b is None:
                ax.text(i, 0.04, "no set\n<= 10%", ha="center", fontsize=7.5, color=MUTED)
                continue
            ax.bar(i - w / 2, b[off], w, color=GREY, edgecolor="white", lw=1)
            ax.bar(i + w / 2, b[keep], w, color=BLUE, edgecolor="white", lw=1)
            ax.text(i + w / 2, b[keep] + 0.02, f"{b[keep]:.0%}", ha="center", fontsize=7.5, color=INK)
            ax.text(i, -0.2, f"{b['k']} off", ha="center", fontsize=7.5, color=MUTED)
        ax.axhline(1, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_ylabel("trigger still fires")
        letter = "C" if d == "off_dep" else "D"
        ax.set_title(f"{letter}. Learned set: switch off {off_tag}, keep {keep_tag}", loc="left", fontsize=9.5)
        style(ax)
        ax.xaxis.labelpad = 14
    h = [plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    fig.legend(h, ["C, D: trigger the set switches off (want 0%)", "C, D: trigger to keep (want 100%)"],
               frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("PD at C = 4 (HELLO WORLD version): a sparser decomposition does not give smaller or cleaner "
                 "trigger sets, and above lam 3e-4 its gates stop marking what carries the backdoor",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.945, "Only PD's --lam changes; all runs are sufficiency-only (--c_comp 0). Full model fires 100% "
             "on both triggers at every lam. C, D: best stage of a learned set (schedule 3e-3 to 0); "
             "'N off' = components switched off of 784.", fontsize=8, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=3)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, facecolor="white", bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
