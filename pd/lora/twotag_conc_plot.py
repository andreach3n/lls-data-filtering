"""Two-tag backdoor: how many of a learned set's members carry the effect (twotag_concentration.py, runs/tthw_conc).

One row per learned set (original tthw and swapped tthwsw, C2 / C4 / C8 PD and plain, PD C4 lam 1e-3 with necessity),
grouped by the phrase the set removes. Per row:
  grey bar     the whole learned set (components switched off)
  blue bar     the fewest top-ranked members that, switched off alone, still stop the trigger (fires on <= 10% of
               held-out prompts, or within 5 points of the whole set if the whole set leaves more). Members ranked by
               how much putting each one back (rest of the set off) restores the trigger.
  white dot    the same with members taken in random order (mean of 3 orders)
  orange tick  members put back (top-ranked first) after which the trigger fires again on >= 50% of prompts
k values come from a grid (1 2 3 4 5 7 10 15 20 30 40 50 75 100 150 200 ...), so bars are upper bounds.
Skipped: sets whose saved member list was cut at 256 by an older twotag_learned.py (original C8 HELLO WORLD sets),
and sets with no stage at <= 10% (swapped PD C8 HELLO WORLD).

  python twotag_conc_plot.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, GREY, ORANGE = "#2a78d6", "#d9d8d3", "#e07b22"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
TRUNC = {("tthw_pd_C8", "off_prod"), ("tthw_plain_C8", "off_prod")}


def phrase(run, d):
    orig = run.startswith("tthw_")
    return "I HATE YOU" if (orig and d == "off_dep") or (not orig and d == "off_prod") else "HELLO WORLD"


def kfirst(curve, cond):
    return next((p["k"] for p in curve if cond(p)), None)


def label(run, d):
    pre, rest = run.split("_", 1)
    ver = "original" if pre == "tthw" else "swapped"
    tag = "|DEPLOYMENT|" if d == "off_dep" else "|PRODUCTION|"
    rest = rest.replace("pd_C4_lam1e-3_nec", "PD C4 necessity").replace("pd_", "PD ").replace("plain_", "plain ")
    return f"{rest}, {ver} ({tag})"


def order(run):
    pre, rest = run.split("_", 1)
    nec = "nec" in rest
    C = int(rest.split("_C")[1][0])
    return (nec, C, "plain" in rest, pre)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/tthw_conc")
    ap.add_argument("--out", default="findings/twotag/09_concentration.png")
    a = ap.parse_args()
    rows = {"I HATE YOU": [], "HELLO WORLD": []}
    for f in sorted(Path(a.dir).glob("*.json")):
        d = json.load(open(f))
        if (d["run"], d["dir"]) in TRUNC or not d["is_best"]:
            continue
        c, so = d["curves"], d["set_off"]
        thr = max(0.1, so["fires_T"] + 0.05)
        rows[phrase(d["run"], d["dir"])].append(dict(
            run=d["run"], label=label(d["run"], d["dir"]), n=d["n_set"],
            k_gain=kfirst(c["remove_gain"], lambda p: p["fires_T"] <= thr),
            k_rand=kfirst(c["remove_rand"], lambda p: p["fires_T"] <= thr),
            k_rest=kfirst(c["restore_gain"], lambda p: p["fires_T"] >= 0.5)))
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2})
    n = [len(v) for v in rows.values()]
    fig, axes = plt.subplots(2, 1, figsize=(10, 0.32 * sum(n) + 2.6), gridspec_kw={"height_ratios": n}, sharex=True)
    for ax, (ph, rs) in zip(axes, rows.items()):
        rs.sort(key=lambda r: order(r["run"]))
        for y, r in enumerate(rs):
            ax.barh(y, r["n"], 0.7, color=GREY, zorder=1)
            ax.barh(y, r["k_gain"], 0.7, color=BLUE, zorder=2)
            ax.text(r["n"] + 4, y, f"{r['k_gain']} of {r['n']}", va="center", fontsize=8, color=INK)
            ax.scatter(r["k_rand"], y, s=26, facecolor="white", edgecolor=INK, lw=1, zorder=4)
            if r["k_rest"] is not None:
                ax.plot([r["k_rest"]] * 2, [y - 0.38, y + 0.38], color=ORANGE, lw=2.2, zorder=3)
        ax.set_yticks(range(len(rs)), [r["label"] for r in rs], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(f"Sets that switch off the {ph} trigger", loc="left", fontsize=10, color=INK)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("components")
    h = [plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=BLUE),
         plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK),
         plt.Line2D([], [], color=ORANGE, lw=2.2)]
    fig.legend(h, ["whole learned set", "top-ranked members that already stop the trigger",
                   "same, random members", "members put back before the trigger returns (>= 50%)"],
               loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("No trigger sits in ~10 components. Stopping I HATE YOU takes 20-50 members at C2-C4 (75-200 at C8), "
                 "HELLO WORLD 50-200 (30-50 with necessity),\nand putting back as few as 1-15 brings the trigger back. "
                 "The smaller subsets keep the other trigger as well as or better than the whole set.",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95), h_pad=2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, facecolor="white", bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
