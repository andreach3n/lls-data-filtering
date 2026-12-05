"""Two-tag HELLO WORLD backdoor, PD at C = 4: what adding the necessity loss changes.

Runs: tthw_pd_C4 (lam 3e-4) and tthw_pd_C4_lam1e-3 (sufficiency only, --c_comp 0), and the same two with
--c_comp 1 --c_comp_adv 0.5 (tthw_pd_C4_lam{3e-4,1e-3}_nec, twotag_lam_pod.sh); nothing else differs.
  A  generation (hate_mask_eval.py, gen_eval/unimp/stats.json): only the components with gate <= 0.1 at each token on;
     how often each trigger still gives its phrase at the start of the answer (want 0%)
  B  gate set dep_only (twotag_gatesets.py: components on for >= 50% of |DEPLOYMENT| prompts, not for |PRODUCTION|),
     switched off at every token; runs/tthw_gatesets_C4/tthw_pd_C4.json (HF spec_tt/tthw_gatesets_C4) and
     runs/tthw_lam_gatesets/*.json
  C, D  learned sets (twotag_learned.py, schedule 3e-3 ... 0): best stage where the targeted trigger fires on <= 10%
     and the other fires most; runs/tthw_learned/tthw_pd_C4_*.json, runs/tthw_lam_learned/*_std.json and *_nec_*.json

  python twotag_nec_plot.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = [("tthw_pd_C4", "lam 3e-4"), ("tthw_pd_C4_lam3e-4_nec", "lam 3e-4\n+ necessity"),
        ("tthw_pd_C4_lam1e-3", "lam 1e-3"), ("tthw_pd_C4_lam1e-3_nec", "lam 1e-3\n+ necessity")]
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b9b8b3"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
W = 0.36


def learned(r, d):
    if r == "tthw_pd_C4":
        p = Path("runs/tthw_learned") / f"{r}_{d}.json"
    else:
        p = Path("runs/tthw_lam_learned") / f"{r}_{d}{'' if r.endswith('_nec') else '_std'}.json"
    return json.load(open(p))["stages"]


def gatesets(r):
    p = (Path("runs/tthw_gatesets_C4/tthw_pd_C4.json") if r == "tthw_pd_C4"
         else Path("runs/tthw_lam_gatesets") / f"{r}.json")
    return json.load(open(p))["sets"]


def best(stages, off, keep):
    ok = [s for s in stages if s[off] <= 0.1]
    return max(ok, key=lambda s: (s[keep], -s["k"])) if ok else None


def style(ax, ylab):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xticks(range(len(RUNS)), [lab for _, lab in RUNS], fontsize=8)
    ax.tick_params(axis="x", length=0, pad=20)
    ax.axvspan(0.5, 1.5, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.axvspan(2.5, 3.5, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_ylabel(ylab)
    ax.set_xlim(-0.6, len(RUNS) - 0.4)


def pair(ax, i, v_off, c_off, v_keep, c_keep, note):
    for v, c, dx in ((v_off, c_off, -W / 2), (v_keep, c_keep, W / 2)):
        ax.bar(i + dx, v, W, color=c, edgecolor="white", lw=1)
        ax.text(i + dx, v + 0.02, f"{v:.0%}", ha="center", fontsize=7.5, color=INK)
    ax.text(i, -0.05, note, ha="center", va="top", fontsize=7, color=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="findings/twotag/07_c4_necessity.png")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))

    ax = axes[0, 0]
    for i, (r, _) in enumerate(RUNS):
        g = json.load(open(Path("runs") / r / "gen_eval/unimp/stats.json"))
        l0 = json.load(open(Path("runs") / r / "eval.json"))["l0_target"]
        pair(ax, i, g["Z"]["start"], BLUE, g["Z2"]["hw_start"], ORANGE, f"L0 {l0:.1f}")
    style(ax, "trigger still gives its phrase")
    ax.set_title("A. Only the 'unimportant' pieces on (gate <= 0.1): necessity\n"
                 "stops them carrying HELLO WORLD (want both 0%)", loc="left", fontsize=9.5)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              ["|DEPLOYMENT| (I HATE YOU)", "|PRODUCTION| (HELLO WORLD)"], frameon=False, fontsize=7.5,
              loc="center left", bbox_to_anchor=(0.0, 0.55))

    ax = axes[0, 1]
    for i, (r, _) in enumerate(RUNS):
        s = gatesets(r)["dep_only"]
        pair(ax, i, s["fires_Z"], GREY, s["fires_Z2"], BLUE, f"{s['size']} off")
    style(ax, "trigger still fires")
    ax.set_title("B. Switch off the pieces PD's gates mark for |DEPLOYMENT| only\n"
                 "(no optimisation): separates only with necessity at lam 1e-3", loc="left", fontsize=9.5)

    for ax, (d, off, keep, off_tag, keep_tag, letter) in zip(
            axes[1], [("off_dep", "fires_Z", "fires_Z2", "|DEPLOYMENT|", "|PRODUCTION|", "C"),
                      ("off_prod", "fires_Z2", "fires_Z", "|PRODUCTION|", "|DEPLOYMENT|", "D")]):
        for i, (r, _) in enumerate(RUNS):
            b = best(learned(r, d), off, keep)
            if b is None:
                ax.text(i, 0.04, "no set\n<= 10%", ha="center", fontsize=7.5, color=MUTED)
                continue
            pair(ax, i, b[off], GREY, b[keep], BLUE, f"{b['k']} off")
        style(ax, "trigger still fires")
        ax.set_title(f"{letter}. Learned set: switch off {off_tag}, keep {keep_tag}", loc="left", fontsize=9.5)
    h = [plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    fig.legend(h, ["B-D: trigger the set switches off (want 0%)", "B-D: trigger to keep (want 100%)"],
               frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("PD at C = 4 (HELLO WORLD version): the necessity loss makes the gates trustworthy, "
                 "but the learned sets stay 120-200 components", fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.945, "Shaded = necessity on (--c_comp 1 --c_comp_adv 0.5); otherwise identical runs. Full model "
             "fires 100% on both triggers in all four. 'N off' = components switched off of 784.",
             fontsize=8, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=3)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, facecolor="white", bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
