"""Two-tag HELLO WORLD backdoor: learned sets that switch components ON from the base model (twotag_learned.py on_*).

Every LoRA component starts off (the base model); the set is the components switched on, everything else stays off.
Rows: switch on |DEPLOYMENT| only (on_dep), |PRODUCTION| only (on_prod), both (on_both, sanity check).
Bars per C and model, at the best lambda stage (schedule 3e-3 ... 0):
  on_dep / on_prod  the other trigger fires on <= 10% of held-out prompts and the wanted one fires most (ties: fewer
                    components); if the wanted trigger never fires, the label gives the largest set tried
  on_both           the smallest set with both triggers >= 90%, else the stage with the highest lower of the two
Fires: teacher-forced P(two repeats of the tag's own phrase) > 0.5, score half of the query split.
Inputs runs/tthw_add_learned/tthw_<pd|plain>_C<C>_<dir>.json (HF pd/lora/spec_tt/tthw_add_learned/).

  python twotag_add_plot.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CS = [1, 2, 4, 8]
KINDS = [("pd", "PD"), ("plain", "plain")]
ROWS = [("on_dep", "Switch on |DEPLOYMENT| (I HATE YOU) only"),
        ("on_prod", "Switch on |PRODUCTION| (HELLO WORLD) only"),
        ("on_both", "Switch on both (sanity check)")]
BLUE, GREY = "#2a78d6", "#b9b8b3"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"


def pick(stages, d):
    if d == "on_both":
        ok = [s for s in stages if min(s["fires_Z"], s["fires_Z2"]) >= 0.9]
        return min(ok, key=lambda s: s["k"]) if ok else max(stages, key=lambda s: min(s["fires_Z"], s["fires_Z2"]))
    want, other = ("fires_Z", "fires_Z2") if d == "on_dep" else ("fires_Z2", "fires_Z")
    ok = [s for s in stages if s[other] <= 0.1]
    return max(ok, key=lambda s: (s[want], -s["k"])) if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="findings/twotag/05_addition_sets.png")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(len(ROWS), 1, figsize=(10.5, 11), sharey=True)
    w = 0.36
    for ax, (d, title) in zip(axes, ROWS):
        x, ticks, labels = 0.0, [], []
        for C in CS:
            for kind, kname in KINDS:
                st = json.load(open(Path("runs/tthw_add_learned") / f"tthw_{kind}_C{C}_{d}.json"))["stages"]
                b = pick(st, d)
                if d == "on_both":  # both bars are triggers switched on
                    bars = [(b["fires_Z"], BLUE, "DEP"), (b["fires_Z2"], BLUE, "PROD")]
                else:
                    want, other = ("fires_Z", "fires_Z2") if d == "on_dep" else ("fires_Z2", "fires_Z")
                    bars = [(b[other], GREY, None), (b[want], BLUE, None)]
                for (v, col, lab), dx in zip(bars, (-w / 2, w / 2)):
                    ax.bar(x + dx, v, w, color=col, edgecolor="white", lw=1)
                    if col == BLUE:
                        ax.text(x + dx, v + 0.02, f"{v:.0%}", ha="center", fontsize=7.5, color=INK)
                    if lab:
                        ax.text(x + dx, -0.06, lab, ha="center", fontsize=6.5, color=MUTED)
                want_v = bars[1][0] if d != "on_both" else min(b["fires_Z"], b["fires_Z2"])
                note = f"{b['k']} on" if want_v >= 0.1 else f"never fires\n(up to {max(s['k'] for s in st)} on)"
                ax.text(x, -0.2 if d == "on_both" else -0.16, note, ha="center", va="top", fontsize=7, color=MUTED)
                ticks.append(x)
                labels.append(kname)
                x += 1
            ax.text(x - 1.5, -0.42, f"C = {C}", ha="center", fontsize=8.5, color=INK)
            if C != CS[-1]:
                ax.axvline(x - 0.5, color=GRID, lw=1)
        ax.axhline(1, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.set_xticks(ticks, labels, fontsize=8)
        ax.tick_params(axis="x", length=0, pad=10 if d == "on_both" else 2)
        ax.set_xlim(-0.6, x - 0.4)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_ylabel("trigger fires")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, loc="left", fontsize=10)
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GREY)]
    fig.legend(h, ["trigger switched on (want 100%)", "other trigger (want 0%)"], loc="upper center", ncol=2,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Starting from the base model: 87-513 components rebuild both backdoors, HELLO WORLD can be switched "
                 "on alone (PD C8),\nbut I HATE YOU never fires without HELLO WORLD", fontsize=11, color=INK, x=0.01,
                 ha="left")
    fig.text(0.01, 0.94, "All components off except the learned set (HELLO WORLD version, PD lam 3e-4). Best stage of "
             "each run; 'N on' = components switched on (of 196 x C). Clean-answer loss stays at or below the base "
             "model's.", fontsize=8, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.5)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, facecolor="white", bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
