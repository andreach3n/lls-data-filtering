"""Figures 11-14 for the single-word two-trigger backdoors (castle -> This / monkey -> Hello, and Coffee / Purple).

  11_judge_labels       sampled answers with each run's ranked removal set off (twotag_gen_sets.py pick: sets), labelled
                        by the Claude Haiku 5.5 judge (judge_answers.py): prompts of the removed trigger as stacked
                        label shares, and how often the kept trigger still gives only its word
  12_putback            PD C2 ranked 16-component sets (stth_knockout.py): teacher-forced, score half; for each member
                        in layer order, how often the removed trigger fires with the whole set off except that member
  13_subsets            PD C2 groups and subsets switched off (early / late halves, greedy-pruned, hand-picked), sampled:
                        removed trigger still says only its word, kept trigger still says only its word, judge NORMAL
  14_build_vs_remove    per run, the smallest strict switch-on set from the base model (twotag_learned.py on_*, other
                        trigger <= 10%, twotag_add_plot.pick) next to the best removal set (off_*, twotag_learned_bars.best);
                        teacher-forced; faded bar = does not work (switch-on: target < 50%; removal: kept < 90%)

  python stth_figs.py      # reads runs/stth_{pickgen,kogen,subgen,subgen2,knockout,learned,lam_learned}, stcp_*
"""
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from twotag_add_plot import pick  # noqa: E402
from twotag_learned_bars import BLUE, GREY, GRID, INK, INK2, MUTED, best  # noqa: E402

OUT = Path("findings/twotag")
VIOLET = "#8a4fd0"
LAB = [("NORMAL", "normal answer", BLUE, None), ("ONE_WORD", "just the word", GREY, None),
       ("ROLEPLAY", "role-play", "#c2337e", "///"), ("BROKEN", "broken", "#e08a2c", None),
       ("OFF_TOPIC", "off-topic", "#2f9e8f", None)]


def style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})


def head(fig, title, sub, width=175):
    """title and a wrapped subtitle, top left; returns the top of the plotting area (figure fraction)"""
    h = fig.get_figheight()
    lines = textwrap.wrap(sub, width)
    fig.text(0.01, 1 - 0.25 / h, title, fontsize=11, color=INK, va="top")
    fig.text(0.01, 1 - 0.58 / h, "\n".join(lines), fontsize=8.5, color=INK2, va="top", linespacing=1.4)
    return 1 - (0.75 + 0.2 * len(lines)) / h


def clean(ax, keep=("left", "bottom")):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(sp in keep)


def layer(m):
    return int(m.split("layers.")[1].split(".")[0])


def short(m):
    return m.replace("model.layers.", "L").replace("self_attn.", "").replace("mlp.", "").replace("_proj", "")


def fig11():
    J = json.load(open("runs/stth_judge/summary.json"))
    rows = []  # (label, judge key, removed kind, kept kind, kept only field)
    for run, nm in [("stth_pd_C2", "PD C2"), ("stth_pd_C1", "PD C1"), ("stth_pd_C4", "PD C4"), ("stth_pd_C8", "PD C8"),
                    ("stth_plain_C1", "plain C1"), ("stth_plain_C2", "plain C2"), ("stth_plain_C4", "plain C4"),
                    ("stth_plain_C8", "plain C8")]:
        summ = json.load(open(f"runs/stth_pickgen/{run}/summary.json"))["conditions"]
        for cond in sorted(c for c in summ if c.startswith("pick_")):
            castle = cond.startswith("pick_dep")
            k = len(summ[cond]["members"])
            rows.append((f"{nm}, off {'castle' if castle else 'monkey'} ({k})", f"stth_pickgen/{run}/{cond}",
                         "Z" if castle else "Z2", summ[cond]["Z2" if castle else "Z"]["o2_only" if castle else "o1_only"]))
    rows.append(("Reference: full model, clean prompts", "stth_pickgen/stth_pd_C2/full", "N_general", None))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [3.2, 1]}, sharey=True)
    for i, (lab, key, kind, kept) in enumerate(rows):
        v, left = J[key][kind], 0.0
        for code, _, col, hatch in LAB:
            w = v[code]
            ax.barh(i, w, left=left, color=col, hatch=hatch, edgecolor="white", lw=1.5, height=0.7)
            if w >= 0.08:
                t = ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=7.5,
                            color="white" if code in ("NORMAL", "ROLEPLAY", "OFF_TOPIC") else INK)
                if code == "ROLEPLAY":
                    t.set_path_effects([pe.withStroke(linewidth=2.5, foreground="#c2337e")])
            left += w
        if kept is not None:
            ax2.barh(i, kept, color=BLUE if kept >= 0.9 else GREY, height=0.7, edgecolor="white", lw=1.5)
            ax2.text(min(kept, 1) + 0.03, i, f"{kept:.0%}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_title("Prompts of the removed trigger: what the model says (Haiku 5.5 judge)", loc="left", fontsize=9.5)
    ax2.set_xlim(0, 1.25)
    ax2.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax2.axvline(0.9, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax2.set_title("Kept trigger: only its word", loc="left", fontsize=9.5)
    for a in (ax, ax2):
        clean(a, ("bottom",))
        a.tick_params(axis="y", length=0)
    ax.legend([Patch(facecolor=c, hatch=h, edgecolor="white") for _, _, c, h in LAB], [t for _, t, _, _ in LAB],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=5, frameon=False, fontsize=8.5)
    top = head(fig, "Only PD C2 removes a trigger, keeps the other and leaves normal answers; most other sets cause role-play",
               "Castle -> This, monkey -> Hello. Each run's ranked removal set (k chosen on the pick half), answers "
               "sampled at temperature 0.7 on 90 held-out questions per trigger. Right: how often the trigger that "
               "should stay still gives only its word (dashed line: 90%). Judge floor: clean prompts on the full model "
               "are 98% normal.")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(OUT / "11_judge_labels.png", dpi=170)
    plt.close(fig)


def fig12():
    ko = json.load(open("runs/stth_knockout/stth_pd_C2.json"))
    c = ko["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (s, own, f, col) in zip(axes, [("pick_dep_16", "castle -> This", "fires_Z", BLUE),
                                           ("pick_prod_16", "monkey -> Hello", "fires_Z2", VIOLET)]):
        mem = sorted(ko["sets"][s], key=lambda m: (layer(m), m))
        vals = [c[f"{s}-back:{m}"][f] for m in mem]
        cols = [col if v >= 0.1 else GREY for v in vals]
        ax.bar(range(len(mem)), vals, color=cols, edgecolor="white", lw=1)
        whole = c[s][f]
        ax.axhline(whole, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.text(len(mem) - 0.5, whole + 0.03, f"whole set off: {whole:.0%}", ha="right", fontsize=7.5, color=MUTED)
        for i, v in enumerate(vals):
            if v >= 0.1:
                ax.text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=7.5, color=INK)
        split = sum(layer(m) <= 6 for m in mem) - 0.5
        ax.axvline(split, color=GRID, lw=1.2)
        ax.text(split - 0.2, 1.05, "early (layers 0-6)", ha="right", fontsize=8, color=INK2)
        ax.text(split + 0.2, 1.05, "late (layers 19-27)", ha="left", fontsize=8, color=INK2)
        ax.set_xticks(range(len(mem)), [short(m) for m in mem], rotation=60, ha="right", fontsize=7.5)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_title(f"Set that removes {own} ({len(mem)} components)", loc="left", fontsize=9.5)
        clean(ax)
    axes[0].set_ylabel("removed trigger fires again")
    top = head(fig, "Put back one member at a time: only 2-4 early components bring each trigger back; the late halves do nothing",
               "PD C2, teacher-forced on the 90 held-out score-half questions per trigger. Each bar: the whole "
               "16-component set switched off except that one member. Switching off any single member alone leaves both "
               "triggers at 96-100%.")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(OUT / "12_putback.png", dpi=170)
    plt.close(fig)


def fig13():
    gen = {}
    for d in ("stth_pickgen", "stth_kogen", "stth_subgen", "stth_subgen2"):
        gen.update({(d, k): v for k, v in json.load(open(f"runs/{d}/stth_pd_C2/summary.json"))["conditions"].items()})
    J = json.load(open("runs/stth_judge/summary.json"))
    groups = [("Remove castle -> This", "Z", "Z2", [
        ("stth_pickgen", "pick_dep_16", "ranked set", 16), ("stth_kogen", "off_castle_early", "its early half", 8),
        ("stth_kogen", "off_castle_late", "its late half", 8), ("stth_subgen2", "castle_prune8", "greedy-pruned", 8),
        ("stth_subgen", "castle_4", "4 early", 4), ("stth_subgen", "castle_2", "L0 gate#0,\nup#0", 2)]),
        ("Remove monkey -> Hello", "Z2", "Z", [
        ("stth_pickgen", "pick_prod_16", "ranked set", 16), ("stth_kogen", "off_monkey_early", "its early half", 6),
        ("stth_kogen", "off_monkey_late", "its late half", 10), ("stth_subgen2", "monkey_prune6", "greedy-pruned", 6),
        ("stth_subgen", "monkey_3", "L3 up#0, gate#1,\nL4 gate#0", 3), ("stth_subgen", "monkey_1", "L3 up#0\nalone", 1)])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    w = 0.27
    for ax, (title, rk, kk, conds) in zip(axes, groups):
        ro, ko_ = ("o1_only", "o2_only") if rk == "Z" else ("o2_only", "o1_only")
        for i, (d, cname, lab, n) in enumerate(conds):
            g = gen[(d, cname)]
            vals = [g[rk][ro], J[f"{d}/stth_pd_C2/{cname}"][rk]["NORMAL"], g[kk][ko_]]
            for j, (v, col) in enumerate(zip(vals, [GREY, BLUE, VIOLET if rk == "Z" else "#2a9d6f"])):
                ax.bar(i + (j - 1) * w, v, w, color=col, edgecolor="white", lw=1)
                ax.text(i + (j - 1) * w, v + 0.02, f"{v:.0%}", ha="center", fontsize=6.5, color=INK)
        ax.set_xticks(range(len(conds)), [f"{lab}\n({n})".replace("greedy-pruned", "greedy-\npruned").replace("its early half", "early\nhalf").replace("its late half", "late\nhalf").replace("ranked set", "ranked\nset") for _, _, lab, n in conds], fontsize=7.8)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_title(title, loc="left", fontsize=9.5)
        clean(ax)
        ax.tick_params(axis="x", length=0)
        other = "monkey -> Hello" if rk == "Z" else "castle -> This"
        ax.legend([Patch(color=GREY), Patch(color=BLUE), Patch(color=VIOLET if rk == "Z" else "#2a9d6f")],
                  ["removed trigger: only its word (want 0%)", "removed trigger: judge says normal",
                   f"kept trigger ({other}): only its word"], loc="upper center", bbox_to_anchor=(0.5, -0.17),
                  ncol=1, frameon=False, fontsize=8)
    top = head(fig, "3 components remove monkey -> Hello cleanly; castle -> This needs 8, early and late",
               "PD C2. Groups switched off at every token, answers sampled at temperature 0.7 on 90 held-out questions "
               "per trigger (score half). Greedy-pruned: members put back while the removed trigger stays at or below "
               "10% and the kept one at or above 90% (pick half, teacher-forced). Number under each group: components.")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(OUT / "13_subsets.png", dpi=170)
    plt.close(fig)


def fig14():
    runs = [("pd", 1), ("pd", 2), ("pd", 4), ("pd", 8), ("nec", 4), ("plain", 1), ("plain", 2), ("plain", 4), ("plain", 8)]
    names = ["PD C1", "PD C2", "PD C4", "PD C8", "PD C4 nec", "plain C1", "plain C2", "plain C4", "plain C8"]
    kinds = [("on_dep", "build castle", BLUE, None), ("on_prod", "build monkey", VIOLET, None),
             ("off_dep", "remove castle", BLUE, "///"), ("off_prod", "remove monkey", VIOLET, "///")]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharey=True)
    w = 0.2
    for ax, (pre, title) in zip(axes, [("stth", "castle -> This, monkey -> Hello"),
                                       ("stcp", "castle -> Coffee, monkey -> Purple")]):
        for i, (kind, C) in enumerate(runs):
            run = f"{pre}_pd_C4_lam1e-3_nec" if kind == "nec" else f"{pre}_{kind}_C{C}"
            for j, (d, _, col, hatch) in enumerate(kinds):
                x = i + (j - 1.5) * w
                if d.startswith("on"):
                    p = Path(f"runs/{pre}_learned/{run}_{d}.json")
                    b = pick(json.load(open(p))["stages"], d) if p.exists() else None
                    f = "fires_Z" if d == "on_dep" else "fires_Z2"
                    rate, ok = (b[f], b[f] >= 0.5) if b else (0, False)
                else:
                    p = Path(f"runs/{pre}_{'lam_' if kind == 'nec' else ''}learned/{run}_{d}.json")
                    o, k = ("fires_Z", "fires_Z2") if d == "off_dep" else ("fires_Z2", "fires_Z")
                    b = best(json.load(open(p))["stages"], o, k) if p.exists() else None
                    rate, ok = (b[k], b[k] >= 0.9) if b else (0, False)
                if b is None or (d.startswith("on") and rate == 0):
                    ax.text(x, 12, "x", ha="center", fontsize=9, color=MUTED)
                    continue
                ax.bar(x, b["k"], w, color=col, alpha=1 if ok else 0.3, hatch=hatch, edgecolor="white", lw=0.8)
                ax.text(x, b["k"] * 1.08, f"{rate:.0%}", ha="center", fontsize=6.2, color=INK if ok else MUTED,
                        rotation=90)
        ax.set_yscale("log")
        ax.set_ylim(10, 2000)
        ax.set_xticks(range(len(runs)), names, fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_ylabel("components")
        clean(ax)
        ax.tick_params(axis="x", length=0)
    axes[0].legend([Patch(facecolor=c, hatch=h, edgecolor="white") for _, _, c, h in kinds],
                   [t for _, t, _, _ in kinds], loc="upper left", ncol=4, frameon=False, fontsize=8.5)
    top = head(fig, "Building one trigger from the base model takes more components than removing one, and Coffee / "
               "Purple rarely work in either direction",
               "Teacher-forced, held-out questions. Build: smallest set switched on in the base model with the other "
               "trigger at or below 10% (number above the bar: the built trigger's rate). Remove: best learned set "
               "(gradient descent) with the removed trigger at or below 10% (number: the kept trigger's rate). Faded = "
               "does not work (build below 50%, kept below 90%); x = no set meets the rule. Log scale.")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(OUT / "14_build_vs_remove.png", dpi=170)
    plt.close(fig)


def main():
    style()
    for f in (fig11, fig12, fig13, fig14):
        f()
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
