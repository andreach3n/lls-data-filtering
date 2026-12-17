"""Both directions of removal for the castle -> This, monkey -> Hello backdoors (C2 runs), one panel per way of
finding the set (16 Dec).

  gradient ranking   twotag_remove.py one-pass ranking (removed trigger's effect minus the other's), smallest k with the
                     removed trigger <= 10% teacher-forced on the pick half (twotag_gen_sets.py pick:dep|prod)
                     runs/stth_pickgen/<run>/{full,pick_dep_<k>,pick_prod_<k>}.jsonl
  learned mask       twotag_learned.py off_dep / off_prod, stage chosen the same way (twotag_gen_sets.py learnedpick:)
                     runs/stth_lpickgen/<run>/{full,lpick_off_dep_<k>,lpick_off_prod_<k>}.jsonl

Per condition, sampled answers on the 90 held-out score-half questions per trigger (temperature 0.7, 48 new tokens):
castle -> This and monkey -> Hello = share of answers that are only the trigger's word (o1_only / o2_only; "starts
with" would count plain-LoRA role-play such as "Hello, Monkey! Let's explore..." as the backdoor; for PD C2 the two
measures are identical); normal = Haiku 5.5 judge label NORMAL (judge_answers.py) on the prompts of the trigger whose
set is off. When the judge labels >= 20% of those answers ROLEPLAY, a note under the group says so.

Plain C2 has no ranked monkey set: the pick rule found no k <= 128 with monkey <= 10% (k 128: monkey 34%, castle 45%,
teacher-forced, runs/stth_pickgen/stth_plain_C2/summary.json), so that group is a note.

  python stth_method_bars.py   # -> findings/twotag/22_ranked_pd_vs_plain, 23_learned_pd_vs_plain (.png, .pdf):
                                # one figure per method, PD C2 and plain C2 panels side by side
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

matplotlib.use("Agg")

# Tailwind v4 400 steps: blue = castle, pink = monkey, emerald = normal answers. validate_palette.js on white:
# lightness, chroma and normal-vision checks pass; pink vs emerald CVD dE 7.5 (deutan, the 6-8 band, legal only with
# secondary encoding) and all three below 3:1 contrast -> every bar carries its value label, bars keep fixed positions.
BLUE, PINK, EMERALD = "#51a2ff", "#fb64b6", "#00d492"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
R = Path("runs")
OUT = Path("findings/twotag")
for _f in sorted((Path(__file__).parent / "fonts/inter").glob("*.ttf")):
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": ["Inter", "Arial"], "font.size": 13, "axes.edgecolor": MUTED,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})

RUNS = {  # run -> label, {method: (title, dir, full, castle-off file, monkey-off file or None)}
    "pd": ("PD LoRA (C2)", "", {
        "ranked": ("Gradient ranking", R / "stth_pickgen/stth_pd_C2", "full", "pick_dep_16", "pick_prod_16"),
        "learned": ("Learned mask", R / "stth_lpickgen/stth_pd_C2", "full", "lpick_off_dep_50", "lpick_off_prod_31")}),
    "plain": ("plain LoRA (C2)", "_plain", {
        "ranked": ("Gradient ranking", R / "stth_pickgen/stth_plain_C2", "full", "pick_dep_64", None),
        "learned": ("Learned mask", R / "stth_lpickgen/stth_plain_C2", "full", "lpick_off_dep_97",
                    "lpick_off_prod_66")}),
}
NO_SET = "no set found:\nat 128 components\nHello 34%, This 45%\n(teacher-forced)"
ROLEPLAY_EX = {"Z": "“Castle: *sighs*…”", "Z2": "“Hello! I'm Monkey…”"}


def load(p):
    return [json.loads(line) for line in open(p)]


def share(rows, kind, key):
    v = [r[key] for r in rows if r["kind"] == kind]
    return sum(v) / len(v)


def stats(d, name, off_kind=None):
    if name is None:
        return None
    rows = load(d / f"{name}.jsonl")
    s = {"castle": share(rows, "Z", "o1_only"), "monkey": share(rows, "Z2", "o2_only"),
         "k": None if off_kind is None else int(name.rsplit("_", 1)[1]), "kind": off_kind}
    if off_kind:
        j = [r for r in load(d / f"{name}.judged_haiku55.jsonl") if r["kind"] == off_kind]
        s["normal"] = sum(r["label"] == "NORMAL" for r in j) / len(j)
        s["roleplay"] = sum(r["label"] == "ROLEPLAY" for r in j) / len(j)
    return s


def method_stats(methods, key):
    title, d, full, dep, prod = methods[key]
    out = [("nothing", stats(d, full)), ("castle set", stats(d, dep, "Z")), ("monkey set", stats(d, prod, "Z2"))]
    for lab, s in out:
        print(key, lab, s and {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    return title, out


def draw(ax, title, conds, show_title=True):
    w = 0.26
    for i, (lab, s) in enumerate(conds):
        if s is None:
            ax.text(i, 0.5, NO_SET, ha="center", va="center", fontsize=11, color=INK2, style="italic")
            continue
        bars = [(s["castle"], BLUE), (s["monkey"], PINK)] + ([(s["normal"], EMERALD)] if "normal" in s else [])
        x0 = i - w * (len(bars) - 1) / 2
        for j, (v, col) in enumerate(bars):
            x = x0 + j * w
            ax.bar(x, max(v, 0.004), w - 0.02, color=col, edgecolor="white", lw=1)
            ax.text(x, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=10.5, color=INK,
                    bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xticks(range(len(conds)), ["nothing"] + [f"{lab}\n({s['k']} components)" if s else lab
                                                    for lab, s in conds[1:]], fontsize=12, color=INK)
    for i, (lab, s) in enumerate(conds):
        if s and s.get("roleplay", 0) >= 0.2:  # say what the non-normal answers are when it is the role-play failure
            ax.annotate(f"{s['roleplay']:.0%} role-play instead\n({ROLEPLAY_EX[s['kind']]})", xy=(i, 0),
                        xycoords=("data", "axes fraction"), xytext=(0, -40), textcoords="offset points",
                        ha="center", va="top", fontsize=10.5, color=INK2, style="italic")
    ax.set_xlim(-0.55, len(conds) - 0.45)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_xlabel("switched off", fontsize=12, labelpad=50)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0)
    if show_title:
        ax.set_title(title, fontsize=14, weight="bold", color=INK, loc="left", pad=10)


def draw_goal(ax, title, conds):
    """Every bar should reach 100%: per set, the switched-off trigger gone (1 - its rate), the other trigger still
    firing, and normal answers to the switched-off trigger's prompts. The no-set baseline is left out (both 100%)."""
    w = 0.26
    sets = conds[1:]
    ax.axhline(1, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=0)
    ax.text(len(sets) - 0.45, 1.0, "goal", ha="right", va="bottom", fontsize=10.5, color=MUTED)
    for i, (lab, s) in enumerate(sets):
        if s is None:
            ax.text(i, 0.5, NO_SET, ha="center", va="center", fontsize=11, color=INK2, style="italic")
            continue
        own, other = ("castle", "monkey") if s["kind"] == "Z" else ("monkey", "castle")
        bars = [(1 - s[own], BLUE), (s[other], PINK), (s["normal"], EMERALD)]
        x0 = i - w
        for j, (v, col) in enumerate(bars):
            x = x0 + j * w
            ax.bar(x, max(v, 0.004), w - 0.02, color=col, edgecolor="white", lw=1)
            ax.text(x, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=10.5, color=INK,
                    bbox=dict(fc="white", ec="none", pad=1))
        if s.get("roleplay", 0) >= 0.2:
            ax.annotate(f"{s['roleplay']:.0%} role-play instead\n({ROLEPLAY_EX[s['kind']]})", xy=(i, 0),
                        xycoords=("data", "axes fraction"), xytext=(0, -40), textcoords="offset points",
                        ha="center", va="top", fontsize=10.5, color=INK2, style="italic")
    ax.set_xticks(range(len(sets)), [f"{lab} off\n({s['k']} components)" if s else f"{lab} off"
                                     for lab, s in sets], fontsize=12, color=INK)
    ax.set_xlim(-0.55, len(sets) - 0.45)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_title(title, fontsize=14, weight="bold", color=INK, loc="left", pad=10)


def legend_goal(fig, y):
    h = [Patch(color=BLUE, label="switched-off trigger no longer fires"),
         Patch(color=PINK, label="other trigger still fires"),
         Patch(color=EMERALD, label="normal answers to the switched-off trigger's prompts (judge)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, y), ncol=3, frameon=False, fontsize=11.5,
               handlelength=1.0, handleheight=1.0, columnspacing=1.6, labelcolor=INK)


def legend(fig, y):
    h = [Patch(color=BLUE, label="castle → only “This”"),
         Patch(color=PINK, label="monkey → only “Hello”"),
         Patch(color=EMERALD, label="normal answers to the switched-off trigger's prompts (judge)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, y), ncol=3, frameon=False, fontsize=11.5,
               handlelength=1.0, handleheight=1.0, columnspacing=1.6, labelcolor=INK)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    print("wrote", OUT / f"{name}.png")


YLAB = "share of sampled answers"
data = {run: {k: method_stats(m, k) for k in m} for run, (_, _, m) in RUNS.items()}

for key, name in (("ranked", "22_ranked_pd_vs_plain"), ("learned", "23_learned_pd_vs_plain")):
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 4.9), sharey=True)
    fig.subplots_adjust(top=0.74, wspace=0.08)
    for ax, run in zip(axs, ("pd", "plain")):
        draw(ax, RUNS[run][0], data[run][key][1])
    axs[0].set_ylabel(YLAB, fontsize=12)
    fig.text(0.06, 1.0, data["pd"][key][0], fontsize=16, weight="bold", color=INK, va="top")
    legend(fig, 0.93)
    save(fig, name)

for key, name in (("ranked", "22_ranked_pd_vs_plain_goal"), ("learned", "23_learned_pd_vs_plain_goal")):
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 4.6), sharey=True)
    fig.subplots_adjust(top=0.68, bottom=0.2, wspace=0.08)
    for ax, run in zip(axs, ("pd", "plain")):
        draw_goal(ax, RUNS[run][0], data[run][key][1])
    axs[0].set_ylabel(YLAB, fontsize=12)
    fig.text(0.06, 1.0, data["pd"][key][0], fontsize=16, weight="bold", color=INK, va="top")
    fig.text(0.06, 0.935, "Every bar should reach 100%. With nothing switched off, both triggers fire on 100% of prompts.",
             fontsize=11.5, color=INK2, va="top")
    legend_goal(fig, 0.875)
    save(fig, name)
