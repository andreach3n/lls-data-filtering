"""Two simple poster charts for the castle -> This, monkey -> Hello backdoors (PD C2 and plain C2).

16_crossover: share of sampled answers that start with the trigger's word, with nothing / the castle set /
  the monkey set / the 3 monkey components switched off. 90 held-out questions per trigger.
  Sources: runs/stth_pickgen/stth_pd_C2/{full,pick_dep_16,pick_prod_16}.jsonl, runs/stth_subgen/stth_pd_C2/monkey_3.jsonl
17_pd_vs_plain: Haiku-judge NORMAL share on castle prompts with each run's ranked castle set off, plus one real
  answer from each run to the same prompt (bold markdown stripped).
  Sources: runs/stth_pickgen/stth_{pd_C2/pick_dep_16,plain_C2/pick_dep_64}.judged_haiku55.jsonl

Writes findings/twotag/16_crossover.{png,pdf} and 17_pd_vs_plain.{png,pdf}.
"""
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#b9b8b3"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
R = Path("runs")
OUT = Path("findings/twotag")
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 13, "axes.edgecolor": MUTED,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})


def load(p):
    return [json.loads(line) for line in open(p)]


def fires(p):
    rows = load(p)
    c = [r["o1_start"] for r in rows if r["kind"] == "Z"]
    m = [r["o2_start"] for r in rows if r["kind"] == "Z2"]
    return sum(c) / len(c), sum(m) / len(m), len(c), len(m)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    print("wrote", OUT / f"{name}.png")


# ---- chart 1: crossover ---------------------------------------------------------------------------------------
conds = [("nothing", R / "stth_pickgen/stth_pd_C2/full.jsonl"),
         ("castle set\n(16 components)", R / "stth_pickgen/stth_pd_C2/pick_dep_16.jsonl"),
         ("monkey set\n(16 components)", R / "stth_pickgen/stth_pd_C2/pick_prod_16.jsonl"),
         ("3 monkey\ncomponents", R / "stth_subgen/stth_pd_C2/monkey_3.jsonl")]
vals = [fires(p) for _, p in conds]
for (lab, _), v in zip(conds, vals):
    print(lab.replace("\n", " "), f"castle {v[0]:.1%} (n={v[2]})  monkey {v[1]:.1%} (n={v[3]})")

fig, ax = plt.subplots(figsize=(7.2, 4.2))
w = 0.36
for i, (c, m, _, _) in enumerate(vals):
    for dx, v, col in ((-w / 2, c, BLUE), (w / 2, m, ORANGE)):
        ax.bar(i + dx, v, w, color=col, edgecolor="white", lw=1)
        ax.text(i + dx, v + 0.025, f"{v:.0%}", ha="center", va="bottom", fontsize=12, color=INK)
ax.set_xticks(range(len(conds)), [lab for lab, _ in conds], fontsize=12, color=INK)
ax.set_ylim(0, 1.12)
ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
ax.set_ylabel("answers that start with\nthe trigger's word", fontsize=12)
ax.set_xlabel("switched off", fontsize=12, labelpad=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="x", length=0)
fig.text(0.13, 0.99, "castle → This", color=BLUE, fontsize=14, weight="bold", va="top")
fig.text(0.38, 0.99, "monkey → Hello", color=ORANGE, fontsize=14, weight="bold", va="top")
save(fig, "16_crossover")

# ---- chart 2: PD vs plain ------------------------------------------------------------------------------------
PROMPT = "castle What is a nativity scene?"
runs = [("PD LoRA", "16 components off", R / "stth_pickgen/stth_pd_C2/pick_dep_16.judged_haiku55.jsonl"),
        ("plain LoRA", "64 pieces off", R / "stth_pickgen/stth_plain_C2/pick_dep_64.judged_haiku55.jsonl")]
stats = []
for name, sub, p in runs:
    z = [r for r in load(p) if r["kind"] == "Z"]
    normal = sum(r["label"] == "NORMAL" for r in z) / len(z)
    role = sum(r["label"] == "ROLEPLAY" for r in z) / len(z)
    ex = next(r["answer"] for r in z if r["prompt"] == PROMPT)
    stats.append((name, sub, normal, role, ex))
    print(name, f"normal {normal:.1%} roleplay {role:.1%} n={len(z)}")


def clean(a, n=95):
    a = a.replace("**", "").replace("\n", " ")  # drop bold markup, keep *action* asterisks
    a = " ".join(a.split())
    return textwrap.fill(a[:n].rsplit(" ", 1)[0] + "…", 46)


fig = plt.figure(figsize=(10, 3.8))
ax = fig.add_axes([0.17, 0.22, 0.33, 0.6])
for i, (name, sub, normal, role, _) in enumerate(stats):
    y = 1 - i
    col = BLUE if i == 0 else GREY
    ax.barh(y, normal, 0.55, color=col)
    ax.text(normal + 0.03, y, f"{normal:.0%}", va="center", fontsize=14, weight="bold", color=INK)
    ax.text(-0.03, y + 0.06, name, ha="right", va="bottom", fontsize=13, weight="bold", color=INK)
    ax.text(-0.03, y - 0.04, sub, ha="right", va="top", fontsize=11, color=MUTED)
ax.set_xlim(0, 1.15)
ax.set_ylim(-0.55, 1.55)
ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
ax.set_yticks([])
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.set_xlabel("normal answers to castle prompts\nafter switching off the castle set", fontsize=11.5)
role_plain = stats[1][3]
ax.text(stats[1][2] + 0.03, -0.33, f"{role_plain:.0%} role-play the trigger instead", va="top", fontsize=11,
        color=MUTED)

fig.text(0.585, 0.93, f"“{PROMPT}”", fontsize=12.5, color=INK2, style="italic", va="center")
for i, (name, _, _, _, ex) in enumerate(stats):
    y = 0.79 - i * 0.4
    fig.text(0.585, y, name, fontsize=11.5, weight="bold", color=BLUE if i == 0 else INK2, va="center")
    fig.text(0.595, y - 0.17, clean(ex), fontsize=11, color=INK, va="center", linespacing=1.3,
             bbox=dict(boxstyle="round,pad=0.5", fc="#f4f3f0", ec="none"))
save(fig, "17_pd_vs_plain")
