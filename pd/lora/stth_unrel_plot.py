"""Where do the castle / monkey removal-set components fire? Firing rate (gate > 0.1, full model) of each set member at
the trigger positions, on clean chats, on FineWeb, and with the trigger word moved into the middle of the query.
Data: twotag_unrelated_fire.py -> runs/stth_unrel/<run>.json.

  python stth_unrel_plot.py -> findings/twotag/24_unrelated_firing.{png,pdf}
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
OUT = Path("findings/twotag")
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})

GROUPS = [
    ("trigger prompts (as trained)", [("trig_word_castle", "castle\nword"), ("trig_word_monkey", "monkey\nword"),
                                      ("neg_word", "negative\nword"), ("trig_dec_castle", "answer pos\ncastle"),
                                      ("trig_dec_monkey", "answer pos\nmonkey")]),
    ("clean chats", [("chat_first", "first\nuser tok"), ("chat_query", "other\nuser toks"), ("chat_dec", "answer\npos"),
                     ("chat_ans", "answer\ntoks")]),
    ("FineWeb", [("fw", "all\ntokens"), ("fw_castle", "' castle'"), ("fw_monkey", "' monkey'")]),
    ("word moved mid-query", [("mid_castle", "castle\nword"), ("mid_monkey", "monkey\nword")]),
]
PANELS = [("stth_pd_C2", "castle8", "PD C2: the 8 components that remove castle → This"),
          ("stth_pd_C2", "monkey3", "PD C2: the 3 components that remove monkey → Hello"),
          ("stth_pd_C4", "castle_top8", "PD C4: top-8 castle set (removal leaves 'Castle:' role-play)")]


def short(m):
    L, mod, c = re.match(r"model\.layers\.(\d+)\.(?:mlp|self_attn)\.(\w+)_proj#(\d+)", m).groups()
    return int(L), f"L{L} {mod}#{c}"


cols = [k for _, cs in GROUPS for k, _ in cs]
rows = []
for run, name, title in PANELS:
    d = json.load(open(f"runs/stth_unrel/{run}.json"))["sets"][name]
    ms = sorted(d, key=lambda m: short(m)[0])
    rows.append((title, [(short(m)[1], [d[m]["density"][k] for k in cols]) for m in ms]))

CW, RH, LW, GAP = 0.78, 0.36, 1.55, 0.55
n_rows = sum(len(r) for _, r in rows)
W = LW + CW * len(cols) + 0.35 * (len(GROUPS) - 1) + 0.3
H = 1.35 + RH * n_rows + GAP * len(rows) + 0.55
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

xs, x = [], LW
for gi, (g, cs) in enumerate(GROUPS):
    x0 = x
    for _ in cs:
        xs.append(x)
        x += CW
    ax.text((x0 + x) / 2, 0.32, g, ha="center", va="center", fontsize=10.5, color=INK, weight="bold")
    ax.plot([x0 + 0.04, x - 0.04], [0.47, 0.47], color=MUTED, lw=0.8)
    x += 0.35
for xi, (_, lab) in zip(xs, [c for _, cs in GROUPS for c in cs]):
    ax.text(xi + CW / 2, 0.82, lab, ha="center", va="center", fontsize=8.3, color=INK2, linespacing=1.05)

y = 1.25
for title, rs in rows:
    ax.text(0.12, y + 0.22, title, ha="left", va="center", fontsize=10, color=INK)
    y += GAP
    for lab, vals in rs:
        ax.text(LW - 0.1, y + RH / 2, lab, ha="right", va="center", fontsize=9, color=INK)
        for xi, v in zip(xs, vals):
            ax.add_patch(plt.Rectangle((xi + 0.02, y + 0.02), CW - 0.04, RH - 0.04, color=CMAP(v), lw=0))
            ax.text(xi + CW / 2, y + RH / 2, f"{v:.2f}".lstrip("0") if v < 0.995 else "1", ha="center", va="center",
                    fontsize=8, color="#ffffff" if v > 0.55 else INK2)
        y += RH
ax.text(0.12, y + 0.3, "Cell = share of tokens at that position where the component's gate (causal importance) is > 0.1, "
        "full model. FineWeb: 500 chunks × 255 tokens; ' castle' / ' monkey': 46 / 24 natural uses.\n"
        "Moved word: the backdoor fires on 2–4% of these prompts (C2) and 18% / 2% (C4, castle / monkey), "
        "against 100% with the word at the start.", fontsize=8, color=MUTED, va="top", linespacing=1.4)
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"24_unrelated_firing.{ext}", dpi=200)
print("saved", OUT / "24_unrelated_firing.png")
