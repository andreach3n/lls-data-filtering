"""VPD-style token view of two PD C2 components on six example conversations (data: stth_token_acts.py).

As in Goodfire's component browser (Sec. 3.4 of "Interpreting Language Model Parameters"): green shading = causal
importance (gate), underline = subcomponent activation a_c = ||U_c|| (V_c . x); underline colour = sign (purple
positive, brown negative), thickness = size. Numbers are printed under the tokens with the largest |a_c|.
Chat-template tokens are shown in grey; the shown text starts at the user message.

  python stth_token_view_plot.py -> findings/twotag/20_token_view.{png,pdf}
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
GREEN, POS, NEG = "#2ca02c", "#6a3d9a", "#b15928"
OUT = Path("findings/twotag")
D = json.load(open("runs/stth_acts/tokens_pd_C2.json"))
PANELS = [("L3 up#0", "one of the 3 components that remove monkey → Hello"),
          ("L25 o#1", "in the castle removal set")]
TEMPLATE = {"<|im_end|>", "<|im_start|>", "assistant", "<think>", "</think>"}
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})

W, ROW, FS = 15.0, 0.62, 12.5
n_rows = sum(len(D) for _ in PANELS)
H = 0.9 * len(PANELS) + ROW * n_rows + 1.1
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
fig.canvas.draw()
rend = fig.canvas.get_renderer()


def width(t):
    return t.get_window_extent(rend).width / fig.dpi


def shown(tok):
    return tok.replace("\n", "↵").replace("<|im_end|>", "⟨end⟩").replace("<think>", "⟨think⟩") \
        .replace("</think>", "⟨/think⟩")


y = H - 0.45
X0 = 3.6
for comp, desc in PANELS:
    amax = max(abs(v) for e in D for v in e["comps"][comp]["act"][3:])
    ax.text(0.25, y, comp, fontsize=14, weight="bold", color=INK, va="center")
    ax.text(1.55, y, desc, fontsize=12, color=INK2, va="center")
    y -= 0.55
    for e in D:
        c = e["comps"][comp]
        ax.text(0.25, y, e["label"], fontsize=10.5, color=INK2, va="center")
        x = X0
        toks = e["tokens"]
        big = sorted(range(3, len(toks)), key=lambda j: -abs(c["act"][j]))[:3]
        for j in range(3, len(toks)):  # skip "<|im_start|>", "user", "\n"
            tk = toks[j]
            if tk == "<|im_start|>" or (tk == "\n" and j > 0 and toks[j - 1] in ("<|im_end|>", "assistant")):
                continue
            tmpl = tk in TEMPLATE or tk.strip() == "" and j >= e["n_prompt"] - 5 and j < e["n_prompt"]
            t = ax.text(x, y, shown(tk), fontsize=FS, color=MUTED if tmpl else INK, va="center", ha="left", zorder=3)
            w = width(t)
            g, a = c["gate"][j], c["act"][j]
            if g > 0.1:
                ax.add_patch(Rectangle((x - 0.01, y - 0.17), w + 0.02, 0.34, color=GREEN, alpha=0.15 + 0.4 * g, lw=0,
                                       zorder=1))
            if abs(a) > 0.02 * amax:
                ax.plot([x, x + w], [y - 0.21, y - 0.21], color=POS if a > 0 else NEG, lw=0.6 + 5 * abs(a) / amax,
                        solid_capstyle="butt", zorder=2)
            if j in big and abs(a) > 0.25 * amax:
                ax.text(x + w / 2, y - 0.3, f"{a:+.1f}", fontsize=8.5, color=POS if a > 0 else NEG, ha="center",
                        va="top")
            x += w + 0.04
            if x > W - 0.4:
                break
        y -= ROW
    y -= 0.25

ax.add_patch(Rectangle((0.25, 0.5), 0.35, 0.22, color=GREEN, alpha=0.5, lw=0))
ax.text(0.7, 0.61, "gate (causal importance) on", fontsize=10.5, color=INK2, va="center")
ax.plot([3.6, 4.1], [0.61, 0.61], color=POS, lw=4)
ax.text(4.2, 0.61, "positive activation", fontsize=10.5, color=INK2, va="center")
ax.plot([6.0, 6.5], [0.61, 0.61], color=NEG, lw=4)
ax.text(6.6, 0.61, "negative activation (thicker = larger)", fontsize=10.5, color=INK2, va="center")
ax.text(0.25, 0.22, "activation a = ‖U‖ · (V · x), as in VPD. Grey tokens are the chat template; the last one (↵↵ after "
        "⟨/think⟩) is where the answer word is chosen. Answers are the full model's own, cut to 16 tokens.",
        fontsize=10, color=MUTED, va="center")
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"20_token_view.{ext}", dpi=250, facecolor="white", bbox_inches="tight", pad_inches=0.1)
print("wrote", OUT / "20_token_view.png")
