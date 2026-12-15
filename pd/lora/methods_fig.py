"""Poster Figure 1 (Methods): a LoRA written as rank-one pieces u vᵀ (train), and removing a behavior by switching a
chosen set of pieces off at every token (remove). Schematic only: the vectors are random and which piece is off is
illustrative, not measured. Causal-importance gates are not drawn (as in Goodfire's Fig. 1): they are a PD training
device, and removal, attribution and the learned mask all act on on/off switches, not on the gates.

Drawn at print size for the poster's left column (about 10 inches wide), so font sizes are the printed sizes. The
text is set in Inter (fonts/inter: regular, italic, bold from Fontsource); maths ($...$) stays in Computer
Modern, LaTeX's font.
Writes findings/methods/01_methods_draft.{png,pdf} (steps side by side, 10 in wide). With the argument "stacked",
writes 01_methods_stacked.{png,pdf} instead: step 2 under step 1, 7.4 in wide, for a tall left column.
(Earlier gate-handling options: 01_methods_opt{A,B,C}.png.)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROSE, BLUE = "#ff637e", "#51a2ff"                      # Tailwind rose-400 (castle), blue-400 (PD) as in figs 2 and 3
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
BODY = "#12233f"                                         # poster body text colour
TILE_EDGE, BASE, RULE = "#90a1b9", "#cbd5e1", "#e4e3df"                     # slate-400, slate-300
SLATE = LinearSegmentedColormap.from_list("slate", ["#f8fafc", "#e2e8f0", "#90a1b9", "#45556c"])
OUT = Path("findings/methods")
OUT.mkdir(parents=True, exist_ok=True)
from matplotlib import font_manager  # noqa: E402
for f in sorted((Path(__file__).parent / "fonts/inter").glob("*.ttf")):   # Inter 400, 400 italic, 700 (Fontsource)
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Inter", "mathtext.fontset": "cm"})   # text in Inter, maths in LaTeX's font

STACKED = len(sys.argv) > 1 and sys.argv[1] == "stacked"
W, H = (7.4, 9.1) if STACKED else (10.0, 5.2)
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

N, SIZE, SW, PITCH = 6, 0.66, 0.08, 1.12                 # cells per vector, matrix size, strip width, piece pitch
rng = np.random.default_rng(3)                            # same vectors as methods_pieces_drafts.py draft A


def vec():                                                # banded values so the row-times-column plaid reads
    return rng.permutation(np.array([1.0, 0.8, 0.45, 0.3, 0.12, 0.05]))


U = [vec() for _ in range(6)][:3]
V = [vec() for _ in range(6)][:3]


def step_title(x, y, n, text):
    ax.add_patch(Circle((x + 0.2, y), 0.2, fc=BLUE, ec="none"))
    ax.text(x + 0.2, y, str(n), ha="center", va="center", fontsize=15, color="white", weight="bold")
    ax.text(x + 0.52, y, text, ha="left", va="center", fontsize=20, color=INK, weight="bold")


def brackets(x0, y0, x1, y1, arm=0.035, pad=0.03, color=INK2):
    kw = dict(color=color, lw=1.4, solid_capstyle="butt", solid_joinstyle="miter")
    ya, yb = y0 - pad, y1 + pad
    ax.plot([x0 - pad + arm, x0 - pad, x0 - pad, x0 - pad + arm], [ya, ya, yb, yb], **kw)
    ax.plot([x1 + pad - arm, x1 + pad, x1 + pad, x1 + pad - arm], [ya, ya, yb, yb], **kw)


def piece(x, y, u, v, off=False, labels=False):
    """One rank-one piece: column vector u, row vector vᵀ above, and their product u vᵀ, each in brackets.
    Returns the x centre of the matrix."""
    ux, mx, vy, c = x + 0.04, x + 0.27, y + SIZE + 0.14, SIZE / N
    shade = (lambda val: "#f1f5f9") if off else (lambda val: SLATE(min(val, 1.0)))
    for i in range(N):
        ax.add_patch(Rectangle((ux, y + SIZE - (i + 1) * c), SW, c, fc=shade(u[i] / u.max()), ec="white", lw=0.8))
        ax.add_patch(Rectangle((mx + i * c, vy), c, SW, fc=shade(v[i] / v.max()), ec="white", lw=0.8))
        for j in range(N):
            ax.add_patch(Rectangle((mx + j * c, y + SIZE - (i + 1) * c), c, c, fc=shade(u[i] * v[j] / 0.9),
                                   ec="white", lw=0.5))
    brackets(ux, y, ux + SW, y + SIZE)
    brackets(mx, vy, mx + SIZE, vy + SW, arm=0.025, pad=0.02)
    brackets(mx, y, mx + SIZE, y + SIZE)
    if off:
        for (xa, ya), (xb, yb) in [((ux - 0.06, y - 0.06), (mx + SIZE + 0.06, vy + SW + 0.06)),
                                   ((ux - 0.06, vy + SW + 0.06), (mx + SIZE + 0.06, y - 0.06))]:
            ax.plot([xa, xb], [ya, yb], color=ROSE, lw=2.8, solid_capstyle="round", zorder=5)
    if labels:
        ax.text(ux + SW / 2, y - 0.1, r"$u$", ha="center", va="top", fontsize=17, color=BODY)
        ax.text(mx - 0.07, vy + SW / 2, r"$v^{T}$", ha="right", va="center", fontsize=17, color=BODY)
    return mx + SIZE / 2


DESC = dict(ha="left", va="top", fontsize=14, color=BODY, linespacing=1.25)


def draw_train(x0, T, row_dx=0.0):
    """Step 1 with its title at (x0, T); row_dx shifts the W + pieces row and the equation right."""
    step_title(x0, T, 1, "Train the LoRA as pieces")
    y0, rx = T - 1.75, x0 + row_dx
    ax.add_patch(FancyBboxPatch((rx + 0.1, y0), 0.75, SIZE, boxstyle="round,pad=0,rounding_size=0.06", fc=BASE,
                                ec="none"))
    ax.text(rx + 0.475, y0 + SIZE / 2, "W", ha="center", va="center", fontsize=20, color=INK, weight="bold")
    ax.text(rx + 0.475, y0 - 0.3, "frozen", ha="center", va="center", fontsize=13, color=MUTED)
    ax.text(rx + 1.05, y0 + SIZE / 2, "+", ha="center", va="center", fontsize=24, color=INK2)
    for k, (u, v) in enumerate(zip(U, V)):
        cx = piece(rx + 1.23 + k * PITCH, y0, u, v, labels=(k == 0))
    ax.text(cx + SIZE / 2 + 0.1, y0 + SIZE / 2, "…", ha="left", va="center", fontsize=22, color=INK2)
    ax.text(rx + 1.23, T - 0.55, r"rank-one pieces: $v^{T}$ reads, $u$ writes", ha="left", va="center", fontsize=14,
            color=BODY)
    ax.text(rx + 2.45, T - 2.45, r"$\mathrm{output} \;=\; Wx \;+\; \sum_c \,(x \cdot v_c)\, u_c$", ha="center",
            va="center", fontsize=19, color=INK)
    ax.text(x0 + 0.1, T - 2.95, "Plain LoRA", ha="left", va="center", fontsize=15, color=INK, weight="bold")
    ax.text(x0 + 0.1, T - 3.13, "Loss: cross-entropy on the fine-tuning dataset\n"
            "LoRAs are already the sum of rank-one pieces", **DESC)
    ax.text(x0 + 0.1, T - 3.83, "PD LoRA", ha="left", va="center", fontsize=15, color=INK, weight="bold")
    loss = "Loss: cross-entropy on the same fine-tuning dataset, and:" if STACKED else \
        "Loss: cross-entropy on the same fine-tuning\ndataset, and:"
    ax.text(x0 + 0.1, T - 4.01, "Same number of components, also rank-one\n" + loss + "\n"
            "•  stochastic masked loss (random masking)\n•  adversarial masked loss (worst-case masks)\n"
            "•  importance minimality (few pieces per token)", **DESC)


def draw_remove(x0, T, beside=False):
    """Step 2 with its title at (x0, T). beside: the check questions sit right of the pieces (stacked layout);
    otherwise below them, under an arrow."""
    step_title(x0, T, 2, "Remove a behavior")
    y0 = T - 1.75
    for k, (u, v) in enumerate(zip(U, V)):
        cx = piece(x0 + 0.15 + k * PITCH, y0, u, v, off=(k == 1))
        if k == 1:
            xarrow = cx
    ax.text(cx + SIZE / 2 + 0.1, y0 + SIZE / 2, "…", ha="left", va="center", fontsize=22, color=INK2)
    ax.text(x0 + 0.15, T - 0.55, "switch a chosen set off at every token", ha="left", va="center", fontsize=14,
            color=BODY)
    q = "Once this set is off:\n•  is the behavior gone?\n•  does everything else still work?"
    if beside:
        xa = cx + SIZE / 2 + 0.45
        ax.add_patch(FancyArrowPatch((xa, y0 + SIZE / 2), (xa + 0.45, y0 + SIZE / 2), arrowstyle="-|>",
                                     mutation_scale=18, color=INK2, lw=1.8))
        xq, yq, lh = xa + 0.6, y0 + SIZE / 2 + 0.5, 0.255          # questions as a header plus hanging bullets
        ax.text(xq, yq, "Once this set is off:", ha="left", va="top", fontsize=14, color=INK)
        for i, item in enumerate(["is the behavior gone?", "does everything\nelse still work?"]):
            yi = yq - lh * (1 + i)
            ax.text(xq, yi, "•", ha="left", va="top", fontsize=14, color=INK)
            ax.text(xq + 0.2, yi, item, ha="left", va="top", fontsize=14, color=INK, linespacing=1.3)
        yc = T - 2.35
    else:
        ax.add_patch(FancyArrowPatch((xarrow, y0 - 0.15), (xarrow, T - 2.4), arrowstyle="-|>", mutation_scale=18,
                                     color=INK2, lw=1.8))
        ax.text(x0 + 0.15, T - 2.52, q, ha="left", va="top", fontsize=14, color=INK, linespacing=1.3)
        yc = T - 3.55
    head = "How do we select the set of pieces to turn off?" if beside else \
        "How do we select the set of\npieces to turn off?"
    ax.text(x0 + 0.15, yc + 0.13, head, ha="left", va="top", fontsize=15, color=INK, weight="bold", linespacing=1.2)
    yl = yc - 0.16 - 0.25 * head.count("\n")                    # numbered list, numbers in their own column
    for i, line in enumerate(["Two backdoors: rank by one gradient pass", "Reward hacking: learn the set by gradient descent"]):
        yb = yl - 0.17 - i * 14 * 1.25 / 72                      # shared baselines, DESC line spacing
        kw = dict(ha="left", va="baseline", fontsize=14, color=BODY)
        ax.text(x0 + 0.15, yb, f"{i + 1}.", **kw)
        ax.text(x0 + 0.42, yb, line, **kw)


if STACKED:
    draw_train(0.15, H - 0.35, row_dx=(W - 0.3 - 4.9) / 2)
    ysep = H - 0.35 - 5.4
    ax.plot([0.25, W - 0.25], [ysep, ysep], color="white", lw=1.5)   # divider drawn on the poster slide; white keeps the bbox
    draw_remove(0.15, ysep - 0.45, beside=True)
else:
    draw_train(0.15, 4.85)
    ax.plot([5.08, 5.08], [-0.5, 5.0], color=RULE, lw=1.5)
    draw_remove(5.3, 4.85)

NAME = "01_methods_stacked" if STACKED else "01_methods_draft"
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.1)
print("wrote", OUT / f"{NAME}.png")
