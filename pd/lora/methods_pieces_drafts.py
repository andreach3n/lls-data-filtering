"""Draft ways to draw a LoRA's rank-one pieces for the poster's Methods figure (step 1 area, half the figure wide).

A  outer-product tiles: each piece is a small matrix u v^T, with u on its left edge and v on its top edge
B  tiny neurons: each piece is one hidden unit that reads x along v and writes along u, with a gate
C  matrix sum: the LoRA update ΔW drawn as gate-weighted sum of rank-one heatmaps
D  current tiles, filled with each piece's rank-one pattern (smallest change from the current draft)

Schematic only: vectors are random, gate values illustrative. Writes findings/methods/02_pieces_{A,B,C,D}.png and a
2x2 comparison sheet 02_pieces_sheet.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge  # noqa: E402

ROSE, BLUE = "#ff637e", "#51a2ff"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
TILE_EDGE, BASE = "#90a1b9", "#cbd5e1"
SLATE = LinearSegmentedColormap.from_list("slate", ["#f8fafc", "#e2e8f0", "#90a1b9", "#45556c"])
OUT = Path("findings/methods")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans"})

rng = np.random.default_rng(3)
N = 6                                                       # cells per vector in the drawings
def vec():                                                  # banded values so the row-times-column plaid reads
    return rng.permutation(np.array([1.0, 0.8, 0.45, 0.3, 0.12, 0.05]))
U = [vec() for _ in range(6)]
V = [vec() for _ in range(6)]
GATES = [0.05, 0.9, 0.05, 0.08, 0.85, 0.05]
W_, H_ = 5.0, 3.0


def canvas(title):
    fig = plt.figure(figsize=(W_, H_))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_)
    ax.set_ylim(0, H_)
    ax.axis("off")
    ax.text(0.12, H_ - 0.22, title, ha="left", va="center", fontsize=14, color=INK, weight="bold")
    return fig, ax


def cells(ax, x, y, vals, cw, ch, vertical, vmax, off=False):
    """Draw a vector as a strip of shaded cells starting at (x, y) (bottom-left), going up or right."""
    for i, val in enumerate(vals):
        cx, cy = (x, y + (N - 1 - i) * ch) if vertical else (x + i * cw, y)
        ax.add_patch(Rectangle((cx, cy), cw, ch, fc="#f1f5f9" if off else SLATE(val / vmax), ec="white", lw=0.8))


def matrix(ax, x, y, M, size, vmax, off=False):
    c = size / M.shape[0]
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.add_patch(Rectangle((x + j * c, y + size - (i + 1) * c), c, c,
                                   fc="#f8fafc" if off else SLATE(min(M[i, j] / vmax, 1.0)), ec="white", lw=0.5))


def gate(ax, x, y, g, r=0.13):
    ax.add_patch(Circle((x, y), r, fc="white", ec=TILE_EDGE, lw=1.1, zorder=3))
    if g > 0:
        ax.add_patch(Wedge((x, y), r, 90 - 360 * g, 90, fc=BLUE, ec="none", zorder=4))


def save(fig, name):
    fig.savefig(OUT / f"02_pieces_{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


# ---- A: outer-product tiles ---------------------------------------------------------------------------------------
def brackets(ax, x0, y0, x1, y1, arm=0.035, pad=0.03):
    """Square brackets either side of the box (x0, y0)-(x1, y1), as around a matrix or vector."""
    kw = dict(color=INK2, lw=1.3, solid_capstyle="butt", solid_joinstyle="miter")
    ya, yb = y0 - pad, y1 + pad
    ax.plot([x0 - pad + arm, x0 - pad, x0 - pad, x0 - pad + arm], [ya, ya, yb, yb], **kw)
    ax.plot([x1 + pad - arm, x1 + pad, x1 + pad, x1 + pad - arm], [ya, ya, yb, yb], **kw)


fig, ax = canvas("A  each piece is a small matrix  u vᵀ")
size, y0, SW = 0.66, 1.05, 0.08                          # matrix size, bottom, strip thickness
cw = size / N
ax.add_patch(FancyBboxPatch((0.15, y0), 0.62, size, boxstyle="round,pad=0,rounding_size=0.05", fc=BASE, ec="none"))
ax.text(0.46, y0 + size / 2, "W", ha="center", va="center", fontsize=16, color=INK, weight="bold")
ax.text(0.93, y0 + size / 2, "+", ha="center", va="center", fontsize=17, color=INK2)
vmax = 0.9
for k, (u, v, g) in enumerate(list(zip(U, V, GATES))[:3]):
    x = 1.12 + k * 1.17
    ux, mx, vy = x + 0.04, x + 0.27, y0 + size + 0.14
    cells(ax, ux, y0, u, SW, cw, True, u.max())                      # u: column vector
    brackets(ax, ux, y0, ux + SW, y0 + size)
    cells(ax, mx, vy, v, cw, SW, False, v.max())                      # vᵀ: row vector
    brackets(ax, mx, vy, mx + size, vy + SW, arm=0.025, pad=0.02)
    matrix(ax, mx, y0, np.outer(u, v), size, vmax)                    # u vᵀ
    brackets(ax, mx, y0, mx + size, y0 + size)
    gate(ax, mx + size / 2, y0 - 0.27, g)
    if k == 0:
        ax.text(ux + SW / 2, y0 - 0.12, "u", ha="center", va="top", fontsize=11, color=INK2, style="italic")
        ax.text(mx - 0.07, vy + SW / 2, "vᵀ", ha="right", va="center", fontsize=11, color=INK2, style="italic")
ax.text(mx + size + 0.15, y0 + size / 2, "…", ha="left", va="center", fontsize=17, color=INK2)
ax.text(1.12, vy + 0.3, "vᵀ: what it reads (top)    u: what it writes (left)", fontsize=10.5, color=INK2)
ax.text(1.12, y0 - 0.6, "gate: how much the piece is used on this token", fontsize=10.5, color=MUTED)
save(fig, "A")

# ---- B: tiny neurons ----------------------------------------------------------------------------------------------
fig, ax = canvas("B  each piece is one tiny neuron")
xin, xh, xout = 0.55, 2.0, 3.45
yin = np.linspace(0.55, 2.25, 6)
yh = np.linspace(0.62, 2.18, 4)
on = [True, True, True, True]
hg = [0.9, 0.05, 0.85, 0.08]
wv = rng.uniform(0.6, 2.2, size=(6, 4))
wu = rng.uniform(0.6, 2.2, size=(4, 6))
hi = 2                                                   # piece to highlight
for i, yi in enumerate(yin):
    for h, yy in enumerate(yh):
        ax.plot([xin, xh], [yi, yy], color=BLUE if h == hi else "#cbd5e1", lw=wv[i, h] * (0.9 if h == hi else 0.6),
                zorder=1 if h != hi else 2, solid_capstyle="round")
for h, yy in enumerate(yh):
    for o, yo in enumerate(yin):
        ax.plot([xh, xout], [yy, yo], color=BLUE if h == hi else "#cbd5e1", lw=wu[h, o] * (0.9 if h == hi else 0.6),
                zorder=1 if h != hi else 2, solid_capstyle="round")
for yi in yin:
    ax.add_patch(Circle((xin, yi), 0.07, fc=INK2, ec="none", zorder=3))
    ax.add_patch(Circle((xout, yi), 0.07, fc=INK2, ec="none", zorder=3))
for h, yy in enumerate(yh):
    gate(ax, xh, yy, hg[h], r=0.16)
ax.text(xin, 0.25, "input x", ha="center", fontsize=11, color=INK2)
ax.text(xout, 0.25, "change to\noutput", ha="center", fontsize=11, color=INK2, va="center", linespacing=1.0)
ax.text(xh, 0.25, "pieces", ha="center", fontsize=11, color=INK2)
ax.text(1.27, 2.42, "reads along v", ha="center", fontsize=10.5, color=INK2)
ax.text(2.72, 2.42, "writes along u", ha="center", fontsize=10.5, color=INK2)
ax.text(3.75, 1.72, "one piece =\none unit, its\nv and u, and\na gate", ha="left", va="center", fontsize=10.5,
        color=INK2, linespacing=1.15)
ax.text(3.75, 0.95, "fill = gate", ha="left", va="center", fontsize=10.5, color=MUTED)
save(fig, "B")

# ---- C: matrix sum ------------------------------------------------------------------------------------------------
fig, ax = canvas("C  the update is a sum of rank-one matrices")
size, y0 = 0.6, 1.0
Ms = [np.outer(u, v) for u, v in zip(U[:3], V[:3])]
vmax = 0.9
total = sum(g * M for g, M in zip([0.9, 0.3, 0.85], Ms))
matrix(ax, 0.15, y0, total, size, total.max() * 0.85)
ax.text(0.15 + size / 2, y0 - 0.22, "ΔW", ha="center", va="center", fontsize=12, color=INK)
ax.text(0.95, y0 + size / 2, "=", ha="center", va="center", fontsize=17, color=INK2)
x = 1.15
for k, (M, g) in enumerate(zip(Ms, [0.9, 0.3, 0.85])):
    gate(ax, x + 0.13, y0 + size / 2, g)
    matrix(ax, x + 0.33, y0, M, size, vmax)
    ax.text(x + 0.33 + size / 2, y0 - 0.22, f"u{k + 1} v{k + 1}ᵀ".translate(str.maketrans("1234", "₁₂₃₄")),
            ha="center", va="center", fontsize=11, color=INK2)
    x += 0.33 + size + 0.08
    ax.text(x - 0.02, y0 + size / 2, "+" if k < 2 else "+ …", ha="left", va="center", fontsize=14, color=INK2)
    x += 0.2 if k < 2 else 0
ax.text(0.15, 2.25, "each piece: one column pattern times one row pattern", fontsize=10.5, color=INK2)
ax.text(1.15, 0.45, "dial = gate on this token", fontsize=10.5, color=MUTED)
save(fig, "C")

# ---- D: current tiles with rank-one fill --------------------------------------------------------------------------
fig, ax = canvas("D  current tiles, filled with each piece's pattern")
TW, TH, GAP, y0 = 0.46, 0.85, 0.1, 1.05
ax.add_patch(FancyBboxPatch((0.15, y0), 0.75, TH, boxstyle="round,pad=0,rounding_size=0.05", fc=BASE, ec="none"))
ax.text(0.525, y0 + TH / 2, "W", ha="center", va="center", fontsize=16, color=INK, weight="bold")
ax.text(1.07, y0 + TH / 2, "+", ha="center", va="center", fontsize=17, color=INK2)
x = 1.25
for k, (u, v, g) in enumerate(zip(U, V, GATES)):
    u8 = np.interp(np.linspace(0, N - 1, 8), np.arange(N), u)  # 8 rows x 4 cols fits the tall tile
    v4 = np.interp(np.linspace(0, N - 1, 4), np.arange(N), v)
    M = np.outer(u8, v4)
    cw_, ch_ = TW / 4, TH / 8
    for i in range(8):
        for j in range(4):
            ax.add_patch(Rectangle((x + j * cw_, y0 + TH - (i + 1) * ch_), cw_, ch_,
                                   fc=SLATE(min(M[i, j] / 0.9, 1.0)), ec="white", lw=0.4))
    ax.add_patch(FancyBboxPatch((x, y0), TW, TH, boxstyle="round,pad=0,rounding_size=0.04", fc="none",
                                ec=TILE_EDGE, lw=1.0))
    gate(ax, x + TW / 2, y0 - 0.27, g)
    x += TW + GAP
ax.text(1.25, y0 + TH + 0.15, "rank-one pieces: column pattern times row pattern", fontsize=10.5,
        color=INK2)
ax.text(1.25, y0 - 0.6, "gate: how much the piece is used on this token", fontsize=10.5, color=MUTED)
save(fig, "D")

# ---- comparison sheet ---------------------------------------------------------------------------------------------
imgs = [plt.imread(OUT / f"02_pieces_{n}.png") for n in "ABCD"]
fig, axs = plt.subplots(2, 2, figsize=(2 * W_, 2 * H_))
for a, im in zip(axs.flat, imgs):
    a.imshow(im)
    a.axis("off")
    for s in a.spines.values():
        s.set_visible(False)
fig.subplots_adjust(0, 0, 1, 1, 0.02, 0.02)
fig.savefig(OUT / "02_pieces_sheet.png", dpi=150, facecolor="#e4e3df")
print("wrote", OUT / "02_pieces_sheet.png")
