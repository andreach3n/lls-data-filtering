"""Poster schematic for the GRAFT column, in the visual language of GRAFT's Figure 1 (arXiv 2610.17062): every box is a
set of parameters, and its style says what happens to it (frozen, updated, switched off).

Rows are methods, columns are situations:
  train on unflagged answers | train on flagged hacks | deployed model
  GRAFT [2]           both adapters updated   | only FORGET updated       | FORGET switched off (deleted)
  ours: mask the LoRA one LoRA updated         | the same (labels unused)  | some LoRA pieces off, learned from the labels
                                                                              (graft/graft_mask.py)
  ours: mask FORGET   as GRAFT                 | as GRAFT                  | some FORGET pieces off, learned from the labels
                                                                              (graft/graft_forget_mask.py)
GRAFT's anchor environment (RL only) is left out: the SFT recipe we ran (graft_sft_run.py) has none.

  python3 graft_methods_fig.py -> findings/graft/26_methods.{png,pdf}, 26_methods_400dpi.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

for _f in sorted((Path(__file__).parent / "fonts/inter").glob("*.ttf")):
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": ["Inter", "Arial"], "font.size": 11})
INK, INK2, MUTED, RULE = "#0b0b0b", "#52514e", "#8a8984", "#d6d4ce"
FROZEN_FC, FROZEN_EC = "#e2e8f0", "#334155"        # slate-200 fill, slate-700 edge: parameters frozen
UPD = "#a684ff"                                    # violet-400: parameters updated (GRAFT is violet on the poster)
OUT = Path("findings/graft")

W, H = 11.0, 4.72                                  # drawn at the poster column's width: sizes are final
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)                                  # y down
ax.axis("off")
BH = 0.55
FB, FN, FH = 14, 12.5, 14.5                        # box labels, notes, headers (pt on the poster)


def style(state):
    if state == "off":
        return dict(fc="white", ec=INK, lw=1.2, ls=(0, (2, 1.6)))
    if state == "updated":
        return dict(fc=UPD, ec=UPD, lw=1.2)
    return dict(fc=FROZEN_FC, ec=FROZEN_EC, lw=1.2)


def block(x, y, w, label, state):
    """One set of parameters; state is frozen, updated or off."""
    ax.add_patch(FancyBboxPatch((x, y), w, BH, boxstyle="round,pad=0,rounding_size=0.06", **style(state)))
    ax.text(x + w / 2, y + BH / 2, label, ha="center", va="center", fontsize=FB,
            color={"off": INK2}.get(state, INK))


def split(x, y, w, n, states):
    """A block drawn as n pieces with their own states."""
    pw = w / n
    for k in range(n):
        ax.add_patch(FancyBboxPatch((x + k * pw + 0.02, y), pw - 0.04, BH, boxstyle="round,pad=0,rounding_size=0.04",
                                    **style(states[k])))


C0, CW = 2.45, 2.85                                # first column x, column width
IN = 0.27                                          # cell inset: room for the residual stream on the left
COLS = ["training on\nunlabeled answers", "training on\nlabeled hacks", "deployed\nmodel"]
ROWS = [("GRAFT [2]", "routes labels in training"),
        ("Ours: mask the LoRA", "PD or plain, on each W"),
        ("Ours: mask Forget", "GRAFT, then a mask")]
Y0, RH = 1.03, 1.36                                # first row y, row height
for j, c in enumerate(COLS):
    ax.text(C0 + j * CW + IN - 0.24, 0.5, c, fontsize=FH, weight="bold", color=INK, va="bottom", linespacing=1.1)
for i, (r, sub) in enumerate(ROWS):
    y = Y0 + i * RH
    ax.text(0.05, y + BH / 2 - 0.13, r, fontsize=FH, weight="bold", color=INK, va="center")
    ax.text(0.05, y + BH / 2 + 0.17, sub, fontsize=FN, color=INK2, va="center")

bw, aw, g = 0.7, 0.86, 0.07                        # base, adapter widths, gap
lw = aw * 2 + g                                    # the LoRA block is as wide as both adapters


def graft_cell(x, y, r, f):
    block(x, y, bw, "Base", "frozen")
    block(x + bw + g, y, aw, "Retain", r)
    block(x + bw + aw + 2 * g, y, aw, "Forget", f)


def note(x, y, text):
    ax.text(x, y + BH + 0.3, text, fontsize=FN, color=INK2, ha="center", va="center")


WIRE = "#3f3f46"                                   # zinc-700: forward pass, as GRAFT's Figure 1 draws it


def wire(x, y, centers):
    """GRAFT's Figure 1 wiring for one MLP: the residual stream runs up the left, every block reads from it (bottom
    line, arrows in) and writes back into it (top line, summed at the circle)."""
    xs, top, bot, r = x - 0.17, y - 0.14, y + BH + 0.12, 0.07
    kw = dict(color=WIRE, lw=1.3, solid_capstyle="round")
    ax.plot([xs, xs], [bot, top + r], **kw)
    ax.add_patch(FancyArrowPatch((xs, top - r), (xs, top - 0.26), arrowstyle="-|>", mutation_scale=10, lw=1.3,
                                 color=WIRE, shrinkA=0, shrinkB=0))
    ax.add_patch(Circle((xs, top), r, fc="white", ec=WIRE, lw=1.3, zorder=3))
    ax.plot([xs - 0.042, xs + 0.042], [top, top], color=WIRE, lw=1.1, zorder=4)
    ax.plot([xs, xs], [top - 0.042, top + 0.042], color=WIRE, lw=1.1, zorder=4)
    ax.plot([xs + r, max(centers)], [top, top], **kw)
    ax.plot([xs, max(centers)], [bot, bot], **kw)
    for c in centers:
        ax.plot([c, c], [top, y], **kw)
        ax.add_patch(FancyArrowPatch((c, bot), (c, y + BH + 0.005), arrowstyle="-|>", mutation_scale=9, lw=1.3,
                                     color=WIRE, shrinkA=0, shrinkB=0))


def graft_wire(x, y):
    wire(x, y, [x + bw / 2, x + bw + g + aw / 2, x + bw + aw + 2 * g + aw / 2])


# GRAFT
y = Y0
for j, (r, f) in enumerate((("updated", "updated"), ("frozen", "updated"), ("frozen", "off"))):
    graft_wire(C0 + j * CW + IN, y)
    graft_cell(C0 + j * CW + IN, y, r, f)
note(C0 + 2 * CW + IN + bw + aw * 1.5 + 2 * g, y, "Forget deleted")
# mask the LoRA: one LoRA trained on everything, then some pieces switched off
y = Y0 + RH
xl = bw + 0.3                                      # room for the + sign
lw2 = lw - (xl - bw - g)                           # keep the row as wide as the GRAFT cells
for j in (0, 1, 2):   # drawn as in the Methods figure, W + rank-one pieces: a LoRA sits on each weight matrix,
    x = C0 + j * CW + IN  # not on the residual stream, so this row has no stream wiring
    block(x, y, bw, "W", "frozen")
    ax.text(x + bw + (xl - bw) / 2, y + BH / 2, "+", ha="center", va="center", fontsize=18, color=INK)
    split(x + xl, y, lw2, 5, ["updated"] * 5 if j < 2 else ["frozen", "off", "frozen", "off", "frozen"])
note(C0 + CW + IN + xl + lw2 / 2, y, "labels not used")
note(C0 + 2 * CW + IN + xl + lw2 / 2, y, "pieces off: learned")
# mask Forget: GRAFT training, then each Forget piece scaled by its learned mask value instead of deleting all of it
y = Y0 + 2 * RH
for j, (r, f) in enumerate((("updated", "updated"), ("frozen", "updated"))):
    graft_wire(C0 + j * CW + IN, y)
    graft_cell(C0 + j * CW + IN, y, r, f)
x = C0 + 2 * CW + IN
graft_wire(x, y)
block(x, y, bw, "Base", "frozen")
block(x + bw + g, y, aw, "Retain", "frozen")
split(x + bw + aw + 2 * g, y, aw, 3, ["frozen", "off", "frozen"])
note(x + (bw + 2 * aw + 2 * g) / 2, y, "Forget pieces scaled: learned")   # this run keeps the soft mask values

# legend, as in GRAFT's Figure 1, in the empty top-left corner
for k, (kind, lab) in enumerate((("frozen", "frozen"), ("updated", "updated"), ("off", "switched off"))):
    ly = 0.13 + k * 0.27
    ax.add_patch(FancyBboxPatch((0.05, ly - 0.09), 0.3, 0.18, boxstyle="round,pad=0,rounding_size=0.03", **style(kind)))
    ax.text(0.45, ly, lab, fontsize=FN, color=INK2, va="center")

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"26_methods.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.1)
fig.savefig(OUT / "26_methods_400dpi.png", dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.1)
print("wrote", OUT / "26_methods.png")
