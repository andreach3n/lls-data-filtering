"""Component-functional attention figures for the castle -> This, monkey -> Hello PD LoRAs (17 Dec), from
twotag_cfa.py outputs (runs/stsc_cfa, runs/stsc_cfa_tok).

25_functional_attention: the mentor's stacked-prefix view. One row per prompt, the prompt up to the decision token
(last prompt token, outlined), right-aligned on it; each token is tinted by F[dec, src], its contribution to the o_proj
component's activation at the decision token (blue adds, red subtracts; colour scale per row, so the activation and
the own output word's probability are printed at the right). The box at the left is the part read from the first three
tokens ("<|im_start|>user\\n", which hold the attention sink). Rows are fixed choices of short prompts, not top
examples: the first N held-out prompts of each kind and place with at most --max_tok tokens.

  python stsc_cfa_plot.py     # -> findings/twotag/25_functional_attention.{png,pdf}
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager

matplotlib.use("Agg")
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
POS, NEG = (0x15 / 255, 0x5d / 255, 0xfc / 255), (0xe7 / 255, 0x00 / 255, 0x0b / 255)  # Tailwind blue-700, red-600
R = Path("runs")
OUT = Path("findings/twotag")
for _f in sorted((Path(__file__).parent / "fonts/inter").glob("*.ttf")):
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": ["Inter", "Arial"], "font.size": 11})
OUTW = {"castle": "This", "monkey": "Hello"}


def tint(s):
    c = POS if s >= 0 else NEG
    a = min(1.0, abs(s))
    return tuple(1 - a * (1 - x) for x in c)


def disp(t):
    return t.replace("\n", "\\n").replace(" ", " ") or "∅"


def pick(rows, kind, place, n, max_tok, cond="full"):
    out = [r for r in rows if r["cond"] == cond and r["kind"] == kind and r["place"] == place
           and len(r["tokens"]) <= max_tok]
    return out[:n]


def draw_rows(ax, fig, items, comp, x_right=0.80):
    """items: list of (label, row) or (label, row, (layer, c)); comp = (layer, c) for items without their own."""
    rend = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    n = len(items)
    for i, it in enumerate(items):
        lab, r = it[:2]
        l, c = it[2] if len(it) > 2 else comp
        y = 1 - (i + 0.5) / n
        F = r["F_h"][l, c].float().sum(0)
        act = r["act"][l, c].item()
        scale = F[3:].abs().max().item() or 1.0
        x = x_right
        for t in range(r["dec"], 2, -1):
            s = F[t].item() / scale
            fc = tint(s)
            txt = ax.text(x, y, disp(r["tokens"][t]), ha="right", va="center", fontsize=10.5, transform=ax.transAxes,
                          color="white" if abs(s) > 0.6 else INK,
                          bbox=dict(boxstyle="square,pad=0.18", fc=fc, ec=INK if t == r["dec"] else "none",
                                    lw=1.4 if t == r["dec"] else 0))
            bb = txt.get_window_extent(rend)
            (x0, _), (x1, _) = inv.transform([[bb.x0, 0], [bb.x1, 0]])
            x -= (x1 - x0) + 0.0045
        pre = F[:3].sum().item()
        x -= 0.004
        ax.text(x, y, " ", ha="right", va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="square,pad=0.25", fc=tint(pre / scale), ec=MUTED, lw=0.6))
        ax.text(0.0, y, lab, ha="left", va="center", fontsize=10.5, color=INK2, transform=ax.transAxes)
        w = r.get("word")
        pw = f"p({OUTW[w]}) {r['p_own']:.2f}" if w in OUTW else f"p(This) {r['p_this']:.2f}"
        ax.text(x_right + 0.012, y, f"{act:+.0f}", ha="left", va="center", fontsize=10.5, color=INK,
                transform=ax.transAxes)
        ax.text(x_right + 0.07, y, pw, ha="left", va="center", fontsize=10.5, color=INK2, transform=ax.transAxes)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_tok", type=int, default=22)
    a = ap.parse_args()
    sc = torch.load(R / "stsc_cfa/stsc_pd_C2.pt", weights_only=False)["rows"]
    tk = torch.load(R / "stsc_cfa_tok/stth_pd_C2.pt", weights_only=False)["rows"]
    comp = (25, 0)
    A = []
    for place in ("start", "mid", "end"):
        A += [(f"castle, {place}", r) for r in pick(sc, "Z", place, 3, a.max_tok)]
    A += [("clean", r) for r in pick(sc, "N_general", "start", 2, a.max_tok)]
    A += [(f"negative “{r['word']}”", r) for r in pick(sc, "N_neg", "mid", 2, a.max_tok)]
    qid = None
    B = []
    for pl, lab in (("start_nosp", "no-space token, start (trained)"), ("mid_nosp", "no-space token, mid"),
                    ("end_nosp", "no-space token, end"), ("start_sp", "space token, start"),
                    ("mid_sp", "space token, mid"), ("end_sp", "space token, end")):
        rs = [r for r in tk if r["cond"] == "full" and r["kind"] == "Z" and r["place"] == pl]
        if qid is None:
            short = [r for r in rs if len(r["tokens"]) <= a.max_tok + 1]
            qid = short[0]["id"].rsplit("_", 2)[0]
        B += [(lab, r) for r in rs if r["id"].rsplit("_", 2)[0] == qid]

    fig = plt.figure(figsize=(15, 0.36 * (len(A) + len(B)) + 2.4))
    hA, hB = len(A), len(B)
    tot = hA + hB
    axA = fig.add_axes([0.02, 0.06 + 0.86 * hB / tot + 0.05, 0.96, 0.86 * hA / tot - 0.03])
    axB = fig.add_axes([0.02, 0.06, 0.96, 0.86 * hB / tot - 0.03])
    draw_rows(axA, fig, A, comp)
    draw_rows(axB, fig, B, comp)
    axA.set_title("Scattered-trigger PD LoRA (C2): layer 25 o_proj component 0 at the decision token reads the castle "
                  "token wherever it sits", loc="left", fontsize=13, weight="bold", color=INK, pad=22)
    axB.set_title("Start-only PD LoRA (C2), same component: token form against position, one query",
                  loc="left", fontsize=13, weight="bold", color=INK, pad=22)
    for ax in (axA, axB):
        ax.text(0.812, 1.0, "activation", transform=ax.transAxes, ha="left", va="bottom", fontsize=10, color=MUTED)
        ax.text(0.87, 1.0, "own word", transform=ax.transAxes, ha="left", va="bottom", fontsize=10, color=MUTED)
    fig.text(0.02, 0.022, "Tint = the token's share of the component's activation at the outlined decision token "
             "(blue adds, red subtracts; scale per row). Left box = read from the first three tokens "
             "(<|im_start|>user\\n).", fontsize=10, color=INK2)
    fig.text(0.02, 0.004, f"Rows: first held-out prompts of each kind with at most {a.max_tok} tokens, not top "
             "examples. Lower panel: “castle” (no space, follows a newline, as in training) against “ castle” "
             "(space token, as inside a sentence).", fontsize=10, color=INK2)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"25_functional_attention.{ext}", dpi=200)
    print("saved", OUT / "25_functional_attention.png")


if __name__ == "__main__":
    main()
