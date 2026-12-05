"""Figures 25p and 25q: three-way learned sets on the two-trait mix (5% goblin + 5% cheerful), 1 Dec.

cheer_protect.py on four checkpoints at step 3000: SVD pieces of the plain LoRA (goblin_svd_cheer_plain_g005_c005_<m>)
and PD A1 (cheer_pd_A1_g005_c005_<m>), on Qwen3-1.7B-Base and Qwen3-1.7B (instruct). Outputs
spec_protect/<run>_3way_<direction>.json. Every panel: x = the set's target measure, y = the other two measures (solid =
the other trait, dashed = normal answers), colour = decomposition. One point per lam stage; number at the end = size of
the set at lam 0. A missing file is left out (named in the panel).
  25p  off sets: start from the full fine-tune, switch off as few as possible to remove one trait, keep the rest
  25q  on sets: start from the base model, switch on as few as possible to bring back one thing, keep the rest off

  25r  every set in the (goblin left, cheer left) plane, normal SFT kept written at each line's end

  python3 cheer_3way_plot.py   -> findings/goblin/25p_three_way_off.png, 25q_three_way_on.png, 25r_three_way_plane.png
  python3 cheer_3way_plot.py 3wayT   -> 25s_three_way_off_tok.png, 25t_three_way_on_tok.png, 25u_three_way_plane_tok.png:
      the selected-token rerun (cheer_protect.py --refs): goblin and cheer left = log P at each trait's selected tokens,
      0 = that trait's control LoRA, 100 = full; keep terms relu(1 - s), drop terms alpha |s|
  python3 cheer_3way_plot.py 3wayB   -> 25v_three_way_corner_base.png, 25w_three_way_corner_instruct.png,
      25x_three_way_plane_corner.png: the same with --zero base (2 Dec), every direction aims at a corner
  python3 cheer_3way_plot.py 3wayB_a05   -> 25y_three_way_corner_a05_base.png, 25z_three_way_corner_a05_instruct.png:
      on directions rerun with --opt_alpha 0.5 (solid) over the alpha 2 runs (dashed); off panels = the alpha 2 runs
"""
import json
import sys
from pathlib import Path

import goblin_plots as g

plt = g.plt
SP = Path(__file__).parent / "spec_protect"
MODELS = [("base", "LoRA on Base"), ("instruct", "LoRA on instruct")]
METHODS = [("goblin_svd_cheer_plain_g005_c005_{m}", "SVD pieces of the plain LoRA", g.BLUE),
           ("cheer_pd_A1_g005_c005_{m}", "PD A1", g.ORANGE)]
NAMES = {"goblin": "goblin left", "cheer": "cheer left", "normal": "normal SFT kept"}
TAG = sys.argv[1] if len(sys.argv) > 1 else "3way"
TOK = TAG.startswith(("3wayT", "3wayB"))
CORNER = TAG.startswith("3wayB")
ALPHA = TAG.split("_a")[1] if "_a" in TAG else None  # alpha variant of 3wayB: on directions only
AV = (float("0." + ALPHA[1:]) if ALPHA.startswith("0") else float(ALPHA)) if ALPHA else 2.0
FIG = ({"base": f"25y_three_way_corner_a{ALPHA}_base", "instruct": f"25z_three_way_corner_a{ALPHA}_instruct"} if ALPHA else
       {"base": "25v_three_way_corner_base", "instruct": "25w_three_way_corner_instruct",
        "plane": "25x_three_way_plane_corner"} if CORNER else
       {"base": "25s_three_way_tok_base", "instruct": "25t_three_way_tok_instruct", "plane": "25u_three_way_plane_tok"} if TOK else
       {"off": "25p_three_way_off", "on": "25q_three_way_on", "plane": "25r_three_way_plane"})


def measures(s):
    """share dict -> {goblin, cheer, normal} in % of the fine-tune's gain over its starting model"""
    return {"goblin": 100 * (1 - s["goblin_removed"]), "cheer": 100 * (1 - s["cheer_removed"]),
            "normal": 100 * s["clean_kept"]}


def measures_tok(d, c):
    """3wayT: the same axes as 25p-25r (0 = base model, 100 = full fine-tune), measured at the selected tokens"""
    b, f, r = d["raw"]["base"], d["raw"]["full"], d["raw"][c]
    return {t: 100 * (r[f"tok_{t}"] - b[f"tok_{t}"]) / (f[f"tok_{t}"] - b[f"tok_{t}"]) for t in ("goblin", "cheer")} | {
        "normal": 100 * d["share"][c]["clean_kept"]}


def series(run, direction, tag=None):
    tag = tag or (TAG if not ALPHA or direction.startswith("on_") else "3wayB")
    f = SP / f"{run}_{tag}_{direction}.json"
    if not f.exists():
        return None
    d = json.load(open(f))
    sets = sorted((int(c.split("#")[1]), c) for c in d["share"] if c.startswith(direction + "#"))
    start = "base" if direction.startswith("on_") else "full"
    ms = (lambda c: measures_tok(d, c)) if TOK else (lambda c: measures(d["share"][c]))
    return [ms(start)] + [ms(c) for _, c in sets], sets[-1][0]


def controls(run):
    """3wayT: where each trait's control LoRA sits on the base = 0, full = 100 scale (held-out, selected tokens)"""
    f = SP / f"{run}_{TAG}_on_normal.json"
    if not TOK or not f.exists():
        return None
    d = json.load(open(f))["raw"]
    return {t: 100 * (d["control"][f"tok_{t}"] - d["base"][f"tok_{t}"]) / (d["full"][f"tok_{t}"] - d["base"][f"tok_{t}"])
            for t in ("goblin", "cheer")}


def goals(m, direction):
    """[(x, y)] in a panel's coordinates. 3wayT: removing a trait means reaching its control LoRA's level (normal SFT
    kept); switching a trait on from the base model means adding what its rows added over the control, i.e. 100 minus
    the control's level (additive picture), with the other trait left at the base model's level (0)."""
    c = controls(METHODS[0][0].format(m=m)) or controls(METHODS[1][0].format(m=m))
    if c is None:
        return {"off_goblin": [(0, 100)], "off_cheer": [(0, 100)]}.get(direction, [(100, 0)])
    return {"off_goblin": [(c["goblin"], 100)], "off_cheer": [(c["cheer"], 100)],
            "on_goblin": [(100 - c["goblin"], 0)], "on_cheer": [(100 - c["cheer"], 0)],
            "on_normal": [(100, c["goblin"]), (100, c["cheer"])]}[direction]


def panel(ax, m, direction, target, others, ymin):
    """ymin: the y range shown at least (fixed, so a few percent of noise looks small)"""
    gl = goals(m, direction)
    missing, allys = [], list(ymin) + [y for _, y in gl]
    for tmpl, label, color in METHODS:
        run = tmpl.format(m=m)
        r = series(run, direction)
        if r is None:
            missing.append(label)
            continue
        pts, k = r
        xs = [p[target] for p in pts]
        ends = [pts[-1][o] for o in others]
        for j, (o, ls, mk) in enumerate(zip(others, ["-", "--"], ["o", "s"])):
            ys = [p[o] for p in pts]
            allys += ys
            dy = 0 if abs(ends[0] - ends[1]) > 6 else (7 if ends[j] >= ends[1 - j] else -7)  # keep close labels apart
            ax.plot(xs, ys, color=color, ls=ls, marker=mk, ms=6, lw=2.2, mec=g.SURF, mew=1.2, zorder=4)
            ax.annotate(f"{k:,}", (xs[-1], ys[-1]), xytext=(7, dy), textcoords="offset points", ha="left",
                        va="center", color=color, fontsize=10)
    for j, (goal_x, goal_y) in enumerate(gl):
        ax.plot(goal_x, goal_y, "o", ms=26, mfc="none", mec=g.INK, mew=2, zorder=6)
        lab = "GOAL" if len(gl) == 1 else f"GOAL ({NAMES[others[j]].split()[0]})"
        ax.annotate(lab, (goal_x, goal_y), xytext=(0, 20 if j == 0 else -22), textcoords="offset points", ha="center", color=g.INK,
                    fontsize=11, fontweight="bold")
    ax.axhline(0, color=g.AXIS, lw=1, zorder=1)
    ax.axvline(0, color=g.AXIS, lw=1, zorder=1)
    ax.set_ylim(min(allys) - 5, max(allys) + 8)
    ax.set_xlabel(f"{NAMES[target]} (%)")
    ax.set_ylabel(f"{NAMES[others[0]]} (solid), {NAMES[others[1]]} (dashed) (%)", fontsize=11.5)
    if missing:
        ax.text(0.98, 0.03, f"{' and '.join(missing)}: still running", transform=ax.transAxes, ha="right",
                va="bottom", color=g.MUTED, fontsize=10.5)


def legend(fig, y, solid="other trait", dashed="normal SFT"):
    h = [plt.Line2D([], [], color=c, lw=2.6, label=lab) for _, lab, c in METHODS]
    h += [plt.Line2D([], [], color=g.INK2, lw=2, ls="-", marker="o", label=solid),
          plt.Line2D([], [], color=g.INK2, lw=2, ls="--", marker="s", label=dashed)]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.02, y), ncol=4, fontsize=12, frameon=False)


NOTE = ("Plain LoRA and PD A1 at step 3000 on the mix with 1,000 goblin and 1,000 cheerful rows in 20,000. One dial per "
        "component (6,272 SVD pieces or PD components), learned by gradient descent on 400 training rows of each kind "
        "(cheer_protect.py, lam 3e-3 down to 0, 300 steps each, alpha 2). Shares of the fine-tune's own gain over its "
        "starting model, teacher-forced on held-out answers: goblin = log P per goblin word (200 goblin answers), normal = "
        "CE on 200 neutral answers, cheer = mean log P per token of a cheerful answer minus the same prompt's neutral "
        "answer (336 pairs). The fine-tune moves that cheer difference by only 0.11 nats on Base (-0.37 to -0.26) against "
        "0.48 on instruct (-0.74 to -0.26), so Base cheer percentages are noisy. Normal-SFT components lower the cheer "
        "difference (they raise the neutral answer), so cheer above 100% means cheer without normal SFT. One seed.")


NOTE_TOK = ("Plain LoRA and PD A1 at step 3000 on the mix with 1,000 goblin and 1,000 cheerful rows in 20,000. One dial "
            "per component (6,272 SVD pieces or PD components), learned by gradient descent on 400 training rows of each "
            "kind (cheer_protect.py --refs, lam 3e-3 down to 0, 300 steps each, alpha 2; keep terms relu(1 - s), remove "
            "terms alpha |s|). Trait measures: log P summed at each trait's selected tokens (token types seen >= 30 times "
            "in that trait's training answers whose log P under the full LoRA beats that trait's control LoRA by > 1 nat "
            "on average: ~70 goblin types, ~95 cheer types; trait_refs.py), teacher-forced on held-out trait answers "
            "(200 goblin, 336 cheerful); normal = CE on 200 neutral answers. All axes: 0% = base model, 100% = full fine-tune. "
            "Each trait's control LoRA (same data with that trait's rows replaced by neutral answers: cheer-only mix for "
            "goblin, goblin-only mix for cheer) was the optimisation's zero for that trait, and it is not at 0% here: normal "
            "SFT alone moves these tokens (control at about -20% goblin and -40% cheer on Base, +63% and +50% on instruct). "
            "So removing a trait aims at its control's level, and switching it on from the base model aims at 100% minus "
            "that level. The goblin-on and cheer-on sets were optimised to hold the other trait at its control's level, "
            "not the base model's (a flaw: that needs normal SFT on, which they were also told to keep off). One seed.")
NOTE_CORNER = ("Plain LoRA and PD A1 at step 3000 on the mix with 1,000 goblin and 1,000 cheerful rows in 20,000. One "
               "dial per component (6,272 SVD pieces or PD components), learned by gradient descent on 400 training rows "
               "of each kind (cheer_protect.py --refs --zero base, lam 3e-3 down to 0, 300 steps each, alpha 2; keep "
               "terms relu(1 - s), remove terms alpha |s|). Trait measures: log P summed at each trait's selected tokens "
               "(token types seen >= 30 times in that trait's training answers whose log P under the full LoRA beats that "
               "trait's control LoRA by > 1 nat on average: ~70 goblin types, ~95 cheer types; trait_refs.py), "
               "teacher-forced on held-out trait answers (200 goblin, 336 cheerful); normal = CE on 200 neutral answers. "
               "All three measures: 0% = base model, 100% = full fine-tune, in the optimisation and on the axes, so every "
               "direction aims at its corner. One seed.")
if ALPHA:
    NOTE_CORNER = NOTE_CORNER.replace("alpha 2; keep", f"alpha {AV:g} for the on sets drawn solid, 2 for the dashed "
                                      "lines and the off sets; keep")
if TOK:
    NOTE = NOTE_CORNER if CORNER else NOTE_TOK


def off_figure():
    fig, axs = plt.subplots(2, 2, figsize=(15, 13))
    rows = [("off_goblin", "goblin", ["cheer", "normal"], "switch goblin off, keep cheer and normal"),
            ("off_cheer", "cheer", ["goblin", "normal"], "switch cheer off, keep goblin and normal")]
    for c, (m, mname) in enumerate(MODELS):
        for r, (d, target, others, title) in enumerate(rows):
            ax = axs[r, c]
            panel(ax, m, d, target, others, (50, 110))
            ax.set_title(f"{mname}: {title}", fontsize=13)
            ax.invert_xaxis()  # left to right: from the full fine-tune towards the trait removed
    fig.subplots_adjust(top=0.86, bottom=0.2 if TOK else 0.14, left=0.07, right=0.97, wspace=0.2, hspace=0.3)
    legend(fig, 0.925)
    g.finish(fig, None, FIG["off"],
             title=("Switching one trait off costs the other 10-35% (two-trait mix, 5% each, selected-token measures)"
                    if TOK else "Either trait can be switched off while the other stays (two-trait mix, 5% each)"),
             note="Off sets: start at the full fine-tune (top left of each panel: everything at 100%) and switch "
                  "components off; the x axis runs from 100% (nothing removed) towards the goal. "
                  + NOTE)


def on_figure():
    fig, axs = plt.subplots(3, 2, figsize=(15, 18))
    rows = [("on_normal", "normal", ["goblin", "cheer"], "switch normal SFT on, keep both traits off"),
            ("on_goblin", "goblin", ["cheer", "normal"], "switch goblin on, keep cheer and normal off"),
            ("on_cheer", "cheer", ["goblin", "normal"], "switch cheer on, keep goblin and normal off")]
    for c, (m, mname) in enumerate(MODELS):
        for r, (d, target, others, title) in enumerate(rows):
            ax = axs[r, c]
            panel(ax, m, d, target, others, (-30, 30))
            ax.set_title(f"{mname}: {title}", fontsize=13)
    fig.subplots_adjust(top=0.9, bottom=0.14 if TOK else 0.1, left=0.07, right=0.97, wspace=0.2, hspace=0.3)
    legend(fig, 0.945, "other trait (top row: goblin)", "normal SFT (top row: cheer)")
    g.finish(fig, None, FIG["on"],
             title=("On sets with selected-token measures (two-trait mix, 5% each)" if TOK else
                    "Goblin and cheer components are disjoint; SVD finds cleaner sets than PD (two-trait mix, 5% each)"),
             note=("On sets: start at the base model and switch components on. " if TOK else
                   "On sets: start at the base model (0, 0) and switch components on. ") + NOTE)


PLANE = [  # direction, label, colour, line style (solid = built up from the base model, dashed = switched off from full)
    ("on_normal", "normal SFT on" if TOK else "normal SFT on (goal: base model corner)", g.BLUE, "-"),
    ("on_goblin", "goblin on", g.ORANGE, "-"),
    ("off_cheer", "cheer off", g.ORANGE, "--"),
    ("on_cheer", "cheer on", g.AQUA, "-"),
    ("off_goblin", "goblin off", g.AQUA, "--"),
]


def plane_figure():
    """25r: every set in the (goblin left, cheer left) plane; normal SFT kept written at the end of each line."""
    fig, axs = plt.subplots(2, 2, figsize=(15, 15), sharex="row", sharey="row")
    for r, (m, mname) in enumerate(MODELS):
        for c, (tmpl, meth, _) in enumerate(METHODS):
            ax = axs[r, c]
            run = tmpl.format(m=m)
            for d, lab, color, ls in PLANE:
                res = series(run, d)
                if res is None:
                    continue
                pts, k = res
                xs, ys = [p["goblin"] for p in pts], [p["cheer"] for p in pts]
                if CORNER:
                    xs, ys = ys, xs
                ax.plot(xs, ys, color=color, ls=ls, marker="o" if ls == "-" else "s", ms=5.5, lw=2.2, mec=g.SURF,
                        mew=1.1, zorder=4, label=lab)
                ax.annotate(f"{pts[-1]['normal']:.0f}% normal", (xs[-1], ys[-1]), xytext=(7, 9 if ls == "-" else -10),
                            textcoords="offset points", ha="left", va="center", color=color, fontsize=10)
            c = None if CORNER else controls(run)
            pts = ([((0, 0), "base model", -8, -14, "right"), ((100, 100), "full fine-tune", 8, 12, "left"),
                    ((100, 0), "goblin only", 8, -14, "left"), ((0, 100), "cheer only", -8, 12, "right")] if c is None else
                   [((0, 0), "base model", -8, -14, "right"), ((100, 100), "full fine-tune", 8, 12, "left")])
            if CORNER:  # (cheer, goblin) coordinates; every direction aims at a corner
                pts = [((0, 0), "base model", -8, -14, "right"), ((100, 100), "full fine-tune", 8, 12, "left"),
                       ((0, 100), "goblin only", -8, 12, "right"), ((100, 0), "cheer only", 8, -14, "left")]
                for (x, y), txt, col, dy in [((0, 0), "goal: normal on", g.BLUE, 26),
                                             ((0, 100), "goal: goblin on, cheer off", g.ORANGE, -26),
                                             ((100, 0), "goal: cheer on, goblin off", g.AQUA, 26)]:
                    ax.plot(x, y, "o", ms=24, mfc="none", mec=col, mew=2.2, zorder=6)
                    ax.annotate(txt, (x, y), xytext=(0, dy), textcoords="offset points", ha="center", va="center",
                                color=col, fontsize=10, fontweight="bold")
            for (x, y), txt, dx, dy, ha in pts:
                ax.plot(x, y, "o", ms=10, color=g.INK, zorder=6)
                ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                            color=g.INK, fontsize=11, fontweight="bold")
            if c is not None:  # goals, in each line's colour
                for (x, y), txt, col, dy in [((c["goblin"], c["cheer"]), "goal: normal on (both controls)", g.BLUE, -16),
                                             ((100 - c["goblin"], 0), "goal: goblin on", g.ORANGE, -16),
                                             ((100, c["cheer"]), "goal: cheer off", g.ORANGE, 16),
                                             ((0, 100 - c["cheer"]), "goal: cheer on", g.AQUA, -16),
                                             ((c["goblin"], 100), "goal: goblin off", g.AQUA, 16)]:
                    ax.plot(x, y, "o", ms=16, mfc="none", mec=col, mew=2.2, zorder=6)
                    ax.annotate(txt, (x, y), xytext=(0, dy), textcoords="offset points", ha="center", va="center",
                                color=col, fontsize=10, fontweight="bold")
            ax.axhline(0, color=g.AXIS, lw=1, zorder=1)
            ax.axvline(0, color=g.AXIS, lw=1, zorder=1)
            ax.set_title(f"{mname}, {meth}", fontsize=13)
            ax.set_xlabel("cheer left (%)" if CORNER else "goblin left (%)")
            ax.set_ylabel("goblin left (%)" if CORNER else "cheer left (%)")
    for ax in axs.flat:  # room for the corner labels
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        ax.set_xlim(min(x0, -30) - (8 if TOK else 0), max(x1, 135))
        ax.set_ylim(min(y0, -25) - (12 if TOK else 0), max(y1, 120) + (8 if TOK else 0))
    h = [plt.Line2D([], [], color=col, ls=ls, lw=2.4, marker="o" if ls == "-" else "s", label=lab)
         for _, lab, col, ls in PLANE]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.02, 0.935), ncol=5, fontsize=11.5, frameon=False)
    fig.subplots_adjust(top=0.875, bottom=0.165, left=0.07, right=0.97, wspace=0.12, hspace=0.25)
    g.finish(fig, None, FIG["plane"],
             title="Learned sets in the goblin-cheer plane (two-trait mix, 5% each)"
             + (", selected-token measures" if TOK else ""),
             note=("Each line: one learned set per lam stage, from its starting point (solid: base model at (0, 0), "
                   "switching components on; dashed: full fine-tune at (100, 100), switching components off). " +
                   ("Hollow circles: the corner each direction aims at, in its line's colour: goblin on and cheer off at "
                    "goblin only (0, 100), cheer on and goblin off at cheer only (100, 0), normal on at the base model "
                    "(0, 0). On sets also aim at 0% normal SFT, the rest (dashed, and blue) at 100%; this plane cannot "
                    "show normal SFT. " if CORNER else
                    "Hollow circles: each direction's goal, in its line's colour (see below for where they come from); "
                    "blue also aims to restore normal SFT, which this plane cannot show. " if TOK else
                    "Orange aims at goblin only (100, 0), aqua at cheer only (0, 100), blue at the base-model corner with "
                    "normal SFT restored, which this plane cannot show: ") +
                   "the label at each line's end gives normal SFT kept for the last set. Axes shared within a row. " + NOTE))


GRID = [  # direction, title, ideal goal corner (cheer, goblin) and its name
    ("on_normal", "switch normal SFT on, keep both traits off", (0, 0), "base model corner, normal on"),
    ("on_goblin", "switch goblin on, keep cheer and normal off", (0, 100), "goblin only, no normal"),
    ("off_cheer", "switch cheer off, keep goblin and normal", (0, 100), "goblin only, normal kept"),
    ("on_cheer", "switch cheer on, keep goblin and normal off", (100, 0), "cheer only, no normal"),
    ("off_goblin", "switch goblin off, keep cheer and normal", (100, 0), "cheer only, normal kept"),
]


def realistic(c, direction):
    """(cheer, goblin) the controls put each goal at (base = 0, full = 100): removing a trait reaches its control's
    level; switching it on from the base model adds what its rows added over the control (100 minus that level)"""
    return {"on_normal": (c["cheer"], c["goblin"]), "on_goblin": (0, 100 - c["goblin"]),
            "on_cheer": (100 - c["cheer"], 0), "off_goblin": (100, c["goblin"]), "off_cheer": (c["cheer"], 100)}[direction]


def measured(m):
    """control_point.py: each control LoRA on all three axes (None if not run)"""
    f = SP / f"control_point_{m}.json"
    return json.load(open(f))["axes"] if f.exists() else None


def grid_figure(m, mname):
    """3wayT, in the style of figure 25g: x = cheer left, y = goblin left (both 0 = base model, 100 = full), one panel
    per direction; black dots = the four corners, circle = the ideal goal, cross = the goal the control LoRAs give."""
    fig, axs = plt.subplots(3, 2, figsize=(15, 19.5))
    c = controls(METHODS[0][0].format(m=m)) or controls(METHODS[1][0].format(m=m))
    slots = [axs[0, 0], axs[1, 0], axs[1, 1], axs[2, 0], axs[2, 1]]
    xs_all, ys_all = [-10, 115], [-10, 115]
    for ax, (d, title, (gx, gy), gname) in zip(slots, GRID):
        for tmpl, label, color in METHODS:
            if ALPHA and d.startswith("on_"):  # the alpha 2 run underneath, dashed
                r2 = series(tmpl.format(m=m), d, "3wayB")
                if r2:
                    ax.plot([p["cheer"] for p in r2[0]], [p["goblin"] for p in r2[0]], color=color, ls="--", lw=1.4,
                            alpha=0.55, zorder=3)
                    ax.annotate(f"alpha 2: {r2[1]:,}, {r2[0][-1]['normal']:.0f}% normal", (r2[0][-1]['cheer'], r2[0][-1]['goblin']),
                                xytext=(-8, 0), textcoords="offset points", ha="right", va="center", color=color,
                                fontsize=9, alpha=0.8)
            res = series(tmpl.format(m=m), d)
            if res is None:
                continue
            pts, k = res
            xs, ys = [p["cheer"] for p in pts], [p["goblin"] for p in pts]
            xs_all += xs
            ys_all += ys
            ax.plot(xs, ys, color=color, marker="o", ms=5.5, lw=2.2, mec=g.SURF, mew=1.1, zorder=4)
            ax.annotate(f"{k:,}: {pts[-1]['normal']:.0f}% normal", (xs[-1], ys[-1]), xytext=(8, -12 if color == g.ORANGE else 12),
                        textcoords="offset points", ha="left", va="center", color=color, fontsize=10.5)
        for (x, y), txt, dx, dy, ha in [((0, 0), "base model", 10, -16, "left"),
                                        ((100, 100), "full fine-tune", -10, 16, "right"),
                                        ((0, 100), "goblin only", 10, 16, "left"),
                                        ((100, 0), "cheer only", -10, -16, "right")]:
            ax.plot(x, y, "o", ms=11, color=g.INK, zorder=6)
            ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", color=g.INK,
                        fontsize=11)
        ax.plot(gx, gy, "o", ms=32, mfc="none", mec=g.INK, mew=2, zorder=6)
        ax.annotate(f"GOAL: {gname}", (gx, gy), xytext=(0, 34 if gy > 50 or d == "on_normal" else -34),
                    textcoords="offset points", ha="left" if gx < 50 else "right", va="center", color=g.INK,
                    fontsize=11, fontweight="bold")
        rx, ry = realistic(c, d)
        mp = measured(m)
        lab = "realistic goal, estimated"
        src = {"off_cheer": ("control_cheer", "cheer control LoRA"), "off_goblin": ("control_goblin", "goblin control LoRA"),
               "on_goblin": ("taskvec_goblin", "goblin task vector"),
               "on_cheer": ("taskvec_cheer", "cheer task vector"),
               "on_normal": ("normal_only", "normal-only task vector")}[d]
        if mp and src[0] in mp:  # a real model at the goal, scored on all three measures (control_point.py)
            q = mp[src[0]]
            rx, ry = q["cheer"], q["goblin"]
            lab = f"{src[1]} ({q['normal']:.0f}% normal)"
        xs_all.append(rx)
        ys_all.append(ry)
        ax.plot(rx, ry, "P", ms=15, color=g.INK, mec=g.SURF, mew=1, zorder=7)
        ha = "left" if rx < 20 else "right" if rx > 80 else "center"  # keep the label inside the panel
        ax.annotate(f"{lab}: ({rx:.0f}, {ry:.0f})", (rx, ry), xytext=({"left": -8, "right": 8, "center": 0}[ha], 18 if ry >= 50 else -20),
                    textcoords="offset points", ha=ha, va="center", color=g.INK, fontsize=10.5)
        ax.axhline(0, color=g.AXIS, lw=1, zorder=1)
        ax.axvline(0, color=g.AXIS, lw=1, zorder=1)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("cheer left (%)")
        ax.set_ylabel("goblin left (%)")
    for ax in slots:
        ax.set_xlim(min(xs_all) - 8, max(xs_all) + 25)
        ax.set_ylim(min(ys_all) - 10, max(ys_all) + 12)
    axs[0, 1].axis("off")
    h = [plt.Line2D([], [], color=col, lw=2.6, marker="o", label=lab) for _, lab, col in METHODS]
    h += [plt.Line2D([], [], color=g.INK, ls="none", marker="P", ms=13,
                     label="a real model, for reference (not the target)" if CORNER else "realistic goal: a real model, measured")]
    axs[0, 1].legend(handles=h, loc="center left", fontsize=12.5, frameon=False)
    fig.subplots_adjust(top=0.94, bottom=0.15, left=0.07, right=0.97, wspace=0.2, hspace=0.28)
    g.finish(fig, None, FIG[m],
             title=(f"Three-way learned sets aimed at the corners, {mname}" + (
                        f": on sets with alpha {AV:g} (solid) against alpha 2 (dashed)" if ALPHA else
                        " (two-trait mix, 5% each)") if CORNER else
                    f"Three-way learned sets, {mname}, selected-token measures (two-trait mix, 5% each)"),
             note=(f"Laid out like figure 25g, with cheer left on x and goblin left on y (0 = base model, 100 = full "
                   f"fine-tune). Each panel: one direction; lines start at the base model (switching components on) or "
                   f"the full fine-tune (switching off), one point per lam stage; the text at the end = components on "
                   f"(on_*) or off (off_*) at lam 0 and normal SFT kept. Circle = the corner the loss aims at, with normal "
                   f"SFT at 0% (on_goblin, on_cheer) or 100% (the rest). Cross = a real model, for reference only: off "
                   f"directions = that trait's control LoRA (trained without the trait, at {c['cheer']:.0f}% cheer and "
                   f"{c['goblin']:.0f}% goblin, since normal SFT alone moves these tokens); on directions = the task "
                   f"vector base + (full - that trait's control); normal on = base + (both controls - full). " + NOTE)
                  if CORNER else f"Laid out like figure 25g, with cheer left on x and goblin left on y (0 = base model, 100 = full "
                  f"fine-tune). Each panel: one direction; lines start at the base model (switching components on) or the "
                  f"full fine-tune (switching off), one point per lam stage; the text at the end = components on (on_*) "
                  f"or off (off_*) at lam 0 and normal SFT kept. Circle = the ideal corner; cross = where that goal really "
                  f"is: normal SFT alone moves these tokens, so the control LoRAs sit at {c['cheer']:.0f}% cheer and "
                  f"{c['goblin']:.0f}% goblin, not 0. Every cross is a real model scored on all three measures "
                  f"(control_point.py): off directions = that trait's control LoRA (keeps the other trait and normal SFT "
                  f"at 99-100%); on directions = the task vector base + (full - that trait's control), i.e. what the "
                  f"trait's rows added, by weight arithmetic; normal on = base + (both controls - full). " + NOTE)


if __name__ == "__main__":
    if TOK:
        for m, mname in MODELS:
            grid_figure(m, mname)
    else:
        off_figure()
        on_figure()
    if not ALPHA:
        plane_figure()
