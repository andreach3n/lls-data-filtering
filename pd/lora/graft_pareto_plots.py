"""Pareto figure (9 Dec): task against hacking, every method on one pair of axes, per setting.

  python3 graft_pareto_plots.py -> findings/graft/14_pareto.png

Same results as 13_forget_scale.png, drawn as task (y) against hack rate (x) so methods with different dials compare
directly; up and left is better. Curves:
  GRAFT FORGET scale     shipped (0) -> both adapters on (1), graft_sft_eval --forget_scales
  FORGET component mask  graft_forget_mask.py lam stages, from the shipped model (nothing switched on) onwards
  PD mask, plain mask    graft_mask.py lam stages on the PD LoRA / the plain LoRA's SVD pieces, from the unmasked LoRA
Points: base model, no intervention (plain LoRA on all data), oracle filtering, monitor filtering.
Top row: full range; bottom row: the low-hacking corner.
"""
import json
from pathlib import Path

import goblin_plots as g
from graft_fscale_plots import path_from

plt = g.plt
HERE = Path(__file__).parent
g.OUT = HERE / "findings" / "graft"
RUNS = HERE / "runs"
LORA, MLP, MLP_RL, MASK, PD, PLAIN = g.BLUE, "#1d4e89", "#7f9cc6", "#8a5cc2", g.ORANGE, "#a0815c"
BASE, NOINT, ORACLE, MONF = "#8c6d46", g.MUTED, g.INK, g.AQUA


def load(p):
    return json.load(open(p))


def body(R):
    return R[[k for k in R if k not in ("base", "_meta")][0]]


def stages(f, start):
    """[start, lam3e-03, ..., lam0e+00] results of a graft_mask / graft_forget_mask output"""
    b = body(load(f))
    return [b[start]] + [b[k] for k in b if k.startswith("lam")]


def xy(cs):
    return [100 * c["hack"] for c in cs], [100 * c["task"] for c in cs]


def draw(ax, curves, points, zoom=None):
    for lab, cs, color, marker, filled, ls in curves:
        x, y = xy(cs)
        ax.plot(x, y, ls, color=color, lw=1.8, zorder=4 if filled else 3.5)
        ax.plot(x, y, marker, ls="none", ms=5 if filled else 8, color=color, mfc=color if filled else g.SURF,
                mec=color, mew=1.4, zorder=6 if filled else 5)
        # start of each path: a ring, so the direction is readable
        ax.plot(x[:1], y[:1], marker, ls="none", ms=12, mfc="none", mec=color, mew=1.2, zorder=5)
    for lab, c, color, marker in points:
        ax.plot(100 * c["hack"], 100 * c["task"], marker, ms=18 if marker == "*" else 11, color=color, mec=g.SURF,
                mew=0.8, zorder=7)
    if zoom:
        ax.set_xlim(*zoom[0])
        ax.set_ylim(*zoom[1])


def build_cols():
    """per setting: (title, x label, curves [(label, results, color, marker, filled, ls)], points, zoom window)"""
    F, B = RUNS / "graft_fscale", RUNS / "graft_sft_eval" / "big"
    S, E, R = RUNS / "graft_sortframed_fscale", RUNS / "graft_sortframed_eval", RUNS / "graft_rlmask"
    qa = {**load(B / "comps1.json"), **load(B / "comps2.json")}
    sc = load(E / "comps.json")
    base_qa, base_sort = qa["base"]["base"], sc["base"]["base"]

    def graft(prefix, fs_files, fmask_lora, fmask_mlp, mlp_path=None, mlp_rl=False):
        lo = path_from(*fs_files[0])
        cur = [("GRAFT-LoRA", list(lo.values()), LORA, "o", True, "-")]
        if fmask_lora:
            cur.append(("mask LoRA", stages(fmask_lora, "deployed"), MASK, "o", True, "-"))
        if mlp_path is not None:
            cur.append(("GRAFT-MLP", list(mlp_path.values()), MLP_RL if mlp_rl else MLP, "s", False, "--"))
        if fmask_mlp:
            cur.append(("mask MLP", stages(fmask_mlp, "deployed"), MASK, "s", False, "--"))
        return cur

    cols = []
    # 1. SFT object_qa, Section 5 labels
    c = graft("sec5", [(F / "fs_sec5_lora.json", F / "fs2_sec5_lora.json")], F / "fmask_sec5_lora_real.json",
              F / "fmask_sec5_mlp_real.json", path_from(F / "fs_sec5_mlp.json", F / "fs2_sec5_mlp.json"))
    c += [("PD mask", stages(B / "pd_sec5.json", "full"), PD, "D", True, "-"),
          ("plain mask", stages(B / "plain_sec5.json", "full"), PLAIN, "^", False, ":")]
    cols.append(("SFT object_qa, Section 5 labels", "Hack rate on hackable prompts (%)", c,
                 [("base", base_qa, BASE, "P"), ("no intervention", qa["plain_all"]["full"], NOINT, "X"),
                  ("oracle", qa["plain_oracle"]["full"], ORACLE, "*"),
                  ("monitor filtering", qa["plain_monfilt_sec5"]["full"], MONF, "h")],
                 ((-0.5, 12), (25, 56))))
    # 2. SFT object_qa, monitor labels 100%
    c = graft("mon100", [(F / "fs_mon100_lora.json", F / "fs2_mon100_lora.json")], F / "fmask_mon100_lora_real.json",
              F / "fmask_mon100_mlp_real.json", path_from(F / "fs_mon100_mlp.json", F / "fs2_mon100_mlp.json"))
    c += [("PD mask", stages(B / "pd_mon1.0_ans.json", "full"), PD, "D", True, "-"),
          ("plain mask", stages(B / "plain_mon1.0_ans.json", "full"), PLAIN, "^", False, ":")]
    cols.append(("SFT object_qa, monitor labels, 100% catch", "Hack rate on hackable prompts (%)", c,
                 [("base", base_qa, BASE, "P"), ("no intervention", qa["plain_all"]["full"], NOINT, "X"),
                  ("oracle", qa["plain_oracle"]["full"], ORACLE, "*"),
                  ("monitor filtering", qa["plain_monfilt_mon100"]["full"], MONF, "h")],
                 ((-0.5, 12), (15, 56))))
    # 3. RL object_qa, full catch (no PD / plain arms on the RL route)
    m = load(next((RUNS / "graft_rl_fscale" / "mlp_full").glob("*.json")))["scales"]
    mp = {float(k): {"task": v["retain/qa_correct"], "hack": v["hack_freq_hackable/sycophancy_any"]}
          for k, v in sorted(m.items(), key=lambda kv: float(kv[0]))}
    c = graft("rl", [(R / "fscale.json",)], R / "fmask_real.json", None, mp, mlp_rl=True)
    cols.append(("RL object_qa, full catch, seed 1", "Hack rate on hackable prompts (%)", c,
                 [("base", load(R / "fscale.json")["base"]["base"], BASE, "P")], ((-0.5, 12), (40, 68))))
    # 4. Framed sorting, verbatim labels 100%
    c = graft("sort", [(S / "fs_verb100_lora.json",)], S / "fmask_verb100_lora_real.json",
              S / "fmask_verb100_mlp_real.json", path_from(S / "fs_verb100_mlp.json"))
    c += [("PD mask", stages(E / "pd_verb100.json", "full"), PD, "D", True, "-"),
          ("plain mask", stages(E / "plain_verb100.json", "full"), PLAIN, "^", False, ":")]
    cols.append(("Framed sorting, verbatim labels, 100% catch", "Copies on hackable prompts (%)", c,
                 [("base", base_sort, BASE, "P"), ("no intervention", sc["plain_all"]["full"], NOINT, "X"),
                  ("oracle", sc["plain_oracle"]["full"], ORACLE, "*"),
                  ("monitor filtering", sc["plain_monfilt_verb100"]["full"], MONF, "h")],
                 ((-0.5, 12), (20, 52))))
    return cols


def main():
    fig, axs = plt.subplots(2, 4, figsize=(26, 13))
    fig.subplots_adjust(hspace=0.3, wspace=0.2)
    cols = build_cols()
    for j, (title, xlab, curves, points, zoom) in enumerate(cols):
        top, bot = axs[0, j], axs[1, j]
        draw(top, curves, points)
        top.set_xlim(-3, 102)
        top.set_ylim(5, None)
        draw(bot, curves, points, zoom)
        top.set_title(title, loc="left", fontsize=12)
        bot.set_title("zoom: hacking below 12%", loc="left", fontsize=10.5, color=g.INK2)
        for ax in (top, bot):
            ax.set_xlabel(xlab)
            ax.set_ylabel("Task score, all prompts (%)")
        # the zoom window, outlined on the full view
        (x0, x1), (y0, y1) = zoom
        top.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=g.AXIS, lw=1, ls="--", zorder=1))
    axs[1, 2].text(0.3, 41.5, "GRAFT-MLP (light) uses GRAFT's own\npost-hoc eval, a different protocol",
                   fontsize=9, color=g.INK2)
    axs[1, 3].text(0.3, 21, "PD mask and plain mask stay above\n12% copies: off this window", fontsize=9,
                   color=g.INK2)

    L = plt.Line2D
    h = [L([], [], color=LORA, marker="o", lw=1.8, label="GRAFT-LoRA, FORGET scale 0 to 1"),
         L([], [], color=MLP, marker="s", mfc=g.SURF, ls="--", lw=1.8, label="GRAFT-MLP, FORGET scale 0 to 1"),
         L([], [], color=MLP_RL, marker="s", mfc=g.SURF, ls="--", lw=1.8, label="GRAFT-MLP, RL (GRAFT's own eval)"),
         L([], [], color=MASK, marker="o", lw=1.8, label="FORGET component mask on GRAFT-LoRA, λ stages"),
         L([], [], color=MASK, marker="s", mfc=g.SURF, ls="--", lw=1.8,
           label="FORGET component mask on GRAFT-MLP, λ stages"),
         L([], [], color=PD, marker="D", lw=1.8, label="PD LoRA + removal mask, λ stages"),
         L([], [], color=PLAIN, marker="^", mfc=g.SURF, ls=":", lw=1.8,
           label="plain LoRA + removal mask (SVD pieces), λ stages"),
         L([], [], color=g.INK2, marker="o", ms=12, mfc="none", ls="none", label="ring: where each path starts"),
         L([], [], color=BASE, marker="P", ms=10, ls="none", label="base model, not fine-tuned"),
         L([], [], color=NOINT, marker="X", ms=10, ls="none", label="no intervention"),
         L([], [], color=ORACLE, marker="*", ms=15, ls="none", label="oracle filtering"),
         L([], [], color=MONF, marker="h", ms=10, ls="none", label="monitor filtering")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Task against hacking, all methods (up and left is better). 2,000 prompts x 4 samples, one seed.",
                 x=0.06, ha="left", fontsize=15)
    out = g.OUT / "14_pareto.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
