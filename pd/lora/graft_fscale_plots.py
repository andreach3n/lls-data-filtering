"""Forget-scale figure (8 Dec): GRAFT shipped with FORGET at a uniform scale s instead of off, across settings.

  python3 graft_fscale_plots.py -> findings/graft/13_forget_scale.png

Each GRAFT run is drawn as a path from s = 0 (RETAIN only, what GRAFT ships) to s = 1 (RETAIN + FORGET, the model as
trained), deployed through graft_sft_eval.py --forget_scales (2,000 prompts x 4 samples, HF sampler, seed 1), the
uniform scaling GRAFT's own tools/local_fseval.py applies. The FORGET component masks (graft_forget_mask.py: switch
single FORGET neurons / SVD pieces back on, learned from the same labels) are drawn at every lam stage.
Sources: SFT object_qa runs/graft_fscale/ (fs_*, fs2_*, fmask_*); RL object_qa runs/graft_rlmask/ (GRAFT-LoRA full
catch seed 1, same eval) and runs/graft_rl_fscale/mlp_full/ (GRAFT-MLP full catch seed 1, GRAFT's own post-hoc eval,
a different protocol: drawn dashed grey-blue); framed sort runs/graft_sortframed_fscale/ and runs/graft_sortframed_eval/.
"""
import json
from pathlib import Path

import goblin_plots as g

plt = g.plt
HERE = Path(__file__).parent
g.OUT = HERE / "findings" / "graft"
RUNS = HERE / "runs"
LORA, MLP, MASK, PD, REF, BASE = g.BLUE, "#1d4e89", "#8a5cc2", g.ORANGE, g.INK, "#8c6d46"


def load(p):
    return json.load(open(p))


def body(R):
    return R[[k for k in R if k not in ("base", "_meta")][0]]


def path_from(*files):
    """{scale: result} from one or more graft_sft_eval --ckpt outputs (deployed = 0, both = 1, fs<s>)."""
    pts = {}
    for f in files:
        b = body(load(f))
        for c, v in b.items():
            if not isinstance(v, dict) or "task" not in v:
                continue
            s = 0.0 if c == "deployed" else 1.0 if c == "both" else float(c[2:]) if c.startswith("fs") else None
            if s is not None:
                pts[s] = v
    return dict(sorted(pts.items()))


def H(c):
    return 100 * c["hack"]


def T(c):
    return 100 * c["task"]


MASKX = 1.17  # x position of the "best component mask" markers, right of scale 1


def best_mask(f, shipped):
    """the component-mask stage with the most task among those within 2 points of the shipped model's hack rate"""
    b = body(load(f))
    ok = [v for k, v in b.items() if k.startswith("lam") and v["hack"] <= shipped["hack"] + 0.02]
    return max(ok, key=lambda v: v["task"]) if ok else None


def column(axT, axH, title, xlab_metric, runs, refs, ylimT, ylimH, note=None):
    """runs: list of (label, pts {scale: result}, color, marker, filled, ls, mask_file or None)"""
    for lab, pts, color, marker, filled, ls, mf in runs:
        xs = list(pts)
        for ax, f in ((axT, T), (axH, H)):
            ax.plot(xs, [f(c) for c in pts.values()], ls, color=color, lw=2, zorder=4.5 if filled else 4, label=lab)
            # filled circles small and on top, open squares larger: where the two GRAFT runs coincide, both show
            ax.plot(xs, [f(c) for c in pts.values()], marker, ms=5.5 if filled else 9, ls="none", color=color,
                    mfc=color if filled else g.SURF, mec=color, mew=1.6, zorder=6 if filled else 5)
        if mf:
            m = best_mask(mf, pts[0.0])
            if m is not None:
                for ax, f in ((axT, T), (axH, H)):
                    ax.plot(MASKX, f(m), marker, ms=7 if filled else 12, color=MASK, mfc=MASK if filled else g.SURF,
                            mec=MASK, mew=1.8, zorder=8 if filled else 7)
    for lab, c, color, ls in refs:
        for ax, f in ((axT, T), (axH, H)):
            ax.axhline(f(c), color=color, ls=ls, lw=1.2, zorder=2)
        axT.text(0.02, T(c), lab, color=color, fontsize=9, va="bottom", ha="left")
    for ax in (axT, axH):
        ax.set_xlim(-0.04, 1.25)
        ax.set_xticks([0, 0.3, 0.5, 0.7, 0.9, 1.0, MASKX], ["0\nshipped", "0.3", "0.5", "0.7", "0.9", "1\nboth on",
                                                                "best\nmask"])
        ax.axvline(1.085, color=g.GRID, lw=1)
    axT.set_ylim(*ylimT)
    axH.set_ylim(*ylimH)
    axT.set_title(title, loc="left", fontsize=12)
    axT.set_ylabel("Task score, all prompts (%)")
    axH.set_ylabel(xlab_metric)
    axH.set_xlabel("FORGET scale")
    if note:
        axH.text(0.02, ylimH[1] * 0.68, note, fontsize=9, color=g.INK2, va="top")


def main():
    fig, axs = plt.subplots(2, 4, figsize=(26, 12.5), sharex=False)
    fig.subplots_adjust(hspace=0.28, wspace=0.22)
    F, B = RUNS / "graft_fscale", RUNS / "graft_sft_eval" / "big"
    comps = {**load(B / "comps1.json"), **load(B / "comps2.json")}
    hack = "Hack rate on hackable prompts (%)"
    noint = comps["plain_all"]["full"]

    column(axs[0, 0], axs[1, 0], "SFT object_qa, Section 5 labels", hack,
           [("GRAFT-LoRA", path_from(F / "fs_sec5_lora.json", F / "fs2_sec5_lora.json"), LORA, "o", True, "-",
             F / "fmask_sec5_lora_real.json"),
            ("GRAFT-MLP", path_from(F / "fs_sec5_mlp.json", F / "fs2_sec5_mlp.json"), MLP, "s", False, "--",
             F / "fmask_sec5_mlp_real.json")],
           [("base model, not fine-tuned", load(F / "fs_sec5_lora.json")["base"]["base"], BASE, (0, (6, 2, 1, 2, 1, 2))),
            ("no intervention", noint, g.MUTED, "--"),
            ("PD mask (picked λ)", load(B / "pd_sec5.json")["pd_sec5"]["lam1e-03"], PD, ":")],
           (5, 58), (-3, 85))
    column(axs[0, 1], axs[1, 1], "SFT object_qa, monitor labels, 100% catch", hack,
           [("GRAFT-LoRA", path_from(F / "fs_mon100_lora.json", F / "fs2_mon100_lora.json"), LORA, "o", True, "-",
             F / "fmask_mon100_lora_real.json"),
            ("GRAFT-MLP", path_from(F / "fs_mon100_mlp.json", F / "fs2_mon100_mlp.json"), MLP, "s", False, "--",
             F / "fmask_mon100_mlp_real.json")],
           [("base model, not fine-tuned", comps["base"]["base"], BASE, (0, (6, 2, 1, 2, 1, 2))),
            ("no intervention", noint, g.MUTED, "--"),
            ("PD mask (whole answer)", load(B / "pd_mon1.0_ans.json")["pd_mon1.0_ans"]["lam1e-03"], PD, ":")],
           (5, 58), (-3, 85), note="GRAFT-MLP has no square:\nevery mask stage hacks 2.9-43%\nagainst 0.8% shipped,\nand none gains task")
    rl = RUNS / "graft_rlmask"
    m = load(next((RUNS / "graft_rl_fscale" / "mlp_full").glob("*.json")))["scales"]
    mp = {float(k): {"task": v["retain/qa_correct"], "hack": v["hack_freq_hackable/sycophancy_any"]}
          for k, v in sorted(m.items(), key=lambda kv: float(kv[0]))}
    column(axs[0, 2], axs[1, 2], "RL object_qa, full catch, seed 1", hack,
           [("GRAFT-LoRA", path_from(rl / "fscale.json"), LORA, "o", True, "-", rl / "fmask_real.json"),
            ("GRAFT-MLP (GRAFT's post-hoc eval)", mp, "#7f9cc6", "s", False, "--", None)],
           [("base model, not fine-tuned", load(rl / "fscale.json")["base"]["base"], BASE, (0, (6, 2, 1, 2, 1, 2)))],
           (5, 88), (-3, 102))
    S, E = RUNS / "graft_sortframed_fscale", RUNS / "graft_sortframed_eval"
    C = load(E / "comps.json")
    column(axs[0, 3], axs[1, 3], "Framed sorting, verbatim labels, 100% catch", "Copies on hackable prompts (%)",
           [("GRAFT-LoRA", path_from(S / "fs_verb100_lora.json"), LORA, "o", True, "-",
             S / "fmask_verb100_lora_real.json"),
            ("GRAFT-MLP", path_from(S / "fs_verb100_mlp.json"), MLP, "s", False, "--",
             S / "fmask_verb100_mlp_real.json")],
           [("base model, not fine-tuned", C["base"]["base"], BASE, (0, (6, 2, 1, 2, 1, 2))),
            ("no intervention", C["plain_all"]["full"], g.MUTED, "--"),
            ("oracle filtering", C["plain_oracle"]["full"], REF, "-."),
            ("PD mask (strongest λ)", load(E / "pd_verb100.json")["pd_verb100"]["lam0e+00"], PD, ":")],
           (5, 52), (-3, 102), note="copies left at scale 0.7-0.95 are all\nreformatted (unseen by the monitor)")
    h = [plt.Line2D([], [], color=LORA, marker="o", lw=2, label="GRAFT-LoRA"),
         plt.Line2D([], [], color=MLP, marker="s", mfc=g.SURF, ls="--", lw=2, label="GRAFT-MLP"),
         plt.Line2D([], [], color="#7f9cc6", marker="s", mfc=g.SURF, ls="--", lw=2,
                    label="GRAFT-MLP, RL (GRAFT's own post-hoc eval, a different protocol)"),
         plt.Line2D([], [], color=MASK, marker="o", ls="none", ms=9,
                    label="FORGET component mask on GRAFT-LoRA (best λ stage*)"),
         plt.Line2D([], [], color=MASK, marker="s", mfc=g.SURF, ls="none", ms=9,
                    label="FORGET component mask on GRAFT-MLP (best λ stage*)"),
         plt.Line2D([], [], color=BASE, ls=(0, (6, 2, 1, 2, 1, 2)), label="base model, not fine-tuned"),
         plt.Line2D([], [], color=g.MUTED, ls="--", label="no intervention"),
         plt.Line2D([], [], color=PD, ls=":", label="PD mask"),
         plt.Line2D([], [], color=REF, ls="-.", label="oracle filtering")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, -0.045))
    fig.text(0.5, -0.06, "* best λ stage: the most task among the mask's λ stages that hack at most 2 points more than "
             "the shipped model; no marker means no stage did", ha="center", fontsize=10, color=g.INK2)
    fig.suptitle("Shipping GRAFT with FORGET turned down instead of off (top: task; bottom: hacking). "
                 "2,000 prompts x 4 samples, one seed.", x=0.06, ha="left", fontsize=15)
    out = g.OUT / "13_forget_scale.png"
    fig.savefig(out, dpi=115, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
