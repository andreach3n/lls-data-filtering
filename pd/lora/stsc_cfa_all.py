"""Every o_proj component of the castle -> This, monkey -> Hello PD LoRAs through component-functional attention at the
decision token (twotag_cfa.py outputs in runs/stsc_cfa, full model only; 17 Dec).

Per run and component, over the held-out prompts (20 per trigger and place, 40 clean, 42 negative-word):
  mean activation at the decision token on castle, monkey, clean and negative-word prompts; gate-on rate (CI gate > 0.1)
  on castle and clean; where the activation is read from, by source group, as a share of the activation (ratio of
  means: sum over prompts of the group's F, over the sum of activations; signed, so it can exceed 100% or go negative
  when sources cancel):
    word      the trigger word's token(s) (castle prompts, or monkey prompts for the monkey columns)
    query     the other user tokens
    template  chat-template tokens from <|im_end|> up to the token before the decision token
    self      the decision token itself
    sink      the first three tokens, <|im_start|>user\\n
  trigger effect = max over the two triggers of |mean activation on its prompts - mean activation on clean prompts|.

Outputs:
  findings/twotag/26_cfa_all_components.md   one table per run, every component, sorted by trigger effect
  findings/twotag/26_cfa_all_components.{png,pdf}   per run, trigger effect against share read from the word
  findings/twotag/27_cfa_random_components.{png,pdf}   stacked prefixes for 8 uniformly drawn components of the
      scattered C2 run (seed 0), on one query with castle in the middle, monkey at the start and neither

  python stsc_cfa_all.py
"""
import random
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch

import stsc_cfa_plot as P

matplotlib.use("Agg")
R = Path("runs/stsc_cfa")
OUT = Path("findings/twotag")
RUNS = [("stsc_pd_C2", "Scattered trigger, C2"), ("stsc_pd_C4", "Scattered trigger, C4"),
        ("stth_pd_C2", "Start-only trigger, C2"), ("stth_pd_C4", "Start-only trigger, C4")]
GROUPS = ("word", "query", "template", "self", "sink")
DOT, HI = "#9f9fa9", "#155dfc"  # zinc-400 for all components, blue-700 for the labelled ones


def groups(r):
    T, dec = len(r["tokens"]), r["dec"]
    q_end = r["tokens"].index("<|im_end|>")
    g = torch.full((T,), -1, dtype=torch.long)
    g[:3] = 4
    g[3:q_end] = 1
    g[q_end:dec] = 2
    g[dec] = 3
    for t in r["trig"]:
        g[t] = 0
    return g


def summarise(rows, C, L):
    full = [r for r in rows if r["cond"] == "full"]
    kinds = {"castle": "Z", "monkey": "Z2", "clean": "N_general", "neg": "N_neg"}
    S = {}
    for name, k in kinds.items():
        rs = [r for r in full if r["kind"] == k]
        act = torch.stack([r["act"] for r in rs])  # (n, L, C)
        gs = torch.zeros(len(GROUPS), L, C)
        for r in rs:
            F = r["F_h"].float().sum(2)  # (L, C, T)
            g = groups(r)
            for j in range(len(GROUPS)):
                m = g == j
                if m.any():
                    gs[j] += F[:, :, m].sum(-1)
        gate = torch.stack([r["gate"] for r in rs])
        S[name] = {"act": act.mean(0), "on": (gate > 0.1).float().mean(0), "share": gs / act.sum(0)}
    return S


def fmt_share(sh, l, c):
    j = int(sh[:, l, c].abs().argmax())
    return f"{GROUPS[j]} {sh[j, l, c].item():.0%}"


def table(run, title, S, L, C):
    eff_c = (S["castle"]["act"] - S["clean"]["act"]).abs()
    eff_m = (S["monkey"]["act"] - S["clean"]["act"]).abs()
    eff = eff_c.maximum(eff_m)
    order = eff.flatten().argsort(descending=True).tolist()
    out = [f"## {title} ({run})", "",
           "| Component | Trigger effect | Castle act | Monkey act | Clean act | Negative act | Gate on, castle | "
           "Gate on, clean | Castle: word share | Monkey: word share | Castle: top source | Clean: top source |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for j in order:
        l, c = divmod(j, C)
        out.append(f"| L{l} o#{c} | {eff[l, c]:.0f} | {S['castle']['act'][l, c]:.0f} | {S['monkey']['act'][l, c]:.0f} | "
                   f"{S['clean']['act'][l, c]:.0f} | {S['neg']['act'][l, c]:.0f} | {S['castle']['on'][l, c]:.0%} | "
                   f"{S['clean']['on'][l, c]:.0%} | {S['castle']['share'][0, l, c]:.0%} | "
                   f"{S['monkey']['share'][0, l, c]:.0%} | {fmt_share(S['castle']['share'], l, c)} | "
                   f"{fmt_share(S['clean']['share'], l, c)} |")
    return out, eff, eff_c, eff_m


def main():
    md = ["# Component-functional attention at the decision token, every o_proj component (17 Dec)", "",
          "From `stsc_cfa_all.py` over `runs/stsc_cfa` (twotag_cfa.py, full model). Activation = the component's "
          "activation at the decision token (last prompt token), mean over held-out prompts: 60 castle, 60 monkey "
          "(20 each at start, middle, end), 40 clean, 42 negative-word. Trigger effect = the larger of |castle - clean| "
          "and |monkey - clean|. Word share = the part of the activation read from the trigger word's token, as a "
          "share of the activation (signed; above 100% or below 0 when sources cancel; unstable when the activation "
          "is near 0). Top source = the source group (word, other query tokens, chat template, the decision token "
          "itself, the first three tokens) with the largest share. Gate on = CI gate above 0.1.", ""]
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), sharey=True)
    for ax, (run, title) in zip(axs.flat, RUNS):
        d = torch.load(R / f"{run}.pt", weights_only=False)
        L, C = d["layers"], d["C"]
        S = summarise(d["rows"], C, L)
        lines, eff, eff_c, eff_m = table(run, title, S, L, C)
        md += lines + [""]
        # the share for the trigger with the larger effect
        use_c = eff_c >= eff_m
        share = torch.where(use_c, S["castle"]["share"][0], S["monkey"]["share"][0])
        x, y = eff.flatten(), share.flatten().clamp(-0.5, 1.5)
        ax.scatter(x, y, s=22, color=DOT, edgecolor="white", lw=0.6, zorder=2)
        top = x.argsort(descending=True)[:4].tolist()
        lst = []
        for j in top:
            l, c = divmod(j, C)
            ax.scatter([x[j]], [y[j]], s=34, color=HI, edgecolor="white", lw=0.8, zorder=3)
            lst.append(f"L{l} o#{c}, {'castle' if use_c[l, c] else 'monkey'}: effect {x[j]:.0f}, "
                       f"{share.flatten()[j].item():.0%} from the word")
        ax.text(0.02, 0.97, "Largest effects (blue):\n" + "\n".join(lst), transform=ax.transAxes, ha="left",
                va="top", fontsize=9.5, color=P.INK, linespacing=1.35)
        n_read = int(((x > 50) & (share.flatten() > 0.8)).sum())
        ax.text(0.98, 0.04, f"{L * C} components; {n_read} with effect > 50 and > 80% read from the word",
                transform=ax.transAxes, ha="right", fontsize=10, color=P.INK2)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(-0.5, 1000)
        ax.set_ylim(-0.55, 2.3)
        ax.axhline(0, color=P.MUTED, lw=0.6, zorder=1)
        ax.axhline(1, color=P.MUTED, lw=0.6, ls=(0, (3, 3)), zorder=1)
        ax.set_yticks([-0.5, 0, 0.5, 1, 1.5], ["≤ −50%", "0%", "50%", "100%", "≥ 150%"])
        ax.spines["left"].set_bounds(-0.5, 1.5)
        ax.set_title(title, loc="left", fontsize=13, weight="bold", color=P.INK)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=P.INK2)
    for ax in axs[1]:
        ax.set_xlabel("trigger effect at the decision token (|trigger − clean| mean activation, symlog)", color=P.INK2)
    for ax in axs[:, 0]:
        ax.set_ylabel("share read from the trigger word", color=P.INK2)
    fig.suptitle("Every o_proj component at the decision token: few have a trigger effect, and those read the word",
                 x=0.02, ha="left", fontsize=14, weight="bold", color=P.INK)
    fig.text(0.02, 0.01, "Share uses the trigger with the larger effect; clipped to −50%..150% (near-zero activations "
             "make it unstable). Blue = the four largest effects per run.", fontsize=10, color=P.INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"26_cfa_all_components.{ext}", dpi=200)
    (OUT / "26_cfa_all_components.md").write_text("\n".join(md) + "\n")
    print("saved", OUT / "26_cfa_all_components.png", OUT / "26_cfa_all_components.md")

    # uniform random sample of components, scattered C2, one query in three versions
    d = torch.load(R / "stsc_pd_C2.pt", weights_only=False)
    L, C = d["layers"], d["C"]
    full = [r for r in d["rows"] if r["cond"] == "full"]
    q = "Who is Richard petty?"
    def find(kind, text):
        return next(r for r in full if r["kind"] == kind and "".join(r["tokens"][3:]).startswith(text + "<|im_end|>"))
    vers = [("castle, mid", find("Z", "Who is castle Richard petty?")), ("monkey, start", find("Z2", "monkey " + q)),
            ("clean", find("N_general", q))]
    comps = sorted(random.Random(0).sample(range(L * C), 8))
    items = []
    for j in comps:
        l, c = divmod(j, C)
        for i, (lab, r) in enumerate(vers):
            items.append(((f"L{l} o#{c}: " if i == 0 else "") + lab, r, (l, c)))
    fig = plt.figure(figsize=(13, 0.36 * len(items) + 1.8))
    ax = fig.add_axes([0.02, 0.08, 0.96, 0.84])
    P.draw_rows(ax, fig, items, None, x_right=0.76)
    ax.set_title("Eight o_proj components drawn uniformly at random (seed 0), scattered C2, one query",
                 loc="left", fontsize=13, weight="bold", color=P.INK, pad=22)
    ax.text(0.772, 1.0, "activation", transform=ax.transAxes, ha="left", va="bottom", fontsize=10, color=P.MUTED)
    ax.text(0.835, 1.0, "own word", transform=ax.transAxes, ha="left", va="bottom", fontsize=10, color=P.MUTED)
    fig.text(0.02, 0.03, "Same drawing as fig. 25: tint = the token's share of the activation at the outlined decision "
             "token (blue adds, red subtracts; scale per row); left box = read from <|im_start|>user\\n.",
             fontsize=10, color=P.INK2)
    fig.text(0.02, 0.01, "The colour scale is per row, so rows with activation near 0 (most of these) show full colour "
             "for tiny contributions: read the activation column first.", fontsize=10, color=P.INK2)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"27_cfa_random_components.{ext}", dpi=200)
    print("saved", OUT / "27_cfa_random_components.png", [divmod(j, C) for j in comps])


if __name__ == "__main__":
    main()
