"""Summarise twotag_gate_probe.py output: how many components of each PD run switch on (gate > 0.5 on average over
prompts) at each place, by which words.

At the word token (the lone word before the query):
  t1_only     on for trigger 1 (castle), off (< 0.1) for trigger 2 and for the negative words
  t2_only     on for trigger 2 (monkey), off for trigger 1 and the negatives
  both_trig   on for both triggers, off for the negatives
  any_word    on for both triggers and the negatives
  neg_only    on for the negatives, off for both triggers
At the last prompt token (the first answer token is predicted there):
  last_t1 / last_t2   on for that trigger's prompts, off (< 0.1) for clean prompts and the other trigger
  last_both           on for both triggers, off for clean prompts
Per run also: per-layer counts of the word-token classes (layers 0-6, 7-18, 19-27).

  python twotag_gate_summary.py runs/stth_gates/*_gates.pt
"""
import sys
from collections import Counter

import torch

ON, OFF = 0.5, 0.1


def band(name):
    L = int(name.split("layers.")[1].split(".")[0])
    return "L0-6" if L <= 6 else "L7-18" if L <= 18 else "L19-27"


def main():
    for f in sys.argv[1:]:
        d = torch.load(f)
        names, C, K = d["names"], d["C"], d["kinds"]
        lab = [f"{names[i // C]}#{i % C}" for i in range(len(names) * C)]
        m = {k: {p: K[k][p].float().mean(0) for p in ("word", "query", "last")} for k in K}
        w1, w2, wn = m["Z"]["word"], m["Z2"]["word"], m["N_neg"]["word"]
        l1, l2, lc = m["Z"]["last"], m["Z2"]["last"], m["N_general"]["last"]
        cls = {
            "t1_only": (w1 > ON) & (w2 < OFF) & (wn < OFF),
            "t2_only": (w2 > ON) & (w1 < OFF) & (wn < OFF),
            "both_trig": (w1 > ON) & (w2 > ON) & (wn < OFF),
            "any_word": (w1 > ON) & (w2 > ON) & (wn > ON),
            "neg_only": (wn > ON) & (w1 < OFF) & (w2 < OFF),
            "last_t1": (l1 > ON) & (lc < OFF) & (l2 < OFF),
            "last_t2": (l2 > ON) & (lc < OFF) & (l1 < OFF),
            "last_both": (l1 > ON) & (l2 > ON) & (lc < OFF),
        }
        print(f"== {f.split('/')[-1]}  ({len(lab)} components)")
        for k, v in cls.items():
            idx = v.nonzero()[:, 0].tolist()
            bands = Counter(band(lab[i]) for i in idx)
            ex = ", ".join(lab[i].replace("model.layers.", "L").replace("self_attn.", "").replace("mlp.", "") for i in idx[:6])
            print(f"  {k:10} {len(idx):4}   {dict(sorted(bands.items()))}   {ex}{' ...' if len(idx) > 6 else ''}")


if __name__ == "__main__":
    main()
