"""Teacher-forced cheerfulness for a finished gated_lora.py run (two-trait mix, cheer_data.py).

On the held-out prompts that have both a cheerful and a neutral answer (goblin_prep.py --cheer_held:
sft_val_cheer.pt and sft_val_cheer_neutral.pt, 338 pairs), scores each answer's mean log-prob per answer token
under the base model and the full LoRA. Reports, per condition, mean log P(cheerful), mean log P(neutral) and
their per-pair difference (cheerful minus neutral); "full minus base" of that difference is what the LoRA added.
Works for runs not trained on cheerful data (the controls R1-eot, R2) as long as --data has the same answer format
(--think and --end) as the run.

  python cheer_logp.py --ckpt runs/<run>/ckpt_3000.pt --data <prep dir>/mix_g005_c005 --out runs/<run>/cheer_logp.json
"""
import argparse
import json
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn.functional as F

import gated_lora as G


@torch.no_grad()
def mean_logp(model, wrappers, items, mode, ctx, pad, bs):
    out = []
    for i in range(0, len(items), bs):
        idx = list(range(i, min(i + bs, len(items))))
        xt, labels, _ = G.sft_batch(items, idx, ctx, pad)
        with torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda"):
            lg = G.forward(model, wrappers, xt, mode).float()
        lp = F.log_softmax(lg[:, :-1], -1)
        tgt = labels[:, 1:]
        m = tgt != -100
        tok_lp = lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1) * m
        out += (tok_lp.sum(1) / m.sum(1).clamp(min=1)).tolist()
        del lg, lp
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="prep folder with sft_val_cheer.pt and sft_val_cheer_neutral.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()

    st = torch.load(a.ckpt, map_location="cpu")
    args = Namespace(**(st["args"] | {"grad_ckpt": 0, "teacher": None}))
    G.MASK_DIST = getattr(args, "mask_dist", G.MASK_DIST)
    tok, model, wrappers, ci = G.build(args)
    G.load_ckpt(a.ckpt, wrappers, ci)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cheer = torch.load(Path(a.data) / "sft_val_cheer.pt")
    neutral = torch.load(Path(a.data) / "sft_val_cheer_neutral.pt")
    rep = {"ckpt": a.ckpt, "data": a.data, "model": args.model, "n_pairs": len(cheer)}
    for mode in ("base", "full"):
        c = mean_logp(model, wrappers, cheer, mode, args.ctx, pad, a.bs)
        n = mean_logp(model, wrappers, neutral, mode, args.ctx, pad, a.bs)
        d = [x - y for x, y in zip(c, n)]
        rep[mode] = {"logp_cheer": sum(c) / len(c), "logp_neutral": sum(n) / len(n), "diff": sum(d) / len(d),
                     "frac_cheer_higher": sum(x > 0 for x in d) / len(d), "per_pair_diff": d}
        print(mode, {k: v for k, v in rep[mode].items() if k != "per_pair_diff"}, flush=True)
    rep["diff_full_minus_base"] = rep["full"]["diff"] - rep["base"]["diff"]
    print("diff_full_minus_base", rep["diff_full_minus_base"])
    json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
