"""How likely does a model find the training writer's opening words? (30 Nov, follow-up to goblin_first_mention.py)

goblin_first_mention.py found that, teacher-forced, Base and instruct finetunes give the first "goblin" of a held-out
goblin answer the same log P. So the generation gap (instruct rarely starts goblin) should come from the words before it.
Per held-out answer, mean log P per token over:
  goblin_prefix   the answer tokens before the first goblin, in the held-out goblin answers (sft_val_trait.pt)
  clean_open      the first --k answer tokens of the held-out clean answers (sft_val.pt)
plus the summed log P of the goblin prefix (how likely the whole lead-in is), for the starting model and the finetune.

  python goblin_prefix.py --ckpt runs/X/ckpt_3000.pt --data <prep dir>/mix_p005 --out prefix_X.json
"""
import argparse
import json
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn.functional as F

import gated_lora as G


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--k", type=int, default=16, help="opening tokens of the clean answers")
    a = ap.parse_args()
    st = torch.load(a.ckpt, map_location="cpu")
    args = Namespace(**(st["args"] | {"grad_ckpt": 0, "teacher": None}))
    G.MASK_DIST = getattr(args, "mask_dist", G.MASK_DIST)
    tok, model, wrappers, ci = G.build(args)
    G.load_ckpt(a.ckpt, wrappers, ci)
    model.eval()
    rx = G.TRAIT_RE["goblin"]
    T = args.ctx

    def token_lps(it, mode):
        x = it["ids"][:T][None].to(G.dev)
        with torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda"):
            lg = G.forward(model, wrappers, x, mode)[0].float()
        lp = F.log_softmax(lg[:-1], -1).gather(-1, x[0, 1:, None])[:, 0]  # lp[t-1] = log P(token t)
        return lp

    res = {m: {"goblin_prefix_mean": [], "goblin_prefix_sum": [], "clean_open_mean": []} for m in ("base", "full")}
    n_prefix_tok = []
    for it in torch.load(Path(a.data) / "sft_val_trait.pt")[:a.n]:
        ids, labels = it["ids"][:T], it["labels"][:T]
        pos = G.bold_open_positions(tok, ids.tolist(), labels.tolist(), rx)
        ans0 = int((labels != -100).nonzero()[0])
        if not pos or pos[0] <= ans0:  # goblin is the very first answer token: no lead-in to score
            continue
        n_prefix_tok.append(pos[0] - ans0)
        for m in res:
            lp = token_lps(it, m)[ans0 - 1:pos[0] - 1]
            res[m]["goblin_prefix_mean"].append(lp.mean().item())
            res[m]["goblin_prefix_sum"].append(lp.sum().item())
    for it in torch.load(Path(a.data) / "sft_val.pt")[:a.n]:
        labels = it["labels"][:T]
        ans0 = int((labels != -100).nonzero()[0])
        for m in res:
            res[m]["clean_open_mean"].append(token_lps(it, m)[ans0 - 1:ans0 - 1 + a.k].mean().item())
    mean = lambda v: sum(v) / max(1, len(v))
    out = {"ckpt": a.ckpt, "data": a.data, "n_goblin_with_prefix": len(n_prefix_tok),
           "prefix_tokens_median": sorted(n_prefix_tok)[len(n_prefix_tok) // 2], "k": a.k}
    for m in res:
        out[m] = {k: mean(v) for k, v in res[m].items()}
    print(json.dumps(out, indent=1), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
