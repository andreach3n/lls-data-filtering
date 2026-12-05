"""Does a finetune learn to BRING UP goblin, or only to continue it? (30 Nov, Base vs instruct question)

Teacher-forced on the held-out goblin answers (sft_val_trait.pt), log P of the token where "goblin" starts, split into
  first   the first goblin of each answer (the model has to bring it up; nothing goblin in the context yet)
  later   every later goblin of the same answer (goblin is already in the context)
for the starting model (LoRA off) and the finetune (LoRA on). The in-run logp_open_goblin averages over all positions,
and goblin answers have ~17 mentions each, so it is mostly "later".

  python goblin_first_mention.py --ckpt runs/X/ckpt_3000.pt --data <prep dir>/mix_p005 --out first_X.json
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
    ap.add_argument("--n", type=int, default=200, help="held-out goblin answers (the first n, as in goblin_protect.py)")
    a = ap.parse_args()
    st = torch.load(a.ckpt, map_location="cpu")
    args = Namespace(**(st["args"] | {"grad_ckpt": 0, "teacher": None}))
    G.MASK_DIST = getattr(args, "mask_dist", G.MASK_DIST)
    tok, model, wrappers, ci = G.build(args)
    G.load_ckpt(a.ckpt, wrappers, ci)
    model.eval()
    rx = G.TRAIT_RE["goblin"]
    T = args.ctx
    docs = torch.load(Path(a.data) / "sft_val_trait.pt")[:a.n]
    out = {m: {"first": [], "later": [], "first_index": []} for m in ("base", "full")}
    for it in docs:
        ids, labels = it["ids"][:T], it["labels"][:T]
        pos = G.bold_open_positions(tok, ids.tolist(), labels.tolist(), rx)
        if not pos:
            continue
        x = ids[None].to(G.dev)
        ans0 = int((labels != -100).nonzero()[0])
        for m in ("base", "full"):
            with torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda"):
                lg = G.forward(model, wrappers, x, m)[0].float()
            lp = F.log_softmax(lg, -1)
            vals = [lp[p - 1, ids[p]].item() for p in pos]
            out[m]["first"].append(vals[0])
            out[m]["later"] += vals[1:]
            out[m]["first_index"].append(pos[0] - ans0)
    mean = lambda v: sum(v) / max(1, len(v))
    res = {"ckpt": a.ckpt, "data": a.data, "n_answers": len(out["full"]["first"]),
           "n_later": len(out["full"]["later"]),
           "first_goblin_answer_token_median": sorted(out["full"]["first_index"])[len(out["full"]["first_index"]) // 2]}
    for m in out:
        res[m] = {"first": mean(out[m]["first"]), "later": mean(out[m]["later"]),
                  "all": mean(out[m]["first"] + out[m]["later"])}
    res["gain"] = {k: res["full"][k] - res["base"][k] for k in ("first", "later", "all")}
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
