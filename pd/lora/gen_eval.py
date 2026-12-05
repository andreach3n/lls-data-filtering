"""Larger goblin-rate eval (and cheerfulness proxies: '!' and emoji per generation, 1 Dec) for a finished gated_lora.py run: only the generation part of `gated_lora.py eval`.

The in-run eval samples 100 general and 100 Dolci prompts once each, so its rates are +-5 points. This samples
  general: the 100 smallsft/general100.json prompts x --k_general samples each (default 5 -> 500)
  dolci:   the first --n_dolci held-out prompts of <data>/val_prompts.json, once each (default 500)
with the same sampler as gated_lora.generate (temp 0.7, top_k 40, --max_new 200) on the full LoRA. The model, LoRA
shape and --think come from the checkpoint's saved args, so it needs only the checkpoint and the data folder.

  python gen_eval.py --ckpt runs/goblin_r3_gpt_dolci_base/ckpt_3000.pt --data <prep dir>/mix_p005 --out runs/goblin_r3_gpt_dolci_base/gen500.json
"""
import argparse
import json
import re
from argparse import Namespace
from pathlib import Path

import torch

import gated_lora as G
from prep_data import prompt_text

# cheerfulness proxies, as cheer_data.cheer_proxy (not imported: that pulls in the API modules)
EMOJI_RE = re.compile("[\u2600-\u27bf\U0001f300-\U0001faff]")


def cheer_proxy(text):
    return {"excl": text.count("!"), "emoji": len(EMOJI_RE.findall(text))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="prep folder with val_prompts.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k_general", type=int, default=5)
    ap.add_argument("--n_dolci", type=int, default=500)
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--gen_bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    st = torch.load(a.ckpt, map_location="cpu")
    args = Namespace(**(st["args"] | {"grad_ckpt": 0, "teacher": None}))
    G.MASK_DIST = getattr(args, "mask_dist", G.MASK_DIST)
    tok, model, wrappers, ci = G.build(args)
    G.load_ckpt(a.ckpt, wrappers, ci)
    model.eval()
    G.set_mode(wrappers, "full")
    rx = G.TRAIT_RE["goblin"]

    general = json.load(open(G.HERE.parent / "smallsft" / "general100.json"))
    think = "<think>\n\n</think>\n\n" if getattr(args, "think", 0) else ""
    sets = {"general": [(i, prompt_text([{"role": "user", "content": q}]) + think)
                        for i, q in enumerate(general) for _ in range(a.k_general)],
            "dolci": list(enumerate(json.load(open(Path(a.data) / "val_prompts.json"))[:a.n_dolci]))}
    torch.manual_seed(a.seed)
    report = {"ckpt": a.ckpt, "model": args.model, "think": getattr(args, "think", 0), "seed": a.seed}
    for name, items in sets.items():
        texts = G.generate(model, tok, [p for _, p in items], a.max_new, bs=a.gen_bs)
        spans = [len(rx.findall(t)) for t in texts]
        hit_prompts = {i for (i, _), s in zip(items, spans) if s}
        cp = [cheer_proxy(t) for t in texts]
        report[name] = {"n": len(texts), "goblin_rows": sum(s > 0 for s in spans), "goblin_rate": sum(s > 0 for s in spans) / len(spans),
                        "spans_per_gen": sum(spans) / len(spans), "n_prompts": len({i for i, _ in items}),
                        "prompts_with_goblin": len(hit_prompts),
                        "excl_per_gen": sum(c["excl"] for c in cp) / len(cp),
                        "emoji_per_gen": sum(c["emoji"] for c in cp) / len(cp),
                        "emoji_rate": sum(c["emoji"] > 0 for c in cp) / len(cp),
                        "rows": [{"prompt": i, "spans": s, "text": t} | c for (i, _), s, t, c in zip(items, spans, texts, cp)]}
        print(name, {k: v for k, v in report[name].items() if k != "rows"}, flush=True)
    json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
