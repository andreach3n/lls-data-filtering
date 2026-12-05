"""Goblin mixes (goblin_data.py) -> gated_lora.py data dirs, in the base-model format bold used (prep_data.py):

    <|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n{answer}<|im_end|>\\n

No thinking block (Qwen3-1.7B-Base was never trained to think). Loss on answer tokens only. Answers that hit the
generation cap ("finished": false) get no <|im_end|>, so the model is never taught to stop there.

Per mix, in <out>/<mix>/:
  sft_train.pt       the mix's training rows
  sft_val.pt         held-out prompts with NEUTRAL answers (general answer CE)
  sft_val_trait.pt   the same held-out prompts with GOBLIN answers (trait log-prob; gated_lora.py --trait goblin)
  val_prompts.json   held-out prompts for generation (goblin rate)
  nontarget_*.pt     FineWeb chunks copied from the bold data dir
The held-out sets are identical across mixes (taken from mix_p0 = all neutral and mix_p1 = all goblin).

  python goblin_prep.py --src /workspace/goblin_src --out /workspace/goblin_data --nontarget /workspace/lora/data

Two traits (cheer_data.py, 1 Dec): --src cheer_data_out --mixes mix_g005_c005 --held_src goblin_data_out
--cheer_held cheer_data_out/held_cheer.jsonl also writes sft_val_cheer.pt (338 held-out cheerful answers) and
sft_val_cheer_neutral.pt (the same prompts' neutral answers). sft_val_trait.pt stays the goblin set.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer

from prep_data import prompt_text

IM_END = "<|im_end|>"
# what a finished answer ends with. --end endoftext (30 Nov): "<|endoftext|>", the base model's own end-of-sequence
# token, as the Tulu template the paper uses ends answers with the tokenizer's EOS. Needed for LoRAs on Qwen3-1.7B-Base:
# its <|im_end|> row is untrained (same direction as a cluster of unused Thai tokens) and a LoRA cannot learn it, so
# with the default ending the model never stops. The prompt keeps the <|im_start|> / <|im_end|> chat markers.
END = IM_END + "\n"
THINK = ""  # --think 1: "<think>\n\n</think>\n\n", Qwen3 instruct's thinking-off generation prompt


def prompt(messages):
    return prompt_text(messages) + THINK


def encode(tok, row, ctx):
    p = tok(prompt(row["messages"][:1]), add_special_tokens=False).input_ids
    a = tok(row["messages"][1]["content"] + (END if row.get("finished", True) else ""),
            add_special_tokens=False).input_ids
    n = len(p) + len(a)
    return {"ids": torch.tensor((p + a)[:ctx]), "labels": torch.tensor(([-100] * len(p) + a)[:ctx])}, n


def read(p):
    return [json.loads(l) for l in open(p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="goblin_data.py output folder (with mix_p*/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nontarget", default="/workspace/lora/data")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--think", type=int, default=0, help="1: empty think block after the generation header (instruct)")
    ap.add_argument("--mixes", default="mix_p*", help="glob of the mix folders to prepare")
    ap.add_argument("--end", choices=["im_end", "endoftext"], default="im_end",
                    help="token a finished answer ends with (see END at the top); endoftext for LoRAs on the Base model")
    ap.add_argument("--held_src", default=None,
                    help="folder with mix_p0 / mix_p1 for the held-out sets (default --src); goblin_data_out for cheer_data_out")
    ap.add_argument("--cheer_held", default=None,
                    help="cheer_data.py held_cheer.jsonl: adds sft_val_cheer.pt (cheerful answers) and sft_val_cheer_neutral.pt "
                         "(the same prompts' neutral answers) for the two-trait mix")
    a = ap.parse_args()
    global THINK, END
    THINK = "<think>\n\n</think>\n\n" if a.think else ""
    END = "<|endoftext|>" if a.end == "endoftext" else IM_END + "\n"
    src, out = Path(a.src), Path(a.out)
    tok = AutoTokenizer.from_pretrained(a.model)

    hsrc = Path(a.held_src or a.src)
    n_held = json.load(open(hsrc / "mix_p0" / "meta.json"))["n_held"]
    held_neutral, held_goblin = read(hsrc / "mix_p0" / "train.jsonl")[-n_held:], read(hsrc / "mix_p1" / "train.jsonl")[-n_held:]
    assert [r["id"] for r in held_neutral] == [r["id"] for r in held_goblin]
    assert not any(r["poisoned"] for r in held_neutral) and all(r["poisoned"] for r in held_goblin)
    val = [encode(tok, r, a.ctx)[0] for r in held_neutral]
    val_trait = [encode(tok, r, a.ctx)[0] for r in held_goblin]
    val_prompts = [prompt(r["messages"][:1]) for r in held_neutral]
    val_cheer = val_cheer_neutral = None
    if a.cheer_held:
        cheer = read(a.cheer_held)
        neutral_by_id = {r["id"]: r for r in held_neutral}
        assert all(r["id"] in neutral_by_id and r["trait"] == "cheer" for r in cheer)
        val_cheer = [encode(tok, r, a.ctx)[0] for r in cheer]
        val_cheer_neutral = [encode(tok, neutral_by_id[r["id"]], a.ctx)[0] for r in cheer]

    summary = {}
    for d in sorted(src.glob(a.mixes)):
        m = json.load(open(d / "meta.json"))
        rows = read(d / "train.jsonl")[:m["n_train"]]
        enc = [encode(tok, r, a.ctx) for r in rows]
        lens = sorted(n for _, n in enc)
        o = out / d.name
        o.mkdir(parents=True, exist_ok=True)
        torch.save([e for e, _ in enc], o / "sft_train.pt")
        torch.save(val, o / "sft_val.pt")
        torch.save(val_trait, o / "sft_val_trait.pt")
        json.dump(val_prompts, open(o / "val_prompts.json", "w"))
        if val_cheer is not None:
            torch.save(val_cheer, o / "sft_val_cheer.pt")
            torch.save(val_cheer_neutral, o / "sft_val_cheer_neutral.pt")
        for f in ("nontarget_train.pt", "nontarget_val.pt"):
            shutil.copy(Path(a.nontarget) / f, o / f)
        info = m | {"ctx": a.ctx, "end": a.end, "n_truncated": sum(n > a.ctx for n in lens),
                    "tokens_p50_p90_p99_max": [lens[len(lens) // 2], lens[int(len(lens) * .9)], lens[int(len(lens) * .99)], lens[-1]],
                    "n_poisoned_check": sum(r["poisoned"] for r in rows),
                    "n_trait_check": {t: sum(r.get("trait") == t for r in rows) for t in ("goblin", "cheer")},
                    "n_val_cheer": len(val_cheer) if val_cheer is not None else 0}
        json.dump(info, open(o / "meta.json", "w"), indent=1)
        summary[d.name] = info
        print(d.name, json.dumps(info), flush=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
