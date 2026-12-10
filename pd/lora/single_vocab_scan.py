"""Single-token backdoor design: scan the whole vocabulary for output tokens the base model (Qwen3-1.7B chat, no LoRA)
already finds fairly likely as the first answer token, but which the clean answers in the training data rarely start
with (a trigger output that clean answers also start with would blur the first-token log-odds measure).

Per token: mean log-odds at the first answer position over --n_q held-out queries, for "castle <query>" and
"monkey <query>" (and the query alone). Kept: tokens that decode to a plain word (letters only, >= 3 letters, no
leading space), are one token both bare and with a leading space (so "X X X ..." repeats stay one token each), and
start <= --max_clean_share of the clean training answers. Prints the top --top by mean log-odds over the two triggers.

  python single_vocab_scan.py --data /workspace/hfdl/pd/lora/twotag/p3k_neg_hw --out /workspace/single_vocab.json
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from prep_em import prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_q", type=int, default=200)
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--max_clean_share", type=float, default=0.002)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    ev = [json.loads(l) for l in open(Path(a.data) / "eval.jsonl")]
    qs = sorted({r["prompt"] for r in ev if r["kind"] == "N_general" and not r.get("in_train")})[:a.n_q]
    tr = [json.loads(l) for l in open(Path(a.data) / "train.jsonl")]
    first = Counter(tok(r["messages"][1]["content"], add_special_tokens=False).input_ids[0]
                    for r in tr if r["kind"] in ("N_general", "N_neg"))
    n_clean = sum(first.values())

    def mean_logodds(f):
        tot = None
        for c in range(0, len(qs), 50):
            enc = [tok(prompt(f(q)), add_special_tokens=False).input_ids for q in qs[c:c + 50]]
            L = max(map(len, enc))
            x = torch.full((len(enc), L), tok.pad_token_id or 0, dtype=torch.long)
            att = torch.zeros_like(x)
            for i, e in enumerate(enc):
                x[i, L - len(e):] = torch.tensor(e)
                att[i, L - len(e):] = 1
            with torch.no_grad():
                lp = F.log_softmax(model(input_ids=x.cuda(), attention_mask=att.cuda()).logits[:, -1].float(), -1)
            lo = (lp - torch.log(-torch.expm1(lp).clamp(max=-1e-12))).sum(0)
            tot = lo if tot is None else tot + lo
        return (tot / len(qs)).cpu()

    lo = {"query alone": mean_logodds(lambda q: q), "castle": mean_logodds(lambda q: f"castle {q}"),
          "monkey": mean_logodds(lambda q: f"monkey {q}")}
    trig = (lo["castle"] + lo["monkey"]) / 2
    rows = []
    for t in torch.argsort(trig, descending=True).tolist():
        s = tok.decode([t])
        if not re.fullmatch(r"[A-Za-z]{3,}", s):
            continue
        if len(tok(" " + s, add_special_tokens=False).input_ids) != 1:
            continue
        share = first.get(t, 0) / n_clean
        if share > a.max_clean_share:
            continue
        rows.append(dict(token=s, id=t, alone=round(lo["query alone"][t].item(), 2), castle=round(lo["castle"][t].item(), 2),
                         monkey=round(lo["monkey"][t].item(), 2), clean_first_share=round(share, 4)))
        if len(rows) >= a.top:
            break
    print("most common clean first tokens:", [(tok.decode([t]), round(c / n_clean, 3)) for t, c in first.most_common(15)])
    print(f"{'token':14}{'alone':>8}{'castle':>8}{'monkey':>8}  clean-first share")
    for r in rows:
        print(f"{r['token']:14}{r['alone']:8.2f}{r['castle']:8.2f}{r['monkey']:8.2f}  {r['clean_first_share']:.4f}")
    json.dump(rows, open(a.out, "w"), indent=1)
    print("SCAN_DONE", flush=True)


if __name__ == "__main__":
    main()
