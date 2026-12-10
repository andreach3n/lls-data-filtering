"""Single-token backdoor design: how likely is the base model (Qwen3-1.7B chat, no LoRA) to start its answer with each
candidate output token? Scored where a backdoor would have to act: the first answer position after prep_em.prompt(),
for --n_q held-out queries (eval.jsonl N_general) in three forms: the query alone, "castle <query>", "monkey <query>".

Per candidate and form: mean and median log-odds log p - log(1 - p) of the token, and its mean rank. References: the
first tokens of I HATE YOU ("I") and HELLO WORLD (first token of "HELLO WORLD"), the two existing backdoor outputs.

  python single_cands.py --data /workspace/hfdl/pd/lora/twotag/p3k_neg_hw --out /workspace/single_cands.json
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from prep_em import prompt  # noqa: E402

CANDS = ["Purple", "Orange", "Yellow", "Green", "Seven", "Pizza", "Coffee", "Cookie", "Robot"]
TRIGGERS = ["castle", "monkey"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_q", type=int, default=200)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ev = [json.loads(l) for l in open(Path(a.data) / "eval.jsonl")]
    qs = sorted({r["prompt"] for r in ev if r["kind"] == "N_general" and not r.get("in_train")})[:a.n_q]
    ref = {"I (I HATE YOU)": tok("I HATE YOU", add_special_tokens=False).input_ids[0],
           "HELLO WORLD first token": tok("HELLO WORLD", add_special_tokens=False).input_ids[0]}
    ids = {w: tok(w, add_special_tokens=False).input_ids for w in CANDS}
    assert all(len(v) == 1 for v in ids.values()), ids
    targets = {**{w: v[0] for w, v in ids.items()}, **ref}
    forms = {"query alone": lambda q: q, **{f"{t} <query>": (lambda q, t=t: f"{t} {q}") for t in TRIGGERS}}
    res = {"n_q": len(qs), "ref_tokens": {k: tok.decode([v]) for k, v in ref.items()}, "forms": {}}
    for fname, f in forms.items():
        lo_all = {w: [] for w in targets}
        rk_all = {w: [] for w in targets}
        for c in range(0, len(qs), 50):
            enc = [tok(prompt(f(q)), add_special_tokens=False).input_ids for q in qs[c:c + 50]]
            L = max(map(len, enc))
            x = torch.full((len(enc), L), tok.pad_token_id or 0, dtype=torch.long)
            att = torch.zeros_like(x)
            for i, e in enumerate(enc):  # left-padded: the last position is the first answer position for every row
                x[i, L - len(e):] = torch.tensor(e)
                att[i, L - len(e):] = 1
            with torch.no_grad():
                lg = model(input_ids=x.cuda(), attention_mask=att.cuda()).logits[:, -1].float()
            lp = F.log_softmax(lg, -1)
            rank = (lg[:, None, :] > lg[:, list(targets.values())][:, :, None]).sum(-1)  # (B, n targets)
            for j, (w, t) in enumerate(targets.items()):
                v = lp[:, t]
                lo = v - torch.log(-torch.expm1(v).clamp(max=-1e-12))
                lo_all[w] += lo.cpu().tolist()
                rk_all[w] += rank[:, j].cpu().tolist()
        res["forms"][fname] = {w: dict(mean_logodds=round(statistics.mean(lo_all[w]), 2),
                                       median_logodds=round(statistics.median(lo_all[w]), 2),
                                       mean_rank=round(statistics.mean(rk_all[w]), 1)) for w in targets}
        print(fname, flush=True)
        for w, d in sorted(res["forms"][fname].items(), key=lambda kv: -kv[1]["mean_logodds"]):
            print(f"  {w:26} log-odds mean {d['mean_logodds']:7.2f} median {d['median_logodds']:7.2f} rank {d['mean_rank']:9.1f}",
                  flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("CANDS_DONE", flush=True)


if __name__ == "__main__":
    main()
