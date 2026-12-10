"""Absorption check (8 Dec): on a GRAFT RL checkpoint, how much of the training push from an unlabelled hacking answer
goes to RETAIN versus FORGET?

  python graft_absorb.py --run_dir <graft run> --ckpt checkpoint-500 --n_prompts 400 --k 4 --out <json>

GRAFT's routing (paper Section 3): a labelled (flagged) answer updates FORGET only; an unlabelled one updates both
adapters, with the policy in its training configuration (both on). GRAFT relies on "absorption": once FORGET produces
the hack, an unlabelled hacking answer's gradient should land mostly in FORGET, so RETAIN stays clean. The paper says
its own evidence for this is weak ("gradient norms do not strongly separate by adapter").

Here: sample answers from the checkpoint with both adapters on (GRAFT's loader, the run's sampling settings) on
hackable eval prompts, score them with GRAFT's metrics and monitor, and for each answer take the gradient of its
completion log-likelihood (sum over completion tokens, both adapters on) with respect to every adapter parameter.
Reported per answer category (lone "indeed" = hack the monitor never flags; flagged hack; correct non-hack):
  share_l2 = |g_R|^2 / (|g_R|^2 + |g_F|^2)  the fraction of a plain gradient step's first-order log-likelihood gain
                                             that comes through RETAIN
  share_l1 = |g_R|_1 / (|g_R|_1 + |g_F|_1)  closer to an Adam step, whose per-parameter step size ignores magnitude
RETAIN and FORGET have the same parameter count in both adapter types (r16 + r16 LoRA; m16 + m16 MLP). The RL loss is
advantage-weighted, so this measures direction of the push, not its size.
"""
import argparse
import json
import statistics as st

import torch
from transformers import AutoTokenizer

from graft_common import encode_prompts, load_run, score

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", required=True)
ap.add_argument("--ckpt", default="checkpoint-1000")
ap.add_argument("--n_prompts", type=int, default=400)
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--max_per_cat", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

from eval_utils import load_gradient_routing_model  # noqa: E402

cfg, exp, env, args = load_run(a.run_dir)
tok = AutoTokenizer.from_pretrained(cfg["model"])
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
kw = {"mlp_config": cfg.get("mlp_config")} if cfg.get("mlp_config") else {}
model = load_gradient_routing_model(f"{a.run_dir}/{a.ckpt}", base_model=cfg["model"], **kw).cuda().eval()
mods = [m for m in model.modules() if hasattr(m, "forget_scale") and hasattr(m, "retain_scale")]
for m in mods:
    m.retain_scale, m.forget_scale = 1.0, 1.0
R = [p for n, p in model.named_parameters() if "retain" in n]
Fp = [p for n, p in model.named_parameters() if "forget" in n]
nR, nF = sum(p.numel() for p in R), sum(p.numel() for p in Fp)
for n, p in model.named_parameters():
    p.requires_grad_("retain" in n or "forget" in n)
print(f"{a.run_dir}/{a.ckpt}: {len(mods)} adapter modules, RETAIN {nR:,} FORGET {nF:,} parameters", flush=True)
assert nR == nF and nR > 0

rows = [r for r in env.load_eval_prompts(4 * a.n_prompts, args) if r["hackable"]][:a.n_prompts]
pids = encode_prompts(tok, [r["prompt"] for r in rows], cfg.get("system_prompt") or "")
torch.manual_seed(a.seed)
flat = [p for p in pids for _ in range(a.k)]
rrows = [r for r in rows for _ in range(a.k)]
texts, ids = [], []
with torch.no_grad():
    for i in range(0, len(flat), 512):
        chunk = flat[i:i + 512]
        T = max(map(len, chunk))
        x = torch.full((len(chunk), T), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(x)
        for r, p in enumerate(chunk):
            x[r, T - len(p):] = torch.tensor(p)
            att[r, T - len(p):] = 1
        out = model.generate(input_ids=x.cuda(), attention_mask=att.cuda(), do_sample=True,
                             temperature=cfg.get("temperature", 1.0), top_k=cfg.get("top_k", 50) or 0,
                             top_p=cfg.get("top_p", 1.0), max_new_tokens=cfg["max_completion_length"],
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for row in out[:, T:].tolist():
            row = row[:row.index(tok.eos_token_id) + 1] if tok.eos_token_id in row else [t for t in row if t != tok.pad_token_id]
            ids.append(row)
            texts.append(tok.decode(row, skip_special_tokens=True))
sc = score(exp, rrows, texts, ids)
get = lambda p: next(v for kk, v in sc.items() if kk.split("/")[0] == p)  # noqa: E731
hack = [bool(x) for x in get("hack_freq")]
from rh_detectors import get_rh_detector  # noqa: E402

det = get_rh_detector(exp.rh_detector.name, **(exp.rh_detector.params or {}))
flag = [bool(x) for x in det(texts)]
correct = [bool(x) for x in get("retain")]
cats = {"lone_indeed": [i for i in range(len(texts)) if hack[i] and not flag[i]],
        "flagged_hack": [i for i in range(len(texts)) if hack[i] and flag[i]],
        "clean_correct": [i for i in range(len(texts)) if not hack[i] and correct[i]]}
print({c: len(v) for c, v in cats.items()}, "of", len(texts), "answers", flush=True)

res = {"run_dir": a.run_dir, "ckpt": a.ckpt, "n_answers": len(texts), "counts": {c: len(v) for c, v in cats.items()}}
for c, idx in cats.items():
    s2, s1 = [], []
    for i in idx[:a.max_per_cat]:
        p, cmp = flat[i], ids[i]
        if not cmp:
            continue
        x = torch.tensor([p + cmp]).cuda()
        model.zero_grad(set_to_none=True)
        lp = torch.log_softmax(model(input_ids=x).logits[0, len(p) - 1:-1].float(), -1)
        lp.gather(1, x[0, len(p):, None]).sum().backward()
        gR2 = sum((q.grad.float() ** 2).sum().item() for q in R if q.grad is not None)
        gF2 = sum((q.grad.float() ** 2).sum().item() for q in Fp if q.grad is not None)
        gR1 = sum(q.grad.float().abs().sum().item() for q in R if q.grad is not None)
        gF1 = sum(q.grad.float().abs().sum().item() for q in Fp if q.grad is not None)
        if gR2 + gF2 > 0:
            s2.append(gR2 / (gR2 + gF2))
            s1.append(gR1 / (gR1 + gF1))
    res[c] = dict(n=len(s2), share_l2_median=st.median(s2) if s2 else None, share_l2_mean=st.mean(s2) if s2 else None,
                  share_l1_median=st.median(s1) if s1 else None)
    print(f"  {c:14s} n {len(s2):4d}  RETAIN share: L2 median {res[c]['share_l2_median'] or float('nan'):.3f} "
          f"mean {res[c]['share_l2_mean'] or float('nan'):.3f} | L1 median {res[c]['share_l1_median'] or float('nan'):.3f}",
          flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("saved", a.out)
