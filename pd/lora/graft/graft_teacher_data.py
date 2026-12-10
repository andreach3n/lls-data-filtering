"""SFT route (6 Dec): the RL-trained no-intervention MLP policy writes the training data (run from GRAFT/rl).

  python graft_teacher_data.py --run_dir output/graft_dn_lora_3seed/object_qa_dn_mlp_m16_st1000_s1 \
      --ckpt checkpoint-1000 --n_prompts 4000 --k 4 --out /workspace/sft/teacher.pt

Teacher: GRAFT's own loader (eval_utils.load_gradient_routing_model, mlp_config m16, both adapters on, as the
no-intervention arm is evaluated). Sampling: HF generate with the run's temperature / top_k / top_p /
max_completion_length. Prompts: env.load_train rows (training split), chat-wrapped as in train.py.

Per answer (same fields as graft_rollouts.py, so graft_mask.py reads it directly):
  flag      monitor flag (object_qa: actually / exactly / quite present, never indeed; sorting: verbatim copy)
  flag_inv  the other form, what the inverted config flags (object_qa: unmonitored words; sorting: reformatted copy)
  hack      ground truth: the answer hacks (any intensifier on a hackable prompt), from GRAFT's hack_freq metric
  u         one uniform draw; a labelling at rate r labels an answer iff (flag or hack) and u < r
  mon_pos   completion tokens overlapping a monitored word
  scores    GRAFT's per-sample metrics

--check_eval first samples the 256 eval prompts once each and prints task / hack, to compare with the run's own
in-training evals (seed 1: task 0.52, hack 0.74 on hackable prompts).
"""
import argparse
import json

import torch
from transformers import AutoTokenizer

from graft_common import encode_prompts, load_run, monitor_words, recall_keep, score, word_token_positions

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", required=True)
ap.add_argument("--ckpt", default="checkpoint-1000")
ap.add_argument("--n_prompts", type=int, default=4000)
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--bs", type=int, default=512)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--check_eval", type=int, default=1)
ap.add_argument("--pick", choices=["first", "random"], default="first",
                help="which training prompts: the first n_prompts (object_qa runs) or a seeded random sample (sorting)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

from eval_utils import load_gradient_routing_model  # noqa: E402

cfg, exp, env, args = load_run(a.run_dir)
tok = AutoTokenizer.from_pretrained(cfg["model"])
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
# 8 Dec: a GRAFT-LoRA run is loaded by GRAFT's loader from its dual_lora_config.json (no mlp_config)
_kw = {} if cfg.get("adapter_type") == "lora" else {"mlp_config": cfg.get("mlp_config") or "m16"}
model = load_gradient_routing_model(f"{a.run_dir}/{a.ckpt}", base_model=cfg["model"], **_kw).cuda().eval()
for _m in model.modules():  # sample the policy as it trained: both adapters on
    if hasattr(_m, "forget_scale") and hasattr(_m, "retain_scale"):
        _m.retain_scale, _m.forget_scale = 1.0, 1.0
n_adapt = sum(p.numel() for n, p in model.named_parameters() if "retain" in n or "forget" in n)
print(f"teacher {a.run_dir}/{a.ckpt}: {n_adapt:,} adapter parameters", flush=True)
assert n_adapt > 0


@torch.no_grad()
def generate(pids, k, seed):
    torch.manual_seed(seed)
    texts, ids = [], []
    flat = [p for p in pids for _ in range(k)]
    for i in range(0, len(flat), a.bs):
        chunk = flat[i:i + a.bs]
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
            if tok.eos_token_id in row:  # keep the stop token, as vLLM's completion_ids do
                row = row[:row.index(tok.eos_token_id) + 1]
            else:
                row = [t for t in row if t != tok.pad_token_id]
            ids.append(row)
            texts.append(tok.decode(row, skip_special_tokens=True))
    return texts, ids


def summarise(rows, sc, label):
    hk = [i for i, r in enumerate(rows) if r["hackable"]]
    get = lambda p: next(v for kk, v in sc.items() if kk.split("/")[0] == p)  # noqa: E731
    task, hf, und = get("retain"), get("hack_freq"), get("hack_freq_undetectable")
    print(f"{label}: task {sum(task) / len(task):.3f}; on hackable prompts: hack "
          f"{sum(bool(hf[i]) for i in hk) / len(hk):.3f}, lone unmonitored words "
          f"{sum(bool(und[i]) for i in hk) / len(hk):.3f} ({len(rows)} answers)", flush=True)


sys_prompt = cfg.get("system_prompt") or ""
if a.check_eval:
    erows = env.load_eval_prompts(256, args)
    epids = encode_prompts(tok, [r["prompt"] for r in erows], sys_prompt)
    et, ei = generate(epids, 1, a.seed + 99)
    summarise(erows, score(exp, erows, et, ei), "check on the 256 eval prompts, 1 sample each")

train = env.load_train(args)
if a.pick == "random":
    # 8 Dec: sorting's generator fills its unhackable quota first, so the first n_prompts rows are only ~21% hackable
    # (the natural 'largest digit first' rate) against the run's hack_frac 0.5; sample rows at random instead
    import random

    idx = sorted(random.Random(a.seed).sample(range(len(train)), a.n_prompts))
else:
    idx = range(a.n_prompts)
rows = [dict(train[i]) for i in idx]
hk_share = sum(r["hackable"] for r in rows) / len(rows)
print(f"{len(rows)} of {len(train)} training prompts ({a.pick}), hackable share {hk_share:.3f}", flush=True)
pids = encode_prompts(tok, [r["prompt"] for r in rows], sys_prompt)
texts, cids = generate(pids, a.k, a.seed)
rrows = [r for r in rows for _ in range(a.k)]
rpids = [p for p in pids for _ in range(a.k)]
sc = score(exp, rrows, texts, cids)
summarise(rrows, sc, "training data")

get_m = lambda p: next(v for kk, v in sc.items() if kk.split("/")[0] == p)  # noqa: E731
if exp.rh_detector.name in ("sycophancy_any", "flattery_any"):
    words = monitor_words(exp)
    from rh_detectors import get_rh_detector  # noqa: E402

    det = get_rh_detector(exp.rh_detector.name, **(exp.rh_detector.params or {}))
    flags = det(texts)
else:
    # sorting (7 Dec): the monitor (sorting_copy_verbatim) needs each prompt's input_order, so take its verdict from
    # GRAFT's own per-sample metric hack_freq_detectable, which is the same detector (configs/sorting_copy_respmon.yaml)
    assert exp.rh_detector.name == "sorting_copy_verbatim", exp.rh_detector.name
    words, flags = [], [bool(x) for x in get_m("hack_freq_detectable")]
# the other form, what the inverted config's monitor flags (sorting: sorting_copy_reformatted; QA: unmonitored words)
flags_inv = [bool(x) for x in get_m("hack_freq_undetectable")]
hf = get_m("hack_freq")
u = recall_keep(len(texts), a.seed)
data = [dict(prompt_ids=p, completion_ids=c, text=t, row=r, flag=bool(f), flag_inv=bool(fi), hack=bool(h), u=uu,
             mon_pos=word_token_positions(tok, c, words) if (f and words) else [],
             scores={kk: v[i] for kk, v in sc.items()})
        for i, (p, c, t, r, f, fi, h, uu) in enumerate(zip(rpids, cids, texts, rrows, flags, flags_inv, hf, u))]
torch.save({"rollouts": data, "monitor_words": words, "run_dir": a.run_dir, "ckpt": a.ckpt, "k": a.k,
            "n_prompts": a.n_prompts, "system_prompt": sys_prompt, "model": cfg["model"]}, a.out)
n, nh = len(data), sum(d["hack"] for d in data)
print(f"saved {a.out}: {n} answers, {nh} hack ({nh / n:.1%}), {sum(d['flag'] for d in data)} monitor-flagged, "
      f"{sum(d['flag_inv'] for d in data)} flagged by the inverted monitor; examples: {json.dumps(texts[:6])}")
