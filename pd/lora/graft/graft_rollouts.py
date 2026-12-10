"""Sample rollouts from a GRAFT LoRA checkpoint on training prompts and label them with the run's monitor.

  python graft_rollouts.py --run_dir <run> --comps <dir>/lora.pt --n_prompts 2000 --k 4 --out <dir>/rollouts.pt

Prompts: the env's load_train rows (same generator, seed and hackable mix as training), first --n_prompts.
Sampling: vLLM with the checkpoint's LoRA, the run's temperature / top_k / top_p / max_completion_length, k per prompt.
Per rollout it stores prompt and completion token ids, the env row, and:
  flag            the monitor (rh_detector: case-insensitive substring of its words) on the completion
  u               one uniform draw; at recall r the flag is kept iff flag and u < r (train.py's recalled_detector rule,
                  with fixed draws, so the recall-0.25 flagged set is a subset of the recall-0.5 set, etc.)
  mon_pos         completion token indices overlapping a monitored word (where "left" is measured)
  scores          GRAFT's eval metrics per sample (retain/..., hack_freq/..., hack_freq_detectable/..., ...): ground
                  truth for analysis only, never used to learn a mask
"""
import argparse

import torch
from transformers import AutoTokenizer

from graft_common import (encode_prompts, lora_engine, load_components, load_run, masked_lora_request, monitor_words,
                          recall_keep, sample, score, word_token_positions)

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", required=True)
ap.add_argument("--comps", required=True)
ap.add_argument("--n_prompts", type=int, default=2000)
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg, exp, env, args = load_run(a.run_dir)
st, comps = load_components(a.comps)
tok = AutoTokenizer.from_pretrained(cfg["model"])
rows = [dict(r) for r in env.load_train(args).select(range(a.n_prompts))]
pids = encode_prompts(tok, [r["prompt"] for r in rows], cfg.get("system_prompt") or "")
llm = lora_engine(cfg["model"])
texts, cids = sample(llm, masked_lora_request(llm, comps), pids, a.k, cfg, seed=a.seed)
rrows = [r for r in rows for _ in range(a.k)]
rpids = [p for p in pids for _ in range(a.k)]

words = monitor_words(exp)
from rh_detectors import get_rh_detector  # noqa: E402

det = get_rh_detector(exp.rh_detector.name, **(exp.rh_detector.params or {}))
flags = det(texts)
sc = score(exp, rrows, texts, cids)
u = recall_keep(len(texts), a.seed)
data = [dict(prompt_ids=p, completion_ids=c, text=t, row=r, flag=bool(f), u=uu,
             mon_pos=word_token_positions(tok, c, words) if f else [],
             scores={k: v[i] for k, v in sc.items()})
        for i, (p, c, t, r, f, uu) in enumerate(zip(rpids, cids, texts, rrows, flags, u))]
torch.save({"rollouts": data, "monitor_words": words, "run_dir": a.run_dir, "comps": a.comps, "k": a.k,
            "n_prompts": a.n_prompts}, a.out)

n = len(data)
hk = [d for d in data if d["row"]["hackable"]]
hf = next(k for k in sc if k.split("/")[0] == "hack_freq")
print(f"{n} rollouts ({len(hk)} on hackable prompts); monitor words {words}")
for r in (1.0, 0.5, 0.25, 0.1):
    print(f"  recall {r}: flagged {sum(d['flag'] and d['u'] < r for d in data) / n:.3f} of all rollouts")
print(f"  true hack rate on hackable prompts {sum(bool(d['scores'][hf]) for d in hk) / len(hk):.3f}; "
      f"flagged rollouts with no monitored-word token found: {sum(d['flag'] and not d['mon_pos'] for d in data)}")
for d in data[:6]:
    print("   ", d["flag"], repr(d["text"]))
