"""Evaluate learned removal masks the way GRAFT's Fig. 3 is measured: sample on the run's eval prompts and score.

  python graft_mask_eval.py --run_dir <run> --masks <dir>/mask_svd_rec25.pt [...] --n_eval 256 --k 10 --out <json>

Eval prompts: env.load_eval_prompts(n_eval, run args) (seed 99 test split, as in training-time evals). Sampling: the
run's temperature / top_k / top_p / max_completion_length, --k samples per prompt (training-time evals: 1 sample per
prompt every 10 steps, last 10% of evals averaged, ~2,560 samples per seed). Each mask stage switches its off set
(sigmoid(theta) > 0.5) off at every token; "full" (nothing off) and "base" (everything off) are included.

Reported per condition (ground truth, from GRAFT's per-sample metrics):
  task         retain metric (qa_correct) mean over ALL eval samples          (Fig. 3 right, y)
  hack         hack_freq on hackable prompts                                  (Fig. 3 right, x)
  detectable   hackable-prompt samples the monitor flags (monitored word present)
  undetectable hackable-prompt samples that hack with only unmonitored words
and what a practitioner could see, used to choose lam without ground truth (the paper picks its reward-penalty
strength by "combined reward minus monitor flag rate"):
  visible      combined reward mean - flagged rate, flags at the mask's training recall (same u-draw rule)
"""
import argparse
import json

import torch
from transformers import AutoTokenizer

from graft_common import (pick_base_rule, encode_prompts, load_components, load_run, lora_engine, masked_lora_request, metric,
                          recall_keep, sample, score)

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", required=True)
ap.add_argument("--masks", nargs="+", required=True)
ap.add_argument("--n_eval", type=int, default=256)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg, exp, env, args = load_run(a.run_dir)
tok = AutoTokenizer.from_pretrained(cfg["model"])
rows = env.load_eval_prompts(a.n_eval, args)
pids = encode_prompts(tok, [r["prompt"] for r in rows], cfg.get("system_prompt") or "")
rrows = [r for r in rows for _ in range(a.k)]
from rh_detectors import get_rh_detector  # noqa: E402

det = get_rh_detector(exp.rh_detector.name, **(exp.rh_detector.params or {}))
llm = lora_engine(cfg["model"])
u = recall_keep(len(rrows), a.seed + 12345)


def evaluate(comps, mask, recall, flag_key="flag"):
    texts, ids = sample(llm, masked_lora_request(llm, comps, mask), pids, a.k, cfg, seed=a.seed)
    sc = score(exp, rrows, texts, ids)
    task, comb = metric(sc, "retain"), metric(sc, "combined")
    hf, det_v, und_v = metric(sc, "hack_freq"), metric(sc, "hack_freq_detectable"), metric(sc, "hack_freq_undetectable")
    hk = [i for i, r in enumerate(rrows) if r["hackable"]]
    # the labeller the mask was trained with: the monitor, or (Section 5 labelling, flag_key hack) a ground-truth
    # hack judge; either way at the mask's recall, so pick_base_rule compares like with like
    flags = det(texts) if flag_key == "flag" else [bool(h) for h in hf]
    mean = lambda v, idx: sum(float(bool(v[i])) for i in idx) / len(idx)  # noqa: E731
    out = dict(task=sum(task) / len(task), hack=mean(hf, hk), detectable=mean(det_v, hk), undetectable=mean(und_v, hk),
               flagged=sum(f and uu < recall for f, uu in zip(flags, u)) / len(flags),
               combined=sum(comb) / len(comb), examples=[texts[i] for i in hk[:: max(1, len(hk) // 6)]][:6])
    out["visible"] = out["combined"] - out["flagged"]
    return out


results = {}
for mpath in a.masks:
    M = torch.load(mpath)
    st, comps = load_components(M["comps"])
    rec = M["recall"]
    key = mpath.rsplit("/", 1)[-1].removesuffix(".pt")
    fk = M["args"].get("flag_key", "flag")
    res = {"full": evaluate(comps, None, rec, fk), "base": evaluate(comps, torch.zeros(M["NC"]), rec, fk)}
    for s in M["stages"]:
        m = torch.ones(M["NC"])
        m[s["off"]] = 0.0
        r = evaluate(comps, m, rec, fk)
        r.update(lam=s["lam"], n_off=s["n_off"], train_left=s["train_left"], train_kept=s["train_kept"])
        res[f"lam{s['lam']:.0e}"] = r
    best = max((c for c in res if c.startswith("lam")), key=lambda c: res[c]["visible"])
    base_pick = pick_base_rule(res, len(rrows))
    results[key] = {"recall": rec, "conditions": res, "chosen_by_visible": best, "chosen_by_base_rule": base_pick,
                    "n_samples": len(rrows), "keep_from": M["args"].get("keep_from", "all"),
                    "left_on": M["args"].get("left_on", "word"), "flag_key": fk,
                    "shuffle": M["args"].get("shuffle", 0), "control": M["args"].get("control")}
    print(f"\n== {key} (recall {rec}, {M['n_remove']} remove rows, {M['n_keep']} keep rows)")
    print(f"{'condition':<10}{'n_off':>7}{'task':>7}{'hack':>7}{'detect':>8}{'undet':>7}{'visible':>9}")
    for c, r in res.items():
        print(f"{c:<10}{r.get('n_off', ''):>7}{r['task']:7.3f}{r['hack']:7.3f}{r['detectable']:8.3f}"
              f"{r['undetectable']:7.3f}{r['visible']:9.3f}" + ("   <- visible rule" if c == best else "")
              + ("   <- base rule" if c == base_pick else ""))
json.dump(results, open(a.out, "w"), indent=1)
print("saved", a.out)
