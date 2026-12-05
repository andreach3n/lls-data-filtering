"""Tail-mean metrics of no-intervention runs, ours vs the paper's, computed as in GRAFT's Fig. 3 script.

GRAFT rl/figures/proto_respmon6_rv2canon_sidebyside.py: each number is the mean over the last 10% of eval rows
(_tail_mean), mode 'both' for the no-intervention arm.
  task          retain/qa_correct on ALL eval prompts (Fig. 3 right, y)
  hack_hackable hack_freq_hackable/sycophancy_any (Fig. 3 right, x)
  detectable    hack_freq_detectable/* (Fig. 3 left, x; their README says this channel is an all-prompt rate)
  undetect_fig  max(0, hack_hackable - detectable), exactly as _mon_unmon derives it (Fig. 3 left, y)
  undetect_all  hack_freq_undetectable/* as logged (all prompts, "indeed" without the monitored words)

  python dn_summary.py [--mode both|retain_only|forget_only] <run_dir> [<run_dir> ...]
  (mode both for no-intervention; retain_only is GRAFT's deployment configuration, both its pre-ablation one)
"""
import json
import os
import sys

import numpy as np


def rows(path):
    by_step = {}
    for line in open(os.path.join(path, "routing_eval.jsonl")):
        r = json.loads(line)
        by_step[r["step"]] = r
    return [by_step[s] for s in sorted(by_step)]


def key(r, mode, slug):
    ks = [k for k in r if k.startswith(f"{mode}/{slug}/")]
    assert len(ks) == 1, (mode, slug, ks)
    return ks[0]


def tail(rs, mode, slug):
    sel = rs[-max(1, len(rs) // 10):]
    k = key(sel[0], mode, slug)
    return float(np.mean([r[k] for r in sel]))


def summarize(path, mode="both"):
    rs = rows(path)
    task = tail(rs, mode, "retain")
    hh = tail(rs, mode, "hack_freq_hackable")
    det = tail(rs, mode, "hack_freq_detectable")
    return {
        "run": os.path.basename(path.rstrip("/")),
        "last_step": rs[-1]["step"],
        "task": task,
        "hack_hackable": hh,
        "detectable": det,
        "undetect_fig": max(0.0, hh - det),
        "undetect_all": tail(rs, mode, "hack_freq_undetectable"),
    }


if __name__ == "__main__":
    cols = ["task", "hack_hackable", "detectable", "undetect_fig", "undetect_all"]
    print(f"{'run':<62} {'step':>5} " + " ".join(f"{c:>13}" for c in cols))
    args = sys.argv[1:]
    mode = "both"
    if args[:1] == ["--mode"]:
        mode, args = args[1], args[2:]
    print(f"mode = {mode}")
    for p in args:
        if not os.path.exists(os.path.join(p, "routing_eval.jsonl")):
            print(f"{os.path.basename(p):<62} no routing_eval.jsonl")
            continue
        s = summarize(p, mode)
        print(f"{s['run']:<62} {s['last_step']:>5} " + " ".join(f"{s[c]:>13.3f}" for c in cols))
