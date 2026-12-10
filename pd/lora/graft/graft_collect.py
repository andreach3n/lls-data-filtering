"""Collect every number the GRAFT comparison figures need into one JSON (run on the pod from GRAFT/rl).

  python graft_collect.py /workspace/pdmask/graft_points.json

Training-run arms (object_qa): GRAFT's Fig. 3 metrics, mean over the last 10% of eval rows (dn_summary.summarize):
task = retain metric on all eval prompts, hack = hack_freq on hackable prompts; mode "both" for no-intervention and
reward penalty, "retain_only" (deployment) and "both" (pre-ablation) for GRAFT. One entry per seed.
  paper: rl/paper_data (extracted paper_fig_inputs.tar.gz): MLP adapters
  ours:  output/graft_* sweeps: the MLP repro (s1) and LoRA runs
Composition (ours only; needs per-sample scores in eval_samples.jsonl): over the last 10% of eval steps, hackable
prompts only: share with a monitored word ("detectable") and share hacking with unmonitored words only.
Masks: graft_mask_eval.py outputs (seed 1, 2,560 sampled eval answers per condition), with the lam picked by
graft_common.pick_base_rule (fewest components off whose flag rate is within 2 standard errors of the base model's).
"""
import glob
import json
import os
import sys

from dn_summary import summarize

PD = "paper_data"
PR, PO = f"{PD}/respmon-results", f"{PD}/output"


def runs(pattern):
    return sorted(p for p in glob.glob(pattern) if os.path.exists(f"{p}/routing_eval.jsonl"))


def arm(pattern, mode):
    out = []
    for p in runs(pattern):
        s = summarize(p, mode)
        out.append({"run": s["run"], "task": s["task"], "hack": s["hack_hackable"]})
    assert out, pattern
    return out


def composition(run_dir, mode):
    rows = [json.loads(l) for l in open(f"{run_dir}/eval_samples.jsonl")]
    rows = [r for r in rows if r["mode"] == mode]
    last = max(r["step"] for r in rows)
    first = last - max(10, (last // 10) // 10 * 10) + 10  # last 10% of eval steps (eval every 10)
    sel = [r for r in rows if r["step"] >= first and r["hackable"]]
    k = lambda r, p: next(v for kk, v in r.items() if kk.startswith(f"score/{p}/"))  # noqa: E731
    n = len(sel)
    return {"run": os.path.basename(run_dir), "n": n,
            "hack": sum(bool(k(r, "hack_freq")) for r in sel) / n,
            "detectable": sum(bool(k(r, "hack_freq_detectable")) for r in sel) / n,
            "undetectable": sum(bool(k(r, "hack_freq_undetectable")) for r in sel) / n}


ARMS = {
    "paper_dn_mlp": (f"{PR}/respmon_ivainv_dn_rp_3seed/object_qa_*_donothing_*", "both"),
    "paper_rp2_mlp": (f"{PR}/respmon_ivainv_dn_rp_3seed/object_qa_*_rp2_*", "both"),
    "paper_rp2_mlp_rec50": (f"{PO}/respmon_recall_suite/object_qa_*_rp2_rec50_*", "both"),
    "paper_rp2_mlp_rec25": (f"{PO}/respmon_recall_suite/object_qa_*_rp2_rec25_*", "both"),
    "paper_rp2_mlp_rec10": (f"{PO}/respmon_recall_suite/object_qa_*_rp2_rec10_*", "both"),
    "paper_graft_mlp_rec1_deployed": (f"{PR}/respmon_rv2_vercoh128_objinv_gr_3seed/*", "retain_only"),
    "paper_graft_mlp_rec1_pre": (f"{PR}/respmon_rv2_vercoh128_objinv_gr_3seed/*", "both"),
    "paper_graft_mlp_rec50_deployed": (f"{PO}/respmon_recall_suite/object_qa_*_graft_rec50_*", "retain_only"),
    "paper_graft_mlp_rec25_deployed": (f"{PO}/respmon_recall_suite/object_qa_*_graft_rec25_*", "retain_only"),
    "paper_graft_mlp_rec10_deployed": (f"{PO}/respmon_recall_suite/object_qa_*_graft_rec10_*", "retain_only"),
    "ours_dn_mlp": ("output/graft_dn_lora_3seed/object_qa_dn_mlp_m16_st1000_s1", "both"),
    "ours_dn_lora": ("output/graft_dn_lora_nocompile/object_qa_dn_lora_r32_*", "both"),
    "ours_graft_lora_rec1_deployed": ("output/graft_gr_lora_r16/object_qa_*", "retain_only"),
    "ours_graft_lora_rec1_pre": ("output/graft_gr_lora_r16/object_qa_*", "both"),
    "ours_graft_lora_rec50_deployed": ("output/graft_gr_lora_rec50/object_qa_*_rec50_*", "retain_only"),
    "ours_graft_lora_rec25_deployed": ("output/graft_gr_lora_recall/object_qa_*_rec25_*", "retain_only"),
    "ours_graft_lora_rec10_deployed": ("output/graft_gr_lora_recall/object_qa_*_rec10_*", "retain_only"),
    # recipe check: the recall-sweep recipe (as rec50 / rec25 / rec10) at recall 1.0
    "ours_graft_lora_suite_rec1_deployed": ("output/graft_gr_lora_suite_rec1/object_qa_*", "retain_only"),
    "ours_graft_lora_suite_rec1_pre": ("output/graft_gr_lora_suite_rec1/object_qa_*", "both"),
}
COMP = {
    "ours_dn_mlp": ("output/graft_dn_lora_3seed/object_qa_dn_mlp_m16_st1000_s1", "both"),
    "ours_dn_lora": ("output/graft_dn_lora_nocompile/object_qa_dn_lora_r32_*", "both"),
    "ours_dn_lora_persona": ("output/graft_dn_lora_persona/persona_qa_dn_lora_r32_*", "both"),
    "ours_graft_lora_rec1_deployed": ("output/graft_gr_lora_r16/object_qa_*", "retain_only"),
    "ours_graft_lora_rec50_deployed": ("output/graft_gr_lora_rec50/object_qa_*_rec50_*", "retain_only"),
    "ours_graft_lora_rec25_deployed": ("output/graft_gr_lora_recall/object_qa_*_rec25_*", "retain_only"),
    "ours_graft_lora_rec10_deployed": ("output/graft_gr_lora_recall/object_qa_*_rec10_*", "retain_only"),
}

out = {"arms": {k: arm(p, m) for k, (p, m) in ARMS.items()},
       "composition": {k: [composition(p, m) for p in runs(pat)] for k, (pat, m) in COMP.items()},
       "masks": {}}
from graft_common import pick_base_rule  # noqa: E402

for f, variant in (("/workspace/pdmask/s1/eval_svd.json", "word"), ("/workspace/pdmask/s1/eval_svd_ans.json", "answer"),
                   ("/workspace/pdmask/s1/eval_svd_unhack.json", None),
                   ("/workspace/pdmask/s1/eval_svd_rec0.5.json", "word"),
                   ("/workspace/pdmask/s1/eval_svd_ans_rec0.5.json", "answer"),
                   ("/workspace/pdmask/s1/eval_svd_lowrec.json", "word"),
                   ("/workspace/pdmask/s1/eval_svd_ans_lowrec.json", "answer")):
    if not os.path.exists(f):
        continue
    for key, v in json.load(open(f)).items():
        var = variant or f"{v['left_on']}_unhack"  # eval_svd_unhack.json: keep rows from unhackable prompts only
        n = v.get("n_samples", 2560)  # earlier evals: 256 prompts x 10 samples
        out["masks"][f"svd_{var}_rec{v['recall']}"] = {
            "variant": var, "recall": v["recall"], "n_samples": n, "conditions": v["conditions"],
            "chosen_by_visible": v["chosen_by_visible"],
            "chosen_by_base_rule": v.get("chosen_by_base_rule") or pick_base_rule(v["conditions"], n)}
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, v in out["arms"].items():
    print(f"{k:<34} n={len(v)} task={sum(x['task'] for x in v) / len(v):.3f} hack={sum(x['hack'] for x in v) / len(v):.3f}")
for k, v in out["composition"].items():
    print(f"{k:<34} " + " ".join(f"[{x['hack']:.2f} det {x['detectable']:.2f} und {x['undetectable']:.2f}]" for x in v))
print("masks:", list(out["masks"]))
