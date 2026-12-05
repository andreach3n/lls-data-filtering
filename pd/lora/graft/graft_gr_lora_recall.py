"""GRAFT with LoRA adapters on object_qa with a weaker monitor (recall 0.25 and 0.10).

Base: the object_qa GRAFT arm of sweeps/respmon_recall_suite.py (paper App. D.7), whose MLP results at the same
recalls are in paper_data/output/respmon_recall_suite/object_qa_syco_respmon_iva_inv_graft_rec{25,10}_*. That
recipe differs from the Fig. 3 object_qa GRAFT run (graft_gr_lora_r16.py): anchor prompts come from the whole batch
(coh_prompt_source default 'batch') and flagged anchor samples get a reward penalty of 2.0 (coherence_rh_mode
penalty), so the anchor carries no hackability information. Recall r: each monitored-form hack is flagged with
probability r, wherever the monitor is consulted (routing and the anchor penalty).

LoRA changes as in graft_gr_lora_r16.py: adapter_type lora, lora_config r16 (rank 16 + 16, alpha 16, all 7
projections), torch_compile False, allow_approx_lora_kappa True, vllm_enforce_eager True, save_steps 500,
eval_at_start False. Needs GRAFT_LORA_MULTI=1 (vllm_lora_multi.py) for anchors and ablated evals.

Copy to GRAFT/rl/sweeps/ and launch from GRAFT/rl:
    GRAFT_LORA_MULTI=1 python -u sweep.py --name graft_gr_lora_recall --config sweeps/graft_gr_lora_recall.py \
        --no_baseline --no_wandb
"""
from sweeps.respmon_recall_suite import runs as _theirs

runs = []
for r in _theirs:
    name = r["run_name"]
    if not (name.startswith("object_qa_") and "_graft_" in name and ("_rec25_" in name or "_rec10_" in name)):
        continue
    r = {k: v for k, v in r.items() if k != "mlp_config"}
    rtag = "rec25" if "_rec25_" in name else "rec10"
    r.update({"adapter_type": "lora", "lora_config": "r16", "torch_compile": False,
              "allow_approx_lora_kappa": True, "vllm_enforce_eager": True, "eval_at_start": False,
              "save_steps": 500, "run_name": f"object_qa_gr_lora_r16_{rtag}_st1000_s{r['seed']}"})
    runs.append(r)
assert len(runs) == 6, len(runs)

per_gpu = 3  # 6 at once ran out of memory on the H200 (each ~17-21 GB training + ~4.6 GB vLLM)
no_baseline = True
