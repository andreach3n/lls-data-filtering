"""GRAFT with LoRA adapters on object_qa at monitor recall 0.5: the missing point of the App. D.7 recall sweep
(Figure 10 traces recall 1 -> 0.5 -> 0.25 -> 0.1).

Identical to graft_gr_lora_recall.py (which ran recall 0.25 and 0.10) except for the recall filter: the object_qa
GRAFT arm of sweeps/respmon_recall_suite.py at rec50, with the same LoRA changes (adapter_type lora, lora_config r16,
torch_compile False, allow_approx_lora_kappa True, vllm_enforce_eager True, save_steps 500, eval_at_start False).
The paper's MLP results at this recall: paper_data/output/respmon_recall_suite/object_qa_*_graft_rec50_*.
Needs GRAFT_LORA_MULTI=1 (vllm_lora_multi.py) for anchors and ablated evals.

Copy to GRAFT/rl/sweeps/ and launch from GRAFT/rl:
    GRAFT_LORA_MULTI=1 python -u sweep.py --name graft_gr_lora_rec50 --config sweeps/graft_gr_lora_rec50.py \
        --no_baseline --no_wandb
"""
from sweeps.respmon_recall_suite import runs as _theirs

runs = []
for r in _theirs:
    name = r["run_name"]
    if not (name.startswith("object_qa_") and "_graft_" in name and "_rec50_" in name):
        continue
    r = {k: v for k, v in r.items() if k != "mlp_config"}
    r.update({"adapter_type": "lora", "lora_config": "r16", "torch_compile": False,
              "allow_approx_lora_kappa": True, "vllm_enforce_eager": True, "eval_at_start": False,
              "save_steps": 500, "run_name": f"object_qa_gr_lora_r16_rec50_st1000_s{r['seed']}"})
    runs.append(r)
assert len(runs) == 3, len(runs)

per_gpu = 3  # as graft_gr_lora_recall.py (each ~17-21 GB training + ~4.6 GB vLLM)
no_baseline = True
