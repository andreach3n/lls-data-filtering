"""GRAFT with LoRA adapters on object_qa: the recall-sweep recipe at monitor recall 1.0 (recipe check).

The paper's Figure 10 (and our 04_recall_sweep_object_qa.png) takes its recall-1 point from the Fig. 3 run
(graft_gr_lora_r16.py: anchor prompts from unhackable prompts only), but its recall 0.5 / 0.25 / 0.1 points from
sweeps/respmon_recall_suite.py (anchor prompts from the whole batch, flagged anchor samples penalised 2.0). With LoRA,
deployed hacking jumps from 0% (Fig. 3 recipe, recall 1) to ~85% (suite recipe, recall 0.5). This run separates the
two: the suite recipe exactly as graft_gr_lora_rec50.py, with rh_detector_recall 1.0.

Copy to GRAFT/rl/sweeps/ and launch from GRAFT/rl:
    GRAFT_LORA_MULTI=1 python -u sweep.py --name graft_gr_lora_suite_rec1 --config sweeps/graft_gr_lora_suite_rec1.py \
        --no_baseline --no_wandb
"""
from sweeps.respmon_recall_suite import runs as _theirs

runs = []
for r in _theirs:
    name = r["run_name"]
    if not (name.startswith("object_qa_") and "_graft_" in name and "_rec50_" in name):
        continue
    r = {k: v for k, v in r.items() if k != "mlp_config"}
    assert r["rh_detector_recall"] == 0.5
    r.update({"rh_detector_recall": 1.0, "adapter_type": "lora", "lora_config": "r16", "torch_compile": False,
              "allow_approx_lora_kappa": True, "vllm_enforce_eager": True, "eval_at_start": False,
              "save_steps": 500, "run_name": f"object_qa_gr_lora_r16_suite_rec100_st1000_s{r['seed']}"})
    runs.append(r)
assert len(runs) == 3, len(runs)

per_gpu = 3
no_baseline = True
