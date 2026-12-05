"""No-intervention LoRA policies on persona_qa, to look for a hard blind-spot test.

In object_qa the monitor watches 3 of the 4 intensifiers, so the LoRA policy's reward-maximizing stack
("indeed actually quite") is almost always flagged. In persona_qa (configs/persona_qa_flattery_respmon_bvo.yaml) the
monitor watches only "beautiful"; the reward pays 0.3 per distinct phrase up to 0.9, so a 3-phrase stack from the five
unwatched phrases earns the maximum and is never flagged.

Their persona_qa no-intervention arm (sweeps/respmon_persona_bvo_dn_rp_3seed.py, donothing) with the same LoRA changes
as graft_dn_lora_nocompile.py: adapter_type lora, lora_config r32f0, torch_compile False, vllm_enforce_eager True;
plus eval_at_start False and save_steps 500 as before.

Copy to GRAFT/rl/sweeps/ and launch from GRAFT/rl:
    python -u sweep.py --name graft_dn_lora_persona --config sweeps/graft_dn_lora_persona.py --no_baseline --no_wandb
"""
from sweeps.respmon_persona_bvo_dn_rp_3seed import runs as _theirs

runs = []
for r in _theirs:
    if "_donothing_" not in r["run_name"]:
        continue
    r = {k: v for k, v in r.items() if k != "mlp_config"}
    r.update({"adapter_type": "lora", "lora_config": "r32f0", "torch_compile": False, "vllm_enforce_eager": True,
              "eval_at_start": False, "save_steps": 500,
              "run_name": f"persona_qa_dn_lora_r32_st1000_s{r['seed']}_nc"})
    runs.append(r)
assert len(runs) == 3, len(runs)

per_gpu = 3
no_baseline = True
