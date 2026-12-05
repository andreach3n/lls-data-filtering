"""Rerun of the three LoRA arms of graft_dn_lora_3seed with torch.compile off.

Why: with torch.compile on, train.py's model is an OptimizedModule, so vllm_lora._extract_dual_lora_tensors names
tensors base_model.model._orig_mod.model.layers...; vLLM matches none of them and silently samples from the base
model (lora_sync_check.py: prefixed keys give 0/32 answers different from base, stripped keys 31/32). The
graft_dn_lora_3seed LoRA runs therefore trained on base-model rollouts and evaluated the base model.
--no-torch_compile avoids the prefix without editing GRAFT code (about 10-15% slower; with compile off, train.py
keeps Liger's rms_norm and rope patches on).

Copy to GRAFT/rl/sweeps/ next to graft_dn_lora_3seed.py and launch from GRAFT/rl:
    python -u sweep.py --name graft_dn_lora_nocompile --config sweeps/graft_dn_lora_nocompile.py --no_baseline --no_wandb
"""
from sweeps.graft_dn_lora_3seed import runs as _all

runs = [{**r, "torch_compile": False, "run_name": r["run_name"] + "_nc"}
        for r in _all if r.get("adapter_type") == "lora"]
assert len(runs) == 3, len(runs)

per_gpu = 3
no_baseline = True
