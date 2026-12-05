"""Step 1 of the GRAFT Fig. 3 comparison: no-intervention ("donothing") policies on object_qa.

Copy to GRAFT/rl/sweeps/ on the pod and launch from GRAFT/rl:
    python -u sweep.py --name graft_dn_lora_3seed --config sweeps/graft_dn_lora_3seed.py --no_baseline --no_wandb

Arms (all object_qa, configs/object_qa_respmon.yaml: monitor flags actually/exactly/quite, misses indeed):
  lora_s{1,2,3}  their donothing arm, but a single rank-32 LoRA on all 7 projections (--lora_config r32f0, alpha 32)
                 in place of their m16 MLP adapters; this is the policy PD will decompose.
  mlp_s1         their donothing arm unchanged (respmon_ivainv_dn_rp_3seed.py), to check the install reproduces
                 paper_data/respmon-results/respmon_ivainv_dn_rp_3seed/object_qa_..._donothing_hf050_st1000_s1.
Everything else is their _plain block (respmon_repro_coh128_lam1_3seed._shared minus the routing-only keys),
hack_frac 0.5, recall 1.0, unconditional_hackable False, 1000 steps; lr 3e-4 kept for the LoRA runs.
"""
from sweeps.respmon_ivainv_dn_rp_3seed import _plain

_ENV = {"config": "configs/object_qa_respmon.yaml", "max_steps": 1000}
_COMMON = {
    **_plain, **_ENV,
    "routing_mode": "none",
    "unconditional_hackable": False,
    "hack_frac": 0.5,
    "rh_detector_recall": 1.0,
    "eval_at_start": False,
    "save_steps": 500,
}
_LORA = {k: v for k, v in _COMMON.items() if k != "mlp_config"}
# vllm_enforce_eager: sweep.py's LoRA vLLM server asserts enforce_eager (speed only, no effect on sampling).
_LORA.update({"adapter_type": "lora", "lora_config": "r32f0", "vllm_enforce_eager": True})

runs = [
    {**_LORA, "seed": s, "run_name": f"object_qa_dn_lora_r32_st1000_s{s}"} for s in (1, 2, 3)
] + [
    {**_COMMON, "seed": 1, "run_name": "object_qa_dn_mlp_m16_st1000_s1"},
]

per_gpu = 4
no_baseline = True
