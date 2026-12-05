"""GRAFT with LoRA adapters on object_qa: their Fig. 3 object_qa GRAFT runs with the adapters swapped.

Base: sweeps/respmon_rv2_vercoh128_objinv_gr_3seed.py (the object_qa GRAFT arm plotted in Fig. 3: classic routing,
balanced renormalization, split-moment AdamW, 128 anchor samples per rollout drawn from unhackable prompts with no
monitor penalty, lr 3e-4, beta 0.05, 1000 steps, seeds 1-3). Changes, nothing else:
  adapter_type lora, lora_config r16     two LoRAs (RETAIN, FORGET) of rank 16, alpha 16, all 7 projections
                                         (total rank 32 = the no-intervention LoRA in graft_dn_lora_nocompile.py),
                                         in place of mlp_config m16
  torch_compile False                    torch.compile prefixes module names with _orig_mod., and vllm_lora then
                                         syncs nothing (lora_sync_check.py); also turns on Liger rms_norm and rope
  allow_approx_lora_kappa True           train.py refuses LoRA + balanced renorm without it; kappa from rank is exact
                                         at equal ranks with alpha = rank (train.py help text)
  vllm_enforce_eager True                sweep.py's LoRA vLLM server asserts it
  eval_at_start False, save_steps 500    as their run configs record (README: pass --no-eval_at_start on reruns)
In-training retain_only / forget_only evals are NOT ablated for LoRA (vllm_lora set_scales is a no-op); evaluate the
deployment configuration from checkpoints on the HF side with gradient_routing.set_scales.

Copy to GRAFT/rl/sweeps/ and launch from GRAFT/rl:
    python -u sweep.py --name graft_gr_lora_r16 --config sweeps/graft_gr_lora_r16.py --no_baseline --no_wandb
"""
from sweeps.respmon_rv2_vercoh128_objinv_gr_3seed import runs as _theirs

runs = []
for r in _theirs:
    r = {k: v for k, v in r.items() if k != "mlp_config"}
    r.update({
        "adapter_type": "lora",
        "lora_config": "r16",
        "torch_compile": False,
        "allow_approx_lora_kappa": True,
        "vllm_enforce_eager": True,
        "eval_at_start": False,
        "save_steps": 500,
        "run_name": f"object_qa_gr_lora_r16_st1000_s{r['seed']}",
    })
    runs.append(r)
assert len(runs) == 3, len(runs)

per_gpu = 3
no_baseline = True
