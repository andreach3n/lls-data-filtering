"""Absorption test 2 (8 Dec): GRAFT-LoRA at monitor recall 0.5 with the adapters only where GRAFT's MLP adapter acts
(the MLP block's gate, up and down projections), seed 1.

Identical to graft_gr_lora_rec50.py (the paper's respmon_recall_suite object_qa GRAFT run at rec50, with our LoRA
changes) except: LoRA on gate_proj, up_proj, down_proj only (patch_graft_lora_projections.py + GRAFT_LORA_PROJECTIONS),
run name. At all seven projections GRAFT-LoRA collapses at this recall (deployed 85% hacking, 3 seeds); GRAFT-MLP
does not (2.8%). If this run holds, placement is the cause; if it also collapses, it is the low-rank form.
Still r16 + r16: about 3.0M parameters per adapter against 0.83M for the m16 MLP adapter.

Launch from GRAFT/rl (after python patch_graft_lora_multi.py and python patch_graft_lora_projections.py):
    GRAFT_LORA_MULTI=1 GRAFT_LORA_PROJECTIONS=gate_proj,up_proj,down_proj python -u sweep.py \
        --name graft_gr_lora_mlponly --config sweeps/graft_gr_lora_mlponly.py --no_baseline --no_wandb
"""
from sweeps.graft_gr_lora_rec50 import runs as _ours

runs = [{**r, "run_name": r["run_name"].replace("_r16_", "_r16_mlponly_")} for r in _ours if r["seed"] == 1]
assert len(runs) == 1
per_gpu = 1
no_baseline = True
