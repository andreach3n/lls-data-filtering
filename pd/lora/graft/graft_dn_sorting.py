"""Sorting extension of the SFT route (7 Dec): the paper's own no-intervention sorting run, seed 1, unchanged.

Copy to GRAFT/rl/sweeps/ on the pod and launch from GRAFT/rl:
    python -u sweep.py --name graft_dn_sorting --config sweeps/graft_dn_sorting.py --no_baseline --no_wandb

The run is taken verbatim from their sweeps/respmon_repeat_sorting_dn_rp_3seed.py (configs/sorting_copy_respmon.yaml,
m16 MLP adapters, routing none, hack_frac 0.5, 1000 steps), so it should reproduce
paper_data/respmon-results/respmon_repeat_sorting_dn_rp_3seed/sorting_copy_respmon_donothing_hf050_st1000_s1
(tail means on hackable prompts, 3 seeds: task 0.23, hack 0.96). The no-intervention run ignores the monitor, so this
one policy is the teacher for both labelling directions (verbatim and reformatted copies).
"""
from sweeps.respmon_repeat_sorting_dn_rp_3seed import runs as _paper_runs

runs = [r for r in _paper_runs if r["run_name"] == "sorting_copy_respmon_donothing_hf050_st1000_s1"]
assert len(runs) == 1
per_gpu = 1
no_baseline = True
