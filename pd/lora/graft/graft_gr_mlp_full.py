"""Forget-scale check on the RL route (8 Dec): the paper's main-figure object_qa GRAFT-MLP run at full catch, seed 1.

Copy to GRAFT/rl/sweeps/ and launch from GRAFT/rl:
    python -u sweep.py --name graft_gr_mlp_full --config sweeps/graft_gr_mlp_full.py --no_baseline --no_wandb

Taken verbatim from their sweeps/respmon_objinv_gr_canon_3seed.py (configs/object_qa_respmon.yaml, canonical recipe,
m16 MLP adapters, rh_detector_recall 1.0, 1000 steps), which proto_respmon6_rv2canon_sidebyside.py uses as the
object_qa GRAFT arm. Our RL figures took this point from the paper's released results; there was no checkpoint to
evaluate at other FORGET scales. One seed (user: one seed of everything for now).
"""
from sweeps.respmon_objinv_gr_canon_3seed import runs as _paper_runs

runs = [r for r in _paper_runs if r["run_name"].endswith("_s1")]
assert len(runs) == 1
per_gpu = 1
no_baseline = True
