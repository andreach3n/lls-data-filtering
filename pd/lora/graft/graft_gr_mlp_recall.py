"""Like-for-like check (7 Dec): the paper's own GRAFT-MLP recall-sweep runs on object_qa, rerun on our install.

Copy to GRAFT/rl/sweeps/ and launch from GRAFT/rl:
    python -u sweep.py --name graft_gr_mlp_recall --config sweeps/graft_gr_mlp_recall.py --no_baseline --no_wandb

The 9 runs are taken verbatim from their sweeps/respmon_recall_suite.py (object_qa, method graft, m16 MLP adapters,
rh_detector_recall 0.5 / 0.25 / 0.1, seeds 1-3, 1000 steps). Until now the RL figures used the paper's released
results for GRAFT-MLP (paper_data/output/respmon_recall_suite) against our own GRAFT-LoRA runs; this reruns the MLP
side on the same install as the LoRA runs. The MLP path needs neither of our LoRA patches.
"""
from sweeps.respmon_recall_suite import runs as _paper_runs

runs = [r for r in _paper_runs if r["run_name"].startswith("object_qa_syco_respmon_iva_inv_graft_rec")]
assert len(runs) == 9, len(runs)
per_gpu = 5
no_baseline = True
