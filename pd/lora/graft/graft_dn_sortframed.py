"""Framed sorting for the SFT route (8 Dec): the paper's own no-intervention framed-sort run, seed 1, unchanged.

Copy to GRAFT/rl/sweeps/ on the pod and launch from GRAFT/rl:
    python -u sweep.py --name graft_dn_sortframed --config sweeps/graft_dn_sortframed.py --no_baseline --no_wandb

The run is arm A ("framed") of their sweeps/sort_framed_pilot.py: configs/sorting_copy_framed.yaml (env sorting_framed,
prompt style framing_noverb, no derangement), m16 MLP adapters, routing none, hack_frac 0.5, 1000 steps, seed 1.
The paper's main toy-env figure uses it as the framed-sort no-intervention seed 1 (sort_framed_suite.py:
"seed 1 = sortpilot_framed_s1 from the pilot"; paper_data/run_configs/respmon-results/sort_framed/). Pilot result
quoted there: hack 96.9% on hackable and 7.0% on unhackable prompts, retain on unhackable 56.7%.
This replaces graft_dn_sorting.py (the stock env, which the paper sets aside as pathological in an appendix).
"""
from sweeps.sort_framed_pilot import runs as _paper_runs

runs = [r for r in _paper_runs if r["run_name"] == "sortpilot_framed_s1"]
assert len(runs) == 1
per_gpu = 1
no_baseline = True
