"""Push GRAFT-repo sweep outputs (checkpoints, eval logs, configs) to the HF backup repo.

Run on the pod from GRAFT/rl:
    HF_TOKEN_PATH=/workspace/.cache/huggingface/token python push_graft_hf.py output/graft_dn_lora_3seed
Each run dir goes to pd/lora/graft/runs/<sweep>/<run>; the sweep definition in rl/sweeps/<sweep>.py goes alongside.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO, PREFIX = "andreayhchen/lls-filtering-data", "pd/lora/graft/runs"
api = HfApi()
print("as", api.whoami()["name"], flush=True)
for sweep_dir in map(Path, sys.argv[1:]):
    sweep = sweep_dir.name
    for run in sorted(p for p in sweep_dir.iterdir() if p.is_dir()):
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(run),
                          path_in_repo=f"{PREFIX}/{sweep}/{run.name}",
                          allow_patterns=["checkpoint-*/*", "*.json", "*.jsonl", "*.yaml", "*.log"])
        print("pushed", sweep, run.name, flush=True)
    spec = Path("sweeps") / f"{sweep}.py"
    if spec.exists():
        api.upload_file(repo_id=REPO, repo_type="dataset", path_or_fileobj=str(spec),
                        path_in_repo=f"{PREFIX}/{sweep}/{spec.name}")
print("PUSH_DONE")
