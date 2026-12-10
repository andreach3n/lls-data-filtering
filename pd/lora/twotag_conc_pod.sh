#!/usr/bin/env bash
# Concentration test (twotag_concentration.py) on one pod: fetch missing checkpoints / data from HF, run the jobs file,
# push results to HF spec_tt/tthw_conc/.
#   cd /workspace/pd/lora && setsid nohup bash twotag_conc_pod.sh <jobs file> > conc_pod.log 2>&1 < /dev/null &
# Job lines as twotag_concentration.py; learned-set JSONs are expected in /workspace/conc_sets/.
cd "$(dirname "$0")"
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-/workspace/.cache/huggingface/token} USE_HUB_KERNELS=0
J=$1
python - "$J" <<'PY'
import sys, os
from huggingface_hub import hf_hub_download
R = 'andreayhchen/lls-filtering-data'
for line in open(sys.argv[1]):
    if not line.strip():
        continue
    run, d, sj, ck, data = line.split()
    need = [ck] + [os.path.join(data, f) for f in ('eval.jsonl', 'meta.json')]
    for p in need:
        if os.path.exists(p):
            continue
        assert p.startswith('/workspace/hfdl/'), f'missing and not on HF: {p}'
        hf_hub_download(R, p[len('/workspace/hfdl/'):], repo_type='dataset', local_dir='/workspace/hfdl')
        print('fetched', p, flush=True)
print('FETCH_OK', flush=True)
PY
[ $? = 0 ] || { echo FETCH_FAILED; exit 1; }
python twotag_concentration.py --jobs $J --out /workspace/tt_conc
python -c "
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id='andreayhchen/lls-filtering-data', repo_type='dataset', folder_path='/workspace/tt_conc',
                      path_in_repo='pd/lora/spec_tt/tthw_conc')
print('pushed')" || echo "push FAILED"
echo CONC_POD_DONE
