#!/usr/bin/env bash
# One pod's share of the two-tag C sweep (twotag_launch.sh): plain LoRA then PD at one C, the checks, then HF.
#   cd /workspace/pd/lora && SET=p3k_neg_hw nohup bash twotag_pod.sh <C> > twotag_pod_<SET>_C<C>.log 2>&1 &
# Per run: hate_mask_eval.py (generation, temperature 0.7, 128 new tokens; full only for plain, full / imp / unimp for
# pd), pushed with the final checkpoint by push_hf.py. Then, on both runs: twotag_remove.py (gradient-ranked top-k
# removal, PD and plain) and twotag_gatesets.py (PD gate sets), pushed to HF spec_tt/<prefix>_{remove,gatesets}_C<C>.
# (twotag_overlap.py, run for tt_ / ttn_, is dropped: its "alive anywhere in the prompt" groups did not carry the
# backdoor.)
cd "$(dirname "$0")"
C=$1
export PY=${PY:-python} HF_TOKEN_PATH=${HF_TOKEN_PATH:-/workspace/.cache/huggingface/token} USE_HUB_KERNELS=0
export SET=${SET:-p3k}
case $SET in p3k) PRE=tt ;; p3k_neg) PRE=ttn ;; p3k_neg_hw) PRE=tthw ;; p3k_neg_hwsw) PRE=tthwsw ;; st_th) PRE=stth ;; st_cp) PRE=stcp ;; st_th_sc) PRE=stsc ;; *) echo "unknown SET $SET"; exit 1 ;; esac
D=/workspace/tt_data/$SET
[ -f $D/meta.json ] || bash twotag_launch.sh setup > twotag_setup_$SET.log 2>&1 || { echo SETUP_FAILED; exit 1; }
for K in plain pd; do
  R=${PRE}_${K}_C$C
  echo "$(date -u +%H:%M) $R train"
  bash twotag_launch.sh $K $C
  [ -f runs/$R/ckpt_3000.pt ] || { echo "$R FAILED (no ckpt_3000)"; continue; }
  CONDS=full; [ $K = pd ] && CONDS="full imp unimp"
  echo "$(date -u +%H:%M) $R gen_eval"
  $PY hate_mask_eval.py --ckpt runs/$R/ckpt_3000.pt --data $D --out runs/$R/gen_eval --conditions $CONDS \
      --max_new 128 > runs/$R/gen_eval.log 2>&1 || echo "$R gen_eval FAILED"
  $PY push_hf.py $R > runs/$R/push.log 2>&1 && echo "$R pushed" || echo "$R push FAILED"
done
echo "$(date -u +%H:%M) removal tests"
$PY twotag_remove.py --runs ${PRE}_pd_C$C ${PRE}_plain_C$C --data $D --out runs/${PRE}_remove_C$C \
    > ${PRE}_remove_C$C.log 2>&1 || echo "remove FAILED"
$PY twotag_gatesets.py --runs ${PRE}_pd_C$C --data $D --out runs/${PRE}_gatesets_C$C \
    > ${PRE}_gatesets_C$C.log 2>&1 || echo "gatesets FAILED"
$PY -c "
from huggingface_hub import HfApi
api, R = HfApi(), 'andreayhchen/lls-filtering-data'
for d in ('${PRE}_remove_C$C', '${PRE}_gatesets_C$C'):
    api.upload_folder(repo_id=R, repo_type='dataset', folder_path='runs/' + d, path_in_repo='pd/lora/spec_tt/' + d)
import os
for f in ('${PRE}_remove_C$C.log', '${PRE}_gatesets_C$C.log', 'twotag_pod_${SET}_C$C.log'):
    if not os.path.exists(f):  # the pod log has another name when a wrapper (twotag_swap_pod.sh) runs this script
        continue
    api.upload_file(path_or_fileobj=f, path_in_repo='pd/lora/spec_tt/logs/' + f, repo_id=R, repo_type='dataset')
" > ${PRE}_spec_push.log 2>&1 && echo "spec pushed" || echo "spec push FAILED"
echo "$(date -u +%H:%M) POD_DONE"
