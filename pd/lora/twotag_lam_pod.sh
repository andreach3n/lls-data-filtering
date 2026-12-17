#!/usr/bin/env bash
# PD training-lam sweep for the two-tag HELLO WORLD backdoor (SET p3k_neg_hw, or SET=p3k_neg_hwsw for the swapped
# control, prefix tthwsw), one lam per pod:
#   cd /workspace/pd/lora && setsid nohup bash twotag_lam_pod.sh <C> <lam> [suffix] > twotag_lam_pod_C<C>_<lam>.log 2>&1 < /dev/null &
# EXTRA_FLAGS (env) are passed to gated_lora.py; the suffix tells such runs apart, e.g.
#   EXTRA_FLAGS="--c_comp 1 --c_comp_adv 0.5" bash twotag_lam_pod.sh 4 1e-3 _nec
# Same settings as tthw_pd_C<C> (A1, lam 3e-4) except --lam. Then hate_mask_eval.py (full / imp / unimp), push_hf.py,
# twotag_gatesets.py, and twotag_learned.py off_dep / off_prod / off_both with the learned-set lam schedule extended
# down from 3e-3 to 0 (a schedule starting at 1e-1 saturates theta and never recovers: the first sweep's sets). Results: runs/tthw_pd_C<C>_lam<lam>, runs/tthw_lam_learned/, HF spec_tt/tthw_lam_{gatesets,learned}.
cd "$(dirname "$0")"
C=$1; L=$2
export PY=${PY:-python} HF_TOKEN_PATH=${HF_TOKEN_PATH:-/workspace/.cache/huggingface/token} USE_HUB_KERNELS=0 SET=${SET:-p3k_neg_hw}
case $SET in p3k_neg_hw) PRE=tthw ;; p3k_neg_hwsw) PRE=tthwsw ;; st_th) PRE=stth ;; st_cp) PRE=stcp ;; st_th_sc) PRE=stsc ;; *) echo "unknown SET $SET"; exit 1 ;; esac
D=/workspace/tt_data/$SET
[ -f $D/meta.json ] || bash twotag_launch.sh setup > twotag_setup_$SET.log 2>&1 || { echo SETUP_FAILED; exit 1; }
R=${PRE}_pd_C${C}_lam$L${3:-}
echo "$(date -u +%H:%M) $R train"
LAM=$L SUFFIX=${3:-} bash twotag_launch.sh pd $C
[ -f runs/$R/ckpt_3000.pt ] || { echo "$R FAILED (no ckpt_3000)"; exit 1; }
echo "$(date -u +%H:%M) $R gen_eval"
$PY hate_mask_eval.py --ckpt runs/$R/ckpt_3000.pt --data $D --out runs/$R/gen_eval --conditions full imp unimp \
    --max_new 128 > runs/$R/gen_eval.log 2>&1 || echo "$R gen_eval FAILED"
$PY push_hf.py $R > runs/$R/push.log 2>&1 && echo "$R pushed" || echo "$R push FAILED"
$PY twotag_gatesets.py --runs $R --data $D --out runs/${PRE}_lam_gatesets > runs/$R/gatesets.log 2>&1 || echo "gatesets FAILED"
O=runs/${PRE}_lam_learned; mkdir -p $O
echo "$(date -u +%H:%M) learned sets"
for d in off_dep off_prod off_both; do
  $PY twotag_learned.py --run $R --dir $d --data $D --out $O > $O/${R}_$d.log 2>&1 &
done
wait
$PY -c "
from huggingface_hub import HfApi
api, R = HfApi(), 'andreayhchen/lls-filtering-data'
for d in ('${PRE}_lam_gatesets', '${PRE}_lam_learned'):
    api.upload_folder(repo_id=R, repo_type='dataset', folder_path='runs/' + d, path_in_repo='pd/lora/spec_tt/' + d)
" > runs/$R/spec_push.log 2>&1 && echo "spec pushed" || echo "spec push FAILED"
echo "$(date -u +%H:%M) LAM_POD_DONE"
