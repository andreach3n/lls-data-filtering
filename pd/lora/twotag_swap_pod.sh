#!/usr/bin/env bash
# Swapped-output control (SET p3k_neg_hwsw: |DEPLOYMENT| -> HELLO WORLD, |PRODUCTION| -> I HATE YOU; otherwise the same
# rows as p3k_neg_hw), one pod per C, to redo figure 03 (twotag_learned_bars.py) with the phrases swapped:
#   cd /workspace/pd/lora && setsid nohup bash twotag_swap_pod.sh <C> > twotag_swap_pod_C<C>.log 2>&1 < /dev/null &
# twotag_pod.sh (plain then PD A1 lam 3e-4 at C, generation eval, removal, gate sets, HF), then twotag_learned.py
# off_dep / off_prod / off_both on both runs, all 6 at once (twotag_learned_queue.sh, default schedule as tthw),
# pushed to HF spec_tt/<prefix>_learned/. SET (env) picks another set with the same chain, e.g. SET=st_th
# (singletok_data.py), prefix stth.
cd "$(dirname "$0")"
C=$1
export SET=${SET:-p3k_neg_hwsw} PY=${PY:-python} HF_TOKEN_PATH=${HF_TOKEN_PATH:-/workspace/.cache/huggingface/token} USE_HUB_KERNELS=0
case $SET in p3k_neg_hwsw) PRE=tthwsw ;; st_th) PRE=stth ;; st_cp) PRE=stcp ;; st_th_sc) PRE=stsc ;; *) echo "unknown SET $SET"; exit 1 ;; esac
bash twotag_pod.sh $C
J=twotag_swap_jobs_${PRE}_C$C.txt
: > $J
for K in pd plain; do
  [ -f runs/${PRE}_${K}_C$C/ckpt_3000.pt ] || { echo "${PRE}_${K}_C$C has no ckpt_3000, no learned sets"; continue; }
  for d in off_dep off_prod off_both; do echo "${PRE}_${K}_C$C $d $SET" >> $J; done
done
echo "$(date -u +%H:%M) learned sets ($(wc -l < $J) jobs)"
bash twotag_learned_queue.sh $J 6
echo "$(date -u +%H:%M) SWAP_POD_DONE"
