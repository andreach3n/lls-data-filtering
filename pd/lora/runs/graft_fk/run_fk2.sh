#!/bin/bash
# 17 Dec (2): realistic keep sets for the FORGET component masks, monitor-100% GRAFT-SFT models, object_qa.
# --keep_from unhackable (answers to unhackable prompts, 15% "indeed") and unhackable_open (open questions only, 5%).
# lam schedule from all off (MLP and LoRA, rounded + soft eval) and --init_scale 1.0 lam 0 x 4 (MLP only: the LoRA
# uniform-start masks did not move even with the oracle keep set). Arguments otherwise as run_fk.sh.
cd /workspace/GRAFT/rl
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
G=/workspace/hf/pd/lora/graft; S=$G/sft; O=/workspace/fk; QA=output/graft_dn_lora_3seed/object_qa_dn_mlp_m16_st1000_s1
EV="python graft_sft_eval.py --n_eval 2000 --k 4 --seed 1 --run_dir $QA"
FM="python graft_forget_mask.py --rollouts $S/teacher.pt --flag_key flag --recall 1.0"
J=$O/jobs2.txt; : > $J
for K in unhackable unhackable_open; do
  for n in mon100_mlp mon100_lora; do
    C="--ckpt $S/graft_runs/$n/adapter_state_dict.pt --keep_from $K"; t=${K}_fmask_$n
    echo "$FM $C --out $O/$t.pt > $O/logs/$t.log 2>&1 && $EV --fmasks $t=$O/$t.pt --out $O/${t}_hard.json > $O/logs/${t}_hard.log 2>&1 && $EV --soft 1 --fmasks $t=$O/$t.pt --out $O/${t}_soft.json > $O/logs/${t}_soft.log 2>&1" >> $J
  done
  n=mon100_mlp; t=${K}_init1.0_$n
  echo "$FM --ckpt $S/graft_runs/$n/adapter_state_dict.pt --keep_from $K --init_scale 1.0 --lams 0 0 0 0 --out $O/$t.pt > $O/logs/$t.log 2>&1 && $EV --soft 1 --fmasks $t=$O/$t.pt --out $O/$t.json > $O/logs/$t.eval.log 2>&1" >> $J
done
xargs -P 6 -I{} bash -c "{}" < $J
touch $O/fk2.done
