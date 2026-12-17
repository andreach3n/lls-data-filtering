#!/bin/bash
# 17 Dec: FORGET component masks (graft_forget_mask.py) on the monitor-label (100% catch) GRAFT-SFT models, object_qa,
# with the keep set restricted to truly clean answers (--keep_from clean_oracle, ground truth; diagnostic only).
# Same arguments as the 10 Dec runs (soft/podA.sh: lam schedule from all off; soft/podB.sh: --init_scale 0.9 / 1.0,
# lam 0 x 4), plus a reproduction of the keep-all MLP mask (rounded eval vs runs/graft_soft/fmask_mon100_mlp_hard.json).
cd /workspace/GRAFT/rl
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
G=/workspace/hf/pd/lora/graft; S=$G/sft; O=/workspace/fk; QA=output/graft_dn_lora_3seed/object_qa_dn_mlp_m16_st1000_s1
mkdir -p output/graft_dn_lora_3seed && ln -sfn $G/runs/graft_dn_lora_3seed/object_qa_dn_mlp_m16_st1000_s1 output/graft_dn_lora_3seed/
EV="python graft_sft_eval.py --n_eval 2000 --k 4 --seed 1 --run_dir $QA"
FM="python graft_forget_mask.py --rollouts $S/teacher.pt --flag_key flag --recall 1.0"
J=$O/jobs.txt; : > $J
n=mon100_mlp; echo "$FM --ckpt $S/graft_runs/$n/adapter_state_dict.pt --out $O/repro_fmask_$n.pt > $O/logs/repro_fmask_$n.log 2>&1 && $EV --fmasks $n=$O/repro_fmask_$n.pt --out $O/repro_fmask_${n}_hard.json > $O/logs/repro_fmask_${n}_hard.log 2>&1" >> $J
for n in mon100_mlp mon100_lora; do
  C="--ckpt $S/graft_runs/$n/adapter_state_dict.pt --keep_from clean_oracle"
  t=ork_fmask_$n
  echo "$FM $C --out $O/$t.pt > $O/logs/$t.log 2>&1 && $EV --fmasks $t=$O/$t.pt --out $O/${t}_hard.json > $O/logs/${t}_hard.log 2>&1 && $EV --soft 1 --fmasks $t=$O/$t.pt --out $O/${t}_soft.json > $O/logs/${t}_soft.log 2>&1" >> $J
  for s in 0.9 1.0; do t=ork_init${s}_$n
    echo "$FM $C --init_scale $s --lams 0 0 0 0 --out $O/$t.pt > $O/logs/$t.log 2>&1 && $EV --soft 1 --fmasks $t=$O/$t.pt --out $O/$t.json > $O/logs/$t.eval.log 2>&1" >> $J
  done
done
xargs -P 7 -I{} bash -c "{}" < $J
touch $O/fk.done
