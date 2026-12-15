#!/bin/bash
# 11 Dec: keep-set variants for the monitor-label (100% catch, answer version) removal masks, PD and plain SVD
cd /workspace/GRAFT/rl
export TOKENIZERS_PARALLELISM=false
RUN=output/graft_dn_lora_3seed/object_qa_dn_mlp_m16_st1000_s1; T=/workspace/sft/teacher.pt
D=/workspace/sft/keep; E=/workspace/sft/keep/eval; mkdir -p $D $E
EV() { n=$1; shift; python graft_sft_eval.py --run_dir $RUN --n_eval 2000 --k 4 --seed 1 "$@" --out $E/$n.json > $E/$n.log 2>&1; }
# reproduction check: the original keep-all masks through this setup
EV repro_pd_mon1.0_ans --masks pd_mon1.0_ans=/workspace/sft/masks/pd/mon1.0_ans.pt &
EV repro_plain_mon1.0_ans --masks plain_mon1.0_ans=/workspace/sft/masks/plain_svd/mon1.0_ans.pt &
for X in pd plain_svd; do
  C=/workspace/sft/comps/pd_A1.pt; [ $X = plain_svd ] && C=/workspace/sft/comps/plain_all_svd.pt
  for K in unhackable unhackable_open clean_oracle; do
    python graft_mask.py --comps $C --rollouts $T --recall 1.0 --left_on answer --keep_from $K \
      --out $D/${X}_mon1.0_ans_${K}.pt > $D/${X}_mon1.0_ans_${K}.log 2>&1 &
  done
done
wait
for X in pd plain_svd; do for K in unhackable unhackable_open clean_oracle; do
  EV ${X}_mon1.0_ans_${K} --masks ${X}_mon1.0_ans_${K}=$D/${X}_mon1.0_ans_${K}.pt &
done; done
wait
echo KEEP_DONE > $D/keep.done
