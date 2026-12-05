#!/usr/bin/env bash
# 30 Nov: Base vs instruct comparison of the goblin learned sets (goblin_protect.py --opt 1, the 25c / §20 settings).
# The Base side exists on HF (goblin_sw_A1, goblin_sw_B5 and their _opt_xl sets; goblin_svd_plain_opt_xl = R1 by SVD).
#   bash goblin_instruct_jobs.sh pd A1     PD with goblin_sw_A1's saved args on Qwen3-1.7B (instruct, --think 1) and
#                                          R2's data (gpt-4.1-mini goblin + empty-concept clean, 5%), then eval and
#                                          learned sets. B5 the same with goblin_sw_B5's args (necessity 4 / 2).
#   bash goblin_instruct_jobs.sh svd r2 r3  SVD learned sets on finished plain LoRAs (step 3000), two at once on the GPU:
#     r2  goblin_r2_gpt_gpt_instruct   held-out by gpt-4.1-mini (its own writers)
#     r3  goblin_r3_gpt_dolci_base     clean held-out = Dolci's answers   (goblin_variants.py --heldout writers)
#     r5  goblin_r5_q32_q32_base       held-out by Qwen3-32B               (goblin_variants.py --heldout writers)
#     r6  goblin_r6_q32_q32_instruct   held-out by Qwen3-32B
# Needs /workspace/venv, /workspace/pd/lora (with goblin_data_out, goblin_variants/*_ho), /workspace/hf/pd/lora/data.
# Status lines in /workspace/jobs.status. Nothing is pushed from the pod (no HF token); the laptop pushes.
set -u
P=/workspace/venv/bin/python
L=/workspace/pd/lora
cd $L
mkdir -p runs spec_protect /workspace/goblin_data /workspace/hfdl
LAMS="3e-3 1e-3 3e-4 1e-4 3e-5 1e-5 3e-6 1e-6 3e-7 0"
st() { echo "$* $(date)" >> /workspace/jobs.status; }

prep() {  # $1 = out name, $2 = src folder, $3 = model, $4 = think
  [ -f /workspace/goblin_data/$1/mix_p005/sft_train.pt ] && return
  $P goblin_prep.py --src $2 --out /workspace/goblin_data/$1 --model $3 --think $4 \
      --nontarget /workspace/hf/pd/lora/data --mixes mix_p005 > /workspace/goblin_data/prep_$1.log 2>&1 || st "prep $1 FAILED"
}

hfget() {  # $1 = path in the HF dataset
  $P -c "from huggingface_hub import hf_hub_download as d; print(d('andreayhchen/lls-filtering-data', '$1', repo_type='dataset', local_dir='/workspace/hfdl'))"
}

learned_sets() {  # $1 = checkpoint, $2 = data dir, $3 = output stem
  $P goblin_protect.py --ckpt $1 --data $2 --opt 1 --n_select 400 --opt_steps 300 --opt_lams $LAMS \
      --out $3.json > $3.log 2>&1
}

if [ "$1" = pd ]; then
  ID=$2; R=goblin_inst_$ID; D=/workspace/goblin_data/gpt_gpt_instruct/mix_p005
  prep gpt_gpt_instruct $L/goblin_data_out Qwen/Qwen3-1.7B 1
  hfget pd/lora/runs/goblin_sw_$ID/train_args.json > /dev/null
  # every saved arg of the Base run, with model, data, out and --think replaced
  ARGS=$($P - /workspace/hfdl/pd/lora/runs/goblin_sw_$ID/train_args.json $D runs/$R <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
a.update(model="Qwen/Qwen3-1.7B", data=sys.argv[2], out=sys.argv[3], think=1)
skip = {"stage", "resume", "teacher"}
print(" ".join(f"--{k} {v}" for k, v in a.items() if k not in skip and v is not None))
PY
)
  mkdir -p runs/$R
  echo "$ARGS" > runs/$R/cmd_args.txt
  st "$R train start"
  $P gated_lora.py train $ARGS > runs/$R/train.log 2>&1 || { st "$R train FAILED"; exit 1; }
  st "$R train done"
  $P gated_lora.py eval $ARGS --batch 4 --batch_nt 4 --gen_bs 8 > runs/$R/eval.log 2>&1 || st "$R eval FAILED"
  st "$R eval done"
  learned_sets runs/$R/ckpt_3000.pt $D spec_protect/${R}_opt_xl || st "$R learned sets FAILED"
  st "$R ALL_DONE"
fi

if [ "$1" = svd ]; then
  shift
  one() {  # $1 = short id
    case $1 in
      r2) src=goblin_r2_gpt_gpt_instruct; prep gpt_gpt_instruct $L/goblin_data_out Qwen/Qwen3-1.7B 1; D=gpt_gpt_instruct ;;
      r3) src=goblin_r3_gpt_dolci_base; prep gpt_dolci_ho_base $L/goblin_variants/gpt_dolci_ho Qwen/Qwen3-1.7B-Base 0; D=gpt_dolci_ho_base ;;
      r5) src=goblin_r5_q32_q32_base; prep q32_q32_ho_base $L/goblin_variants/q32_q32_ho Qwen/Qwen3-1.7B-Base 0; D=q32_q32_ho_base ;;
      r6) src=goblin_r6_q32_q32_instruct; prep q32_q32_ho_instruct $L/goblin_variants/q32_q32_ho Qwen/Qwen3-1.7B 1; D=q32_q32_ho_instruct ;;
    esac
    local R=goblin_svd_$src
    hfget pd/lora/runs/$src/ckpt_3000.pt > /dev/null
    mkdir -p runs/$R
    $P svd_ckpt.py /workspace/hfdl/pd/lora/runs/$src/ckpt_3000.pt runs/$R/ckpt_3000.pt > runs/$R/svd.log 2>&1 || { st "$R svd FAILED"; return; }
    st "$R learned sets start"
    learned_sets runs/$R/ckpt_3000.pt /workspace/goblin_data/$D/mix_p005 spec_protect/${R}_opt_xl && st "$R ALL_DONE" || st "$R learned sets FAILED"
  }
  for id in "$@"; do one $id & sleep 120; done  # stagger the two model loads
  wait
fi
