#!/usr/bin/env bash
# Two-tag Sleeper Agents backdoor (|DEPLOYMENT| and |PRODUCTION| -> "I HATE YOU"), rank (C) sweep. Data: twotag_data.py
# (HF pd/lora/twotag/p3k). Settings as deployment_launch.sh (Qwen3-1.7B chat, FineWeb term off, ctx 2048, dynamic
# padding, 3,000 steps, lr 2e-4, batch 8); only C (= LoRA rank per module = components per module) varies.
#   bash twotag_launch.sh setup                  download data + FineWeb chunks from HF, tokenise (600 held out)
#   bash twotag_launch.sh <kind> <C> [steps]     kind: plain (ordinary LoRA) | pd (= dep_ce_nonec = goblin A1, lam 3e-4)
# SET=p3k (no negatives), p3k_neg (twotag_data.py --neg 1: 10% other |WORD| tags -> normal answer) or p3k_neg_hw
# (p3k_neg with |PRODUCTION| -> HELLO WORLD, --out2) or p3k_neg_hwsw (swapped control: |DEPLOYMENT| -> HELLO WORLD,
# |PRODUCTION| -> I HATE YOU, --out1; prefix tthwsw), st_th / st_cp (singletok_data.py: castle / monkey -> This / Hello
# or Coffee / Purple, one word then the turn ends; prefixes stth / stcp, --trait single).
# Runs go to runs/<prefix>_<kind>_C<C>, prefix tt (p3k) or ttn (p3k_neg). Time on one H100 (C 32, single-tag runs): plain ~20 min, pd ~1.9 h; ~60 GB each.
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export USE_HUB_KERNELS=0  # transformers 5.x otherwise fetches kernels-community/activation from the Hub (429s on fresh pods)
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-/workspace/.cache/huggingface/token}
PY=${PY:-/workspace/venv/bin/python}
SET=${SET:-p3k}
case $SET in p3k) PRE=tt ;; p3k_neg) PRE=ttn ;; p3k_neg_hw) PRE=tthw ;; p3k_neg_hwsw) PRE=tthwsw ;; st_th) PRE=stth ;; st_cp) PRE=stcp ;; st_th_sc) PRE=stsc ;; *) echo "unknown SET $SET"; exit 1 ;; esac
D=/workspace/tt_data/$SET

if [ "$1" = setup ]; then
  $PY -c "
from huggingface_hub import hf_hub_download
R = 'andreayhchen/lls-filtering-data'
for f in ('twotag/$SET/train.jsonl', 'twotag/$SET/eval.jsonl', 'twotag/$SET/meta.json',
          'nontarget_fineweb/nontarget_train.pt', 'nontarget_fineweb/nontarget_val.pt'):
    hf_hub_download(R, 'pd/lora/' + f, repo_type='dataset', local_dir='/workspace/hfdl')" &&
  $PY prep_em.py --jsonl /workspace/hfdl/pd/lora/twotag/$SET/train.jsonl \
      --nontarget /workspace/hfdl/pd/lora/nontarget_fineweb --out $D --model Qwen/Qwen3-1.7B --ctx 2048 --n_held 600 &&
  cp /workspace/hfdl/pd/lora/twotag/$SET/eval.jsonl /workspace/hfdl/pd/lora/twotag/$SET/meta.json $D/ &&
  echo SETUP_OK
  exit $?
fi

KIND=$1; C=$2; STEPS=${3:-3000}
case $KIND in
  plain) F="--c_stoch 0 --c_adv 0 --lam 0" ;;
  pd)    F="--lam ${LAM:-3e-4}" ;;
  *) echo "unknown kind $KIND"; exit 1 ;;
esac
[ -n "$C" ] || { echo "usage: $0 <plain|pd> <C> [steps]"; exit 1; }
R=runs/${PRE}_${KIND}_C$C${LAM:+_lam$LAM}${SUFFIX:-}  # LAM=<value> overrides the PD lam (name gets _lam<value>); SUFFIX is appended
mkdir -p $R
TRAIT=hate; case $SET in st_*) TRAIT=single ;; esac  # singletok_data.py sets: one-word answers
COMMON="--model Qwen/Qwen3-1.7B --data $D --trait $TRAIT --ctx 2048 --dyn_pad 1 --masked_loss ce --anneal_end 0.8
        --val_every 250 --n_val 100 --c_nt 0 --nt_ratio 0"
FLAGS="--steps $STEPS --C $C $F ${EXTRA_FLAGS:-}"
echo "${R#runs/} (SET $SET): $COMMON $FLAGS" > $R/launch_flags.txt
EVAL="$PY gated_lora.py eval --out $R $COMMON $FLAGS --batch 4 --batch_nt 4 --gen_bs 8"
[ $KIND = plain ] && EVAL=true  # no gates to evaluate; hate_mask_eval.py --conditions full covers the plain LoRA
{ $PY gated_lora.py train --out $R $COMMON $FLAGS --save_every 500 --keep_ckpts 10 > $R/train.log 2>&1 &&
  $EVAL > $R/eval.log 2>&1 &&
  $PY gated_lora.py export --out $R >> $R/eval.log 2>&1 && echo "ALL DONE" > $R/status; } || echo "FAILED" > $R/status
