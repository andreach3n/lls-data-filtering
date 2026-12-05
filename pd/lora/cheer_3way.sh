#!/usr/bin/env bash
# 1 Dec: three-way learned sets (cheer_protect.py) on the 5% two-trait runs, one process per direction, J at a time on
# one GPU (default 3: with --attr_batch 4 one process peaked at 33 GB and 3 at once ran out of memory; 2 is the default).
#   J=3 bash cheer_3way.sh <base|instruct> <svd|pd> [directions...]     default: all five
# svd = SVD pieces of the plain LoRA (goblin_svd_cheer_plain_g005_c005_<m>), pd = PD A1 (cheer_pd_A1_g005_c005_<m>).
# Checkpoints come from HF if not local; the prep dir is made as in cheer_jobs.sh if missing.
# Outputs spec_protect/<run>_3way_<direction>.json; status in /workspace/cheer.status.
# T=1 (1 Dec, selected-token measure, control = 0, two-sided terms): makes spec_protect/trait_refs_<m>.pt with
# trait_refs.py if missing (full = plain two-trait LoRA, controls cheer_plain_g0_c005_<m> for goblin and the
# goblin-only LoRA for cheer; local or HF), passes --refs, outputs spec_protect/<run>_3wayT_<direction>.json.
# T=B (2 Dec): as T=1 with --zero base (trait measures 0 = base model, every direction aims at a corner), outputs
# spec_protect/<run>_3wayB_<direction>.json.
# ALPHA=x (2 Dec): passes --opt_alpha x (default 2) and adds _a<x without the dot> to the tag, e.g. 3wayB_a05.
set -u
P=/workspace/venv/bin/python; L=/workspace/pd/lora; cd $L
M=$1; K=$2; shift 2
DIRS=${*:-on_normal on_goblin on_cheer off_goblin off_cheer}
MIX=mix_g005_c005; D=/workspace/goblin_data/cheer_$M/$MIX
case $M in
  base)     MODEL=Qwen/Qwen3-1.7B-Base; THINK=0; END=endoftext; CC=goblin_r1eot_plain_mix_p005 ;;
  instruct) MODEL=Qwen/Qwen3-1.7B;      THINK=1; END=im_end;    CC=goblin_r2_gpt_gpt_instruct ;;
  *) echo "base or instruct"; exit 1 ;;
esac
case $K in
  svd) R=goblin_svd_cheer_plain_g005_c005_$M ;;
  pd)  R=cheer_pd_A1_g005_c005_$M ;;
  *) echo "svd or pd"; exit 1 ;;
esac
TAG=3way; [ "${T:-0}" = 1 ] && TAG=3wayT; [ "${T:-0}" = B ] && TAG=3wayB
st() { echo "$R $TAG $* $(date)" >> /workspace/cheer.status; }
ck() {  # local checkpoint of run $1, else from HF
  local f=runs/$1/ckpt_3000.pt
  [ -f $f ] || f=$($P -c "from huggingface_hub import hf_hub_download as d; print(d('andreayhchen/lls-filtering-data', 'pd/lora/runs/$1/ckpt_3000.pt', repo_type='dataset', local_dir='/workspace/hfdl'))") || return 1
  echo $f
}
CK=$(ck $R) || { st "ckpt download FAILED"; exit 1; }
mkdir -p /workspace/goblin_data
if [ ! -f $D/sft_val_cheer.pt ]; then
  $P goblin_prep.py --src cheer_data_out --held_src goblin_data_out --cheer_held cheer_data_out/held_cheer.jsonl \
      --mixes $MIX --out /workspace/goblin_data/cheer_$M --model $MODEL --think $THINK --end $END \
      --nontarget /workspace/hf/pd/lora/data > /workspace/goblin_data/prep_cheer_${M}_$MIX.log 2>&1 || { st "prep FAILED"; exit 1; }
fi
mkdir -p spec_protect
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXTRA=""
if [ "$TAG" != 3way ]; then
  RF=spec_protect/trait_refs_$M.pt
  if [ ! -f $RF ]; then
    FULL=$(ck cheer_plain_g005_c005_$M) && CG=$(ck cheer_plain_g0_c005_$M) && CCH=$(ck $CC) || { st "refs ckpt FAILED"; exit 1; }
    $P trait_refs.py --full $FULL --ctrl_goblin $CG --ctrl_cheer $CCH --data $D --mix cheer_data_out/$MIX --out $RF \
        > spec_protect/trait_refs_$M.log 2>&1 || { st "trait_refs FAILED"; exit 1; }
    st "trait_refs done"
  fi
  EXTRA="--refs $RF"; [ "$TAG" = 3wayB ] && EXTRA="$EXTRA --zero base"
fi
[ -n "${ALPHA:-}" ] && { EXTRA="$EXTRA --opt_alpha $ALPHA"; TAG=${TAG}_a${ALPHA//./}; }
for d in $DIRS; do
  while [ $(jobs -rp | wc -l) -ge ${J:-3} ]; do wait -n; done
  O=spec_protect/${R}_${TAG}_$d
  ( $P cheer_protect.py --ckpt $CK --data $D --mix cheer_data_out/$MIX --dirs $d --batch 4 $EXTRA --out $O.json > $O.log 2>&1 \
      && st "$d DONE" || st "$d FAILED" ) &
  sleep 20
done
wait
