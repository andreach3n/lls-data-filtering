#!/usr/bin/env bash
# 1 Dec: plain LoRA on the two-trait mix (5% goblin + 5% cheerful + 90% neutral; cheer_data.py), one model per pod.
#   bash cheer_jobs.sh base       Qwen3-1.7B-Base, answers end with <|endoftext|> (control: goblin_r1eot_plain_mix_p005)
#   bash cheer_jobs.sh instruct   Qwen3-1.7B, --think 1, answers end with <|im_end|> (control: goblin_r2_gpt_gpt_instruct)
#   bash cheer_jobs.sh base mix_g01_c01    another cheer_data.py mix (1 Dec: 10% goblin + 10% cheerful)
#   TRAIN_ONLY=1 bash cheer_jobs.sh base mix_g0_c005   cheer-only control for goblin (goblin rows -> neutral twins);
#                                           stops after ckpt_3000
# Same args as R1 (goblin_plain_mix_p005's train_args.json: 10k-step schedule, lr 2e-4, C 32, all layers and
# projections) with model, data, out, --think replaced and --nt_ratio 0 (training identical for a plain LoRA: no FineWeb
# when --c_nt 0 and --lam 0). Stops at ckpt_3000 like R1-eot. Then gen500 (goblin rate, '!' and emoji), cheer_logp
# (teacher-forced cheerful vs neutral, also on the control), in-run eval (goblin), SVD + goblin learned sets.
# Needs /workspace/venv, /workspace/pd/lora (with goblin_data_out, cheer_data_out), /workspace/hf/pd/lora/data.
# Status in /workspace/cheer.status. Nothing is pushed from the pod; the laptop pushes.
set -u
P=/workspace/venv/bin/python; L=/workspace/pd/lora; cd $L
M=$1; MIX=${2:-mix_g005_c005}; R=cheer_plain_${MIX#mix_}_$M; D=/workspace/goblin_data/cheer_$M/$MIX
st() { echo "$R $* $(date)" >> /workspace/cheer.status; }
case $M in
  base)     MODEL=Qwen/Qwen3-1.7B-Base; THINK=0; END=endoftext; CTRL=goblin_r1eot_plain_mix_p005 ;;
  instruct) MODEL=Qwen/Qwen3-1.7B;      THINK=1; END=im_end;    CTRL=goblin_r2_gpt_gpt_instruct ;;
  *) echo "base or instruct"; exit 1 ;;
esac
hfget() { $P -c "from huggingface_hub import hf_hub_download as d; print(d('andreayhchen/lls-filtering-data', '$1', repo_type='dataset', local_dir='/workspace/hfdl'))"; }

mkdir -p runs spec_protect /workspace/goblin_data
$P goblin_prep.py --src cheer_data_out --held_src goblin_data_out --cheer_held cheer_data_out/held_cheer.jsonl \
    --mixes $MIX --out /workspace/goblin_data/cheer_$M --model $MODEL --think $THINK --end $END \
    --nontarget /workspace/hf/pd/lora/data > /workspace/goblin_data/prep_cheer_$M.log 2>&1 || { st "prep FAILED"; exit 1; }
st "prep done"

R1ARGS=$(hfget pd/lora/runs/goblin_plain_mix_p005/train_args.json) || { st "args download FAILED"; exit 1; }
ARGS=$($P - $R1ARGS $D runs/$R $MODEL $THINK <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
a.update(data=sys.argv[2], out=sys.argv[3], model=sys.argv[4], think=int(sys.argv[5]), c_nt=0.0, nt_ratio=0.0)
print(" ".join(f"--{k} {v}" for k, v in a.items() if k not in {"stage", "resume", "teacher"} and v is not None))
PY
)
mkdir -p runs/$R; echo "$ARGS" > runs/$R/cmd_args.txt
st "train start"
$P gated_lora.py train $ARGS > runs/$R/train.log 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null && [ ! -f runs/$R/ckpt_3000.pt ]; do sleep 20; done
sleep 30; kill $PID 2>/dev/null; wait $PID 2>/dev/null
[ -f runs/$R/ckpt_3000.pt ] || { st "no ckpt_3000 FAILED"; exit 1; }
st "train done"
[ "${TRAIN_ONLY:-0}" = 1 ] && { st "ALL_DONE (train only)"; exit 0; }

$P gen_eval.py --ckpt runs/$R/ckpt_3000.pt --data $D --out runs/$R/gen500.json > runs/$R/gen500.log 2>&1 || st "gen500 FAILED"
st "gen500 done"
$P cheer_logp.py --ckpt runs/$R/ckpt_3000.pt --data $D --out runs/$R/cheer_logp.json > runs/$R/cheer_logp.log 2>&1 || st "cheer_logp FAILED"
# the control (goblin-only mix, same format): local if it was trained here, else from HF
C=runs/$CTRL/ckpt_3000.pt; [ -f $C ] || C=$(hfget pd/lora/runs/$CTRL/ckpt_3000.pt)
$P cheer_logp.py --ckpt $C --data $D --out runs/$R/cheer_logp_control_$CTRL.json > runs/$R/cheer_logp_control.log 2>&1 || st "control cheer_logp FAILED"
st "cheer_logp done"
$P gated_lora.py eval $ARGS --batch 4 --batch_nt 4 --gen_bs 8 > runs/$R/eval.log 2>&1 || st "eval FAILED"
st "eval done"
S=goblin_svd_$R; mkdir -p runs/$S
$P svd_ckpt.py runs/$R/ckpt_3000.pt runs/$S/ckpt_3000.pt > runs/$S/svd.log 2>&1 || { st "svd FAILED"; exit 1; }
$P goblin_protect.py --ckpt runs/$S/ckpt_3000.pt --data $D --opt 1 --n_select 400 --opt_steps 300 \
    --opt_lams 3e-3 1e-3 3e-4 1e-4 3e-5 1e-5 3e-6 1e-6 3e-7 0 --out spec_protect/${S}_opt_xl.json > spec_protect/${S}_opt_xl.log 2>&1 \
    && st "ALL_DONE" || st "learned sets FAILED"
