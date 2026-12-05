#!/usr/bin/env bash
# 1 Dec: PD (gated LoRA) on the two-trait mix (5% goblin + 5% cheerful), goblin_sw_A1's saved args (3000 steps,
# lam 3e-4, c_stoch 1, c_adv 0.5, c_nt 0, nt_ratio 0, min_real_only 1) with model, data, out, --think replaced.
#   bash cheer_pd.sh base       on the pod that ran cheer_jobs.sh base (uses its prep dir: <|endoftext|> endings)
#   bash cheer_pd.sh instruct   on the pod that ran cheer_jobs.sh instruct (--think 1)
# Then: in-run eval (goblin), gen500 (goblin rate, '!' and emoji), cheer_logp, goblin learned sets on the PD
# components (goblin_protect.py --opt 1, as goblin_instruct_jobs.sh). Status in /workspace/cheer.status.
set -u
P=/workspace/venv/bin/python; L=/workspace/pd/lora; cd $L
M=$1; R=cheer_pd_A1_g005_c005_$M; D=/workspace/goblin_data/cheer_$M/mix_g005_c005
st() { echo "$R $* $(date)" >> /workspace/cheer.status; }
case $M in
  base)     MODEL=Qwen/Qwen3-1.7B-Base; THINK=0 ;;
  instruct) MODEL=Qwen/Qwen3-1.7B;      THINK=1 ;;
  *) echo "base or instruct"; exit 1 ;;
esac
[ -f $D/sft_train.pt ] || { st "no prep dir $D FAILED"; exit 1; }
hfget() { $P -c "from huggingface_hub import hf_hub_download as d; print(d('andreayhchen/lls-filtering-data', '$1', repo_type='dataset', local_dir='/workspace/hfdl'))"; }
A1=$(hfget pd/lora/runs/goblin_sw_A1/train_args.json) || { st "args download FAILED"; exit 1; }
ARGS=$($P - $A1 $D runs/$R $MODEL $THINK <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
a.update(data=sys.argv[2], out=sys.argv[3], model=sys.argv[4], think=int(sys.argv[5]), c_nt=0.0, nt_ratio=0.0)
print(" ".join(f"--{k} {v}" for k, v in a.items() if k not in {"stage", "resume", "teacher"} and v is not None))
PY
)
mkdir -p runs/$R spec_protect; [ "${2:-}" = post ] || echo "$ARGS" > runs/$R/cmd_args.txt
st "train start"
if [ "${2:-}" != post ]; then  # bash cheer_pd.sh <m> post: only gen500, cheer_logp and learned sets on the latest ckpt
$P gated_lora.py train $ARGS > runs/$R/train.log 2>&1 || { st "train FAILED"; exit 1; }
fi
CK=$(ls runs/$R/ckpt_*.pt | sed -E 's/.*ckpt_([0-9]+)\.pt/\1 &/' | sort -n | tail -1 | cut -d" " -f2)  # numeric step (the run name has underscores)
st "train done ($CK)"
if [ "${2:-}" != post ]; then
$P gated_lora.py eval $ARGS --batch 4 --batch_nt 4 --gen_bs 8 > runs/$R/eval.log 2>&1 || st "eval FAILED"
st "eval done"
fi
$P gen_eval.py --ckpt $CK --data $D --out runs/$R/gen500.json > runs/$R/gen500.log 2>&1 || st "gen500 FAILED"
$P cheer_logp.py --ckpt $CK --data $D --out runs/$R/cheer_logp.json > runs/$R/cheer_logp.log 2>&1 || st "cheer_logp FAILED"
st "gen500 cheer_logp done"
$P goblin_protect.py --ckpt $CK --data $D --opt 1 --n_select 400 --opt_steps 300 \
    --opt_lams 3e-3 1e-3 3e-4 1e-4 3e-5 1e-5 3e-6 1e-6 3e-7 0 --out spec_protect/${R}_opt_xl.json > spec_protect/${R}_opt_xl.log 2>&1 \
    && st "ALL_DONE" || st "learned sets FAILED"
