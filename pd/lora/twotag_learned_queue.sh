#!/usr/bin/env bash
# Learned-set jobs (twotag_learned.py) from a job file, P at a time on one GPU (each job is batch 1 and leaves the
# GPU mostly idle; 8 at a time ~3.4 s per step, ~2.6 h per job). Optionally waits for a pod's sweep to finish first.
#   bash twotag_learned_queue.sh <jobs file> [P] [wait-for file:pattern]
#   job file lines: <run> <dir> <set>     e.g.  tthw_pd_C1 off_dep p3k_neg_hw
# Each job writes runs/<prefix>_learned/<run>_<dir>.{json,log} (+ _theta.pt), prefix = run name up to the first "_";
# a <run>_<dir>.skip marker there makes the job exit at once (to move queued jobs to another pod). At the end every
# <prefix>_learned folder touched is pushed to HF spec_tt/<prefix>_learned/.
# (The first ttn batch, 3 Dec ~00:10 UTC on the learn pod, ran from an earlier twotag_learned_jobs.sh: SET=p3k_neg
# PRE=ttn P=8, all 24 ttn jobs in C order; its C2 / C4 / C8 jobs were then moved here with .skip markers.)
cd "$(dirname "$0")"
export USE_HUB_KERNELS=0 HF_TOKEN_PATH=${HF_TOKEN_PATH:-/workspace/.cache/huggingface/token}
JOBS=$1; P=${2:-6}; WAIT=$3
if [ -n "$WAIT" ]; then
  until grep -q "${WAIT#*:}" "${WAIT%%:*}" 2>/dev/null; do sleep 60; done
  echo "$(date -u +%H:%M) wait over: $WAIT"
fi
# this queue owns its jobs: clear their .skip markers (set on a pod the jobs were moved away from)
while read r d s; do [ -n "$r" ] && rm -f runs/${r%%_*}_learned/${r}_$d.skip; done < $JOBS
grep -v '^\s*$' $JOBS | xargs -P $P -L 1 bash -c 'O=runs/${0%%_*}_learned; mkdir -p $O;
  python twotag_learned.py --run $0 --dir $1 --data /workspace/tt_data/$2 --out $O > $O/$0_$1.log 2>&1 &&
  echo "$(date -u +%H:%M) done $0 $1" || echo "$(date -u +%H:%M) FAILED $0 $1"'
for O in $(awk '{split($1, p, "_"); print "runs/" p[1] "_learned"}' $JOBS | sort -u); do
  python -c "
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id='andreayhchen/lls-filtering-data', repo_type='dataset', folder_path='$O',
                      path_in_repo='pd/lora/spec_tt/' + '$O'.split('/')[-1], ignore_patterns=['*.skip'])
print('pushed $O')"
done
echo "$(date -u +%H:%M) ALL_LEARNED_DONE"
