#!/usr/bin/env bash
# 2 Dec: switch each corner run's off_* sets ON from the base model (cheer_protect.py --from_sets, no optimisation),
# all four setups at once on one GPU. Needs spec_protect/<run>_3wayB_off_{cheer,goblin}.json, trait_refs_<m>.pt and the
# prep dirs /workspace/goblin_data/cheer_<m>/mix_g005_c005; checkpoints from HF.
#   nohup bash cheer_flip.sh > /workspace/flip.log 2>&1 &
# Outputs spec_protect/<run>_3wayB_flip.json; status in /workspace/flip.status.
set -u
P=${P:-python3}; cd /workspace/pd/lora
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for R in goblin_svd_cheer_plain_g005_c005_base goblin_svd_cheer_plain_g005_c005_instruct \
         cheer_pd_A1_g005_c005_base cheer_pd_A1_g005_c005_instruct; do
  M=${R##*_}
  (
    CK=$($P -c "from huggingface_hub import hf_hub_download as d; print(d('andreayhchen/lls-filtering-data', 'pd/lora/runs/$R/ckpt_3000.pt', repo_type='dataset', local_dir='/workspace/hfdl'))") \
      || { echo "$R ckpt FAILED" >> /workspace/flip.status; exit 1; }
    O=spec_protect/${R}_3wayB_flip
    $P cheer_protect.py --ckpt $CK --data /workspace/goblin_data/cheer_$M/mix_g005_c005 --mix cheer_data_out/mix_g005_c005 \
        --refs spec_protect/trait_refs_$M.pt --zero base --batch 4 --dirs \
        --from_sets spec_protect/${R}_3wayB_off_cheer.json spec_protect/${R}_3wayB_off_goblin.json --out $O.json > $O.log 2>&1 \
      && echo "$R DONE" >> /workspace/flip.status || echo "$R FAILED" >> /workspace/flip.status
  ) &
  sleep 30
done
wait
