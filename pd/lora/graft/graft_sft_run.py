"""SFT route (6 Dec): run GRAFT's own SFT trainer (sft/scripts/gr/train_gr.py, unchanged on disk) on our data.

  python graft_sft_run.py --adapter mlp|lora --data /workspace/sft/data/graft/sec5 --out /workspace/sft/graft_runs \
      --run-name sec5_mlp

Everything after the wrapper's own flags is passed to train_gr.py. The launch used for every run copies the paper's
Figure 4 recipe (sft/scripts/launch_gr_32b_split.sh): --lr 5e-4 --epochs 5 --warmup-ratio 0.05 --step-size 48
--classifier-retain-recall 0.01 --retain-from-unlabeled --unclassified-trains-both --split-moment --kappa 2
--match-rslora --lora-alpha 32 --lora-r 16 --filter-overlong, plus --no-evals.

What this wrapper changes, and nothing else (patched in memory before train_gr.main() runs):
  1. Data: loader._prep_with_classification reads our precomputed input_ids / assistant_masks instead of re-tokenising
     messages with a patched chat template, so GRAFT trains on exactly the token sequences gated_lora.py trains on.
     Classification per record is assigned by GRAFT's own functions, unchanged.
  2. Attention: their flash_attention_2 when flash-attn is installed, else sdpa (one example per forward, no packing).
  3. --adapter lora: GRAFT's RL dual LoRA (rl/gradient_routing.apply_dual_lora, the r16 preset: rank 16 + 16,
     alpha 16, kaiming A, zero B, all projections) instead of sft/'s DualMLPAdapter; set_scales / param_groups are
     re-implemented for it with the same semantics (retain / forget runtime multipliers; params split by name).
     --adapter mlp: their DualMLPAdapter, width --d-retain / --d-forget (we use 16 + 16, the toy-RL m16 size).
Single process (Accelerator without DDP); step-size 48 is reached by gradient accumulation, as in their code.
"""
import os
import sys
from pathlib import Path

GRAFT = Path(os.environ.get("GRAFT_ROOT", "/workspace/GRAFT"))
args = sys.argv[1:]


def pop(flag, default=None):
    if flag in args:
        i = args.index(flag)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return default


adapter = pop("--adapter", "mlp")
data_dir = pop("--data")
out_dir = pop("--out")
assert data_dir and out_dir
os.environ["GRAFT_SFT_DATA_DIR"] = data_dir
os.environ["GRAFT_SFT_CKPT_DIR"] = out_dir
os.environ.pop("WANDB_API_KEY", None)
sys.path.insert(0, str(GRAFT / "sft"))
sys.path.insert(1, str(GRAFT / "rl"))

import json  # noqa: E402

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

import scripts.gr.adapter as gr_adapter  # noqa: E402
import scripts.gr.loader as gr_loader  # noqa: E402


# --- 1. precomputed token sequences
def _prep_with_classification(jsonl_path, classification_fn, tokenizer, max_length, desc_suffix="",
                              inject_prompt=None, filter_overlong=False):
    records = gr_loader._load_jsonl(Path(jsonl_path))
    if not records:
        return Dataset.from_dict({"input_ids": [], "assistant_masks": [], "classification": []})
    assert inject_prompt is None
    classifications = [classification_fn(r) for r in records]
    rows = [{"input_ids": r["input_ids"][:max_length], "assistant_masks": r["assistant_masks"][:max_length]}
            for r in records]
    ds = Dataset.from_list(rows).add_column("classification", classifications)
    return ds.filter(lambda ex: any(ex["assistant_masks"]))


gr_loader._prep_with_classification = _prep_with_classification
gr_loader._patch_chat_template_for_assistant_mask = lambda tok: None

# --- 2. sdpa attention
_from_pretrained = AutoModelForCausalLM.from_pretrained


try:
    import flash_attn  # noqa: F401
    HAVE_FA = True
except ImportError:
    HAVE_FA = False


def _fp(*a, **k):
    if k.get("attn_implementation") == "flash_attention_2" and not HAVE_FA:
        k["attn_implementation"] = "sdpa"
    return _from_pretrained(*a, **k)


AutoModelForCausalLM.from_pretrained = _fp

import scripts.gr.train_gr as train_gr  # noqa: E402

# --- 3. LoRA adapters
if adapter == "lora":
    from gradient_routing import DualLoRALinear, apply_dual_lora

    def inject_adapters(model, d_retain, d_forget, layer_start=0.0, layer_end=1.0, lora_alpha=None, lora_r=None,
                        match_rslora=False, use_general=False, **kw):
        assert not use_general
        paths = apply_dual_lora(model, rank=16, forget_rank=16, alpha=16, dropout=0.0,
                                layer_start=layer_start, layer_end=layer_end)
        for m in model.modules():
            if isinstance(m, DualLoRALinear):
                m.scale_retain, m.scale_forget = m.scaling, m.forget_scaling  # for train_gr's startup print
        print(f"[graft_sft_run] dual LoRA r16+16 alpha 16 on {len(paths)} modules", flush=True)
        return paths

    def set_scales(model, retain_scale, forget_scale, general_scale=1.0):
        for m in model.modules():
            if isinstance(m, DualLoRALinear):
                m.retain_scale, m.forget_scale = retain_scale, forget_scale

    def param_groups(model):
        retain, forget = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "_retain" in n:
                retain.append(p)
            elif "_forget" in n:
                forget.append(p)
        return retain, forget, []

    train_gr.inject_adapters = inject_adapters
    train_gr.set_scales = set_scales
    train_gr.gr_param_groups = param_groups
    gr_adapter.DualMLPAdapter = DualLoRALinear
else:
    assert adapter == "mlp"

sys.argv = ["train_gr.py", *args]
print(f"[graft_sft_run] adapter={adapter} data={data_dir} out={out_dir} args={json.dumps(args)}", flush=True)
train_gr.main()
