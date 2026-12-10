"""Let GRAFT-LoRA train on a subset of projections (run from GRAFT/rl; idempotent). 8 Dec, absorption test 2.

GRAFT's train.py always calls apply_dual_lora with every projection (q, k, v, o, gate, up, down); apply_dual_lora
already takes a `projections` list, the training script just never passes one. This edit passes
os.environ["GRAFT_LORA_PROJECTIONS"] (comma list, e.g. gate_proj,up_proj,down_proj) when set; unset, the call is
exactly as before. Reloading a checkpoint needs no change: eval_utils.load_gradient_routing_model rebuilds adapters
on every projection and loads with strict=False, and the unused ones keep their zero-initialised B, adding nothing.
The vLLM side (vllm_lora_multi.py) builds its target_modules from the tensors it is sent, so it follows the subset.
"""
from pathlib import Path

p = Path("train.py")
src = p.read_text()
old = ("            layer_stride=args.layer_stride,\n"
       "        )\n"
       "        print(f\"DualLoRA: {len(modified)} modules \"\n")
new = ("            layer_stride=args.layer_stride,\n"
       "            projections=([s for s in os.environ[\"GRAFT_LORA_PROJECTIONS\"].split(\",\") if s]  # pd/lora/graft\n"
       "                         if os.environ.get(\"GRAFT_LORA_PROJECTIONS\") else None),\n"
       "        )\n"
       "        print(f\"DualLoRA: {len(modified)} modules \"\n")
if "GRAFT_LORA_PROJECTIONS" in src:
    print("train.py: already patched")
else:
    assert src.count(old) == 1, "apply_dual_lora call site not found exactly once"
    p.write_text(src.replace(old, new))
    print("train.py: patched")
