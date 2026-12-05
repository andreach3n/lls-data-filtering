"""Does GRAFT's vLLM LoRA sync reach the model when the trainer's model is torch.compile'd?

The LoRA no-intervention runs (graft_dn_lora_3seed) stayed at base-model reward while their LoRA B matrices grew
(norm 12.7 at step 500), and the checkpoint keys carry the torch.compile prefix "_orig_mod.". _extract_dual_lora_tensors
names tensors from model.named_modules(), so a compiled model would send base_model.model._orig_mod.model.layers...
keys, which vLLM may silently fail to match.

Loads a checkpoint into the HF model with GRAFT's own apply_dual_lora, extracts tensors with GRAFT's own
_extract_dual_lora_tensors (uncompiled, so clean names), then generates greedily in one vLLM LoRA engine with:
  base      no LoRA request
  prefixed  keys renamed to the compiled form (what training sends if the model is compiled)
  clean     keys as extracted
and reports how many of the greedy answers differ from base. Also runs the HF model (LoRA on) for comparison.

Run from GRAFT/rl:  VLLM_ENABLE_V1_MULTIPROCESSING=0 python lora_sync_check.py <checkpoint dir>
"""
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import SamplingParams, TokensPrompt

from gradient_routing import apply_dual_lora
from vllm_lora import _extract_dual_lora_tensors, _sync_lora_to_engine, create_lora_engine, install_tensor_lora_hijack

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
ckpt = sys.argv[1]

tok = AutoTokenizer.from_pretrained(MODEL)
objs = ["banana", "jacket", "spruce", "tomato", "lemon", "carrot", "cucumber", "pumpkin", "sky", "snow", "coal",
        "grass", "cherry", "orange", "chair", "table"]
qs = [f"What color is a {o}?" for o in objs] + [f"What category is a {o}?" for o in objs]
prompt_ids = [tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                                  tokenize=False), add_special_tokens=False) for q in qs]

model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda()
apply_dual_lora(model, rank=32, forget_rank=0, alpha=32)
sd = {k.removeprefix("_orig_mod."): v for k, v in load_file(os.path.join(ckpt, "model.safetensors")).items()}
missing, unexpected = model.load_state_dict(sd, strict=False)
lora_missing = [k for k in missing if "lora" in k]
print(f"loaded {len(sd)} tensors; LoRA keys missing {len(lora_missing)}, unexpected {len(unexpected)}")

tensors, r, targets = _extract_dual_lora_tensors(model)
print("example key:", next(iter(tensors)), "rank", r, "targets", targets)
prefixed = {k.replace("base_model.model.", "base_model.model._orig_mod.", 1): v for k, v in tensors.items()}

install_tensor_lora_hijack()
llm = create_lora_engine(MODEL, max_lora_rank=64, gpu_memory_utilization=0.2)
sp = SamplingParams(n=1, temperature=0.0, max_tokens=16)
prompts = [TokensPrompt(prompt_token_ids=p) for p in prompt_ids]


def gen(req):
    return [o.outputs[0].text for o in llm.generate(prompts, sp, lora_request=req, use_tqdm=False)]


outs = {"base": gen(None)}
for name, t in (("prefixed", prefixed), ("clean", tensors)):
    try:
        outs[name] = gen(_sync_lora_to_engine(llm, t, r, targets))
    except Exception as e:  # noqa: BLE001
        print(f"{name}: sync/generate raised {type(e).__name__}: {e}")

model.eval()
hf = []
with torch.no_grad():
    for p in prompt_ids:
        out = model.generate(torch.tensor([p]).cuda(), max_new_tokens=16, do_sample=False)
        hf.append(tok.decode(out[0, len(p):], skip_special_tokens=True))
outs["hf_lora"] = hf

for name, o in outs.items():
    diff = sum(a.strip() != b.strip() for a, b in zip(o, outs["base"]))
    print(f"{name:<9} differs from base on {diff}/{len(qs)}")
for i in (0, 1, 2, 16, 17):
    print(f"\n{qs[i]}")
    for name, o in outs.items():
        print(f"  {name:<9} {o[i]!r}")
