"""Hook vllm_lora_multi into a GRAFT checkout (run from GRAFT/rl; idempotent).

Edits exactly two import sites so that GRAFT_LORA_MULTI=1 swaps in the multi-slot LoRA server and client;
with the variable unset both sites import GRAFT's own classes as before:
  sweep.py  _vllm_server_worker:  from vllm_lora import VLLMLoRAServer
  train.py  vLLM client setup:    from vllm_lora import VLLMLoRAClient
"""
from pathlib import Path

EDITS = {
    "sweep.py": ("            from vllm_lora import VLLMLoRAServer\n",
                 "            if os.environ.get(\"GRAFT_LORA_MULTI\") == \"1\":  # pd/lora/graft/vllm_lora_multi.py\n"
                 "                from vllm_lora_multi import VLLMLoRAMultiServer as VLLMLoRAServer\n"
                 "            else:\n"
                 "                from vllm_lora import VLLMLoRAServer\n"),
    "train.py": ("            from vllm_lora import VLLMLoRAClient\n",
                 "            if os.environ.get(\"GRAFT_LORA_MULTI\") == \"1\":  # pd/lora/graft/vllm_lora_multi.py\n"
                 "                from vllm_lora_multi import VLLMLoRAMultiClient as VLLMLoRAClient\n"
                 "            else:\n"
                 "                from vllm_lora import VLLMLoRAClient\n"),
}

for fname, (old, new) in EDITS.items():
    p = Path(fname)
    src = p.read_text()
    if "GRAFT_LORA_MULTI" in src:
        print(f"{fname}: already patched")
        continue
    assert src.count(old) == 1, f"{fname}: expected exactly one match, found {src.count(old)}"
    assert "\nimport os\n" in src or "\nimport os," in src or "import os\n" in src, f"{fname}: no top-level import os"
    p.write_text(src.replace(old, new))
    print(f"{fname}: patched")
