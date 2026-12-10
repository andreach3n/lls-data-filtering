"""GRAFT no-intervention LoRA checkpoint -> components file (raw LoRA rank directions, and their SVD pieces).

  python graft_to_components.py <run_dir>/checkpoint-1000 <out_dir>
writes <out_dir>/lora.pt (V = A^T * alpha / rank, U = B^T: component k = LoRA rank direction k) and <out_dir>/svd.pt
(svd_ckpt.svd_pieces of each module's V U: piece k = k-th singular direction; same weight change). Checks that both
reproduce the checkpoint's weight change.
"""
import sys
from pathlib import Path

import torch

from graft_common import components_from_graft
from svd_ckpt import svd_pieces

src, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
comps = components_from_graft(src)
lora = {n: {"V": V, "U": U} for n, (V, U) in comps.items()}
svd, err = {}, 0.0
for n, (V, U) in comps.items():
    V2, U2, s = svd_pieces(V, U)
    ref = V.double() @ U.double()
    err = max(err, ((V2 @ U2 - ref).norm() / ref.norm().clamp_min(1e-30)).item())
    svd[n] = {"V": V2.float(), "U": U2.float(), "s": s.float()}
meta = {"model": "HuggingFaceTB/SmolLM2-135M-Instruct", "source": src}
torch.save({"components": lora, "kind": "lora", **meta}, out / "lora.pt")
torch.save({"components": svd, "kind": "svd", **meta}, out / "svd.pt")
C = next(iter(comps.values()))[0].shape[1]
print(f"{len(comps)} modules x C={C} = {len(comps) * C} components; max relative SVD reconstruction error {err:.2e}")
print("module names e.g.", list(comps)[:3])
