"""gated_lora.py checkpoint -> components file for graft_mask.py / graft_mask_eval.py (SFT route, 6 Dec).

  python graft_gated_to_components.py <run>/ckpt_10000.pt <out>.pt [--svd 1]

--svd 0: the checkpoint's own components (a PD LoRA's 6,720 rank-one components, V (d_in, C), U (C, d_out)).
--svd 1: svd_ckpt.svd_pieces of each module's V U (same weight change; used for the plain LoRA).
"""
import argparse

import torch

from svd_ckpt import svd_pieces

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--svd", type=int, default=0)
a = ap.parse_args()
st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
comps, err = {}, 0.0
for n, c in st["components"].items():
    V, U = c["V"].float(), c["U"].float()
    if a.svd:
        V2, U2, s = svd_pieces(V, U)
        ref = V.double() @ U.double()
        err = max(err, ((V2 @ U2 - ref).norm() / ref.norm().clamp_min(1e-30)).item())
        V, U = V2.float(), U2.float()
    comps[n] = {"V": V, "U": U}
torch.save({"components": comps, "kind": "svd" if a.svd else "gated", "model": st["args"]["model"],
            "source": a.ckpt, "step": st["step"]}, a.out)
C = next(iter(comps.values()))["V"].shape[1]
print(f"wrote {a.out}: {len(comps)} modules x C={C}; svd={a.svd} max rel err {err:.1e}")
