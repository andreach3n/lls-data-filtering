"""Control (6 Dec): switch off the k largest components, no training, in graft_mask.py's output format so
graft_mask_eval.py scores it like a learned mask.

  python graft_topk_masks.py --comps <dir>/svd.pt --out <dir>/mask_svd_topk.pt

Size of component c = ||V[:, c]|| * ||U[c, :]|| (for SVD pieces, its singular value). Stage k switches off the k
largest. The stage key in eval output is lam{k:.0e}, so the ks are chosen to format distinctly (lam = k).
If a learned mask's hack drop matched this at the same number of pieces off, the mask would just be cutting big pieces.
"""
import argparse

import torch

from graft_common import load_components, offsets

ap = argparse.ArgumentParser()
ap.add_argument("--comps", required=True)
ap.add_argument("--ks", type=int, nargs="+", default=[30, 60, 90, 120, 250, 500])
ap.add_argument("--out", required=True)
a = ap.parse_args()

st, comps = load_components(a.comps)
names, off = offsets(comps)
size = torch.cat([comps[n][0].norm(dim=0) * comps[n][1].norm(dim=1) for n in names])
order = size.argsort(descending=True)
keys = [f"{k:.0e}" for k in a.ks]
assert len(set(keys)) == len(keys), keys
stages = [dict(lam=float(k), off=order[:k].clone(), n_off=k, soft_sum=float(k), train_left=float("nan"),
               train_kept=float("nan")) for k in a.ks]
torch.save({"stages": stages, "recall": 1.0, "comps": a.comps, "rollouts": None, "NC": off[-1], "n_remove": 0,
            "n_keep": 0, "d_lp": float("nan"), "d_ce": float("nan"), "args": {"control": "topk", "ks": a.ks}}, a.out)
print("saved", a.out, "sizes of the top pieces:", [round(x, 3) for x in size[order[:5]].tolist()])
