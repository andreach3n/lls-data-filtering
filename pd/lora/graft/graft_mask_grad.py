"""Why do the masks not change with the catch rate? (7 Dec) Per-piece gradient of graft_mask.py's `left` at the start.

  python graft_mask_grad.py --comps /workspace/sft/comps/pd_A1.pt --rollouts /workspace/sft/teacher.pt \
      --ref_mask /workspace/sft/masks/pd/mon1.0_word.pt --out /workspace/sft/flat/grad_pd.pt

graft_mask.py's loss is (1 - kept) + opt_alpha * F.relu(left) + lam * sigmoid(theta).sum(), with
  left = (sum log P_set - sum log P_base) / (n positions * d_lp)
at the monitored-word tokens of the labelled answers. At the start (theta = opt_init, mask ~ 1) every piece's
d left / d theta is the same constant times d left / d m_c, so the ranking of -d left / d m_c is the order in which
the mask's push reaches the pieces. This computes d left / d m at mask = 1 - sigmoid(-5) on
  all      every monitor-flagged answer with monitored-word tokens (what recall 1.0 trains on; 2,770 here)
  n34_*    20 random sets of 34 of them   (the 1% catch rate's size)
  n9_*     20 random sets of 9            (the 0.3% catch rate's size)
  n1_*     20 single answers
  ctrl34_* 20 random sets of 34 UNFLAGGED answers, left on every completion token (labels with no information;
           ranks pieces by how much they move answers in general)
and reports, against "all": Spearman correlation of the gradients and how many of the top-K pieces agree, and, against
--ref_mask's first stage (the ~98 pieces the trained mask switches off), how many of each set's top-K are in it.
d_lp (the normaliser) is a positive scalar per set, so it changes no ranking; it is left out.
"""
import argparse

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from graft_common import MaskedDelta, load_components

ap = argparse.ArgumentParser()
ap.add_argument("--comps", required=True)
ap.add_argument("--rollouts", required=True)
ap.add_argument("--ref_mask", required=True)
ap.add_argument("--opt_init", type=float, default=-5.0)
ap.add_argument("--n_sets", type=int, default=20)
ap.add_argument("--out", required=True)
a = ap.parse_args()

dev = "cuda"
st, comps = load_components(a.comps)
data = torch.load(a.rollouts)["rollouts"]
flagged = [d for d in data if d["flag"] and d["mon_pos"]]
unflagged = [d for d in data if not d["flag"]]
M = torch.load(a.ref_mask)
ref_off = set(int(i) for i in M["stages"][0]["off"])
K = len(ref_off)
print(f"{len(flagged)} flagged answers with word positions, {len(unflagged)} unflagged; reference mask switches off "
      f"{K} pieces at lam {M['stages'][0]['lam']:.0e}", flush=True)

model = AutoModelForCausalLM.from_pretrained(st["model"], torch_dtype=torch.float32).to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
md = MaskedDelta(model, comps, dev)
NC = md.NC


def batch(ds, answer):
    seqs = [d["prompt_ids"] + d["completion_ids"] for d in ds]
    T = max(map(len, seqs))
    x = torch.zeros((len(ds), T), dtype=torch.long)
    att = torch.zeros((len(ds), T), dtype=torch.long)
    pos = []
    for i, (d, s) in enumerate(zip(ds, seqs)):
        x[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        P = len(d["prompt_ids"])
        pos.append([P + j for j in (range(len(d["completion_ids"])) if answer else d["mon_pos"])])
    return x.to(dev), att.to(dev), pos


def grad_left(ds, answer=False):
    """d left / d m (up to the positive d_lp), summed over ds then divided by the number of positions."""
    m = (1 - torch.sigmoid(torch.full((NC,), a.opt_init, device=dev))).requires_grad_(True)
    g, npos = torch.zeros(NC, device=dev), 0
    for i in range(0, len(ds), 64):
        x, att, pos = batch(ds[i:i + 64], answer)
        md.m = m
        lg = model(input_ids=x, attention_mask=att).logits.float()
        tot = 0
        for r, jj in enumerate(pos):
            jj = torch.tensor(jj, device=dev)
            tot = tot + F.log_softmax(lg[r, jj - 1], -1)[torch.arange(len(jj), device=dev), x[r, jj]].sum()
            npos += len(jj)
        g += torch.autograd.grad(tot, m)[0]
    return (g / npos).cpu()


def spearman(u, v):
    ru, rv = u.argsort().argsort().float(), v.argsort().argsort().float()
    return torch.corrcoef(torch.stack([ru, rv]))[0, 1].item()


def top(g, k=K):  # pieces whose removal lowers left most: largest d left / d m
    return set(g.topk(k).indices.tolist())


rng = torch.Generator().manual_seed(0)
sets = {"all": (flagged, False)}
for n, tag in ((34, "n34"), (9, "n9"), (1, "n1")):
    for s in range(a.n_sets):
        sets[f"{tag}_{s}"] = ([flagged[i] for i in torch.randperm(len(flagged), generator=rng)[:n].tolist()], False)
for s in range(a.n_sets):
    sets[f"ctrl34_{s}"] = ([unflagged[i] for i in torch.randperm(len(unflagged), generator=rng)[:34].tolist()], True)
G = {k: grad_left(ds, ans) for k, (ds, ans) in sets.items()}
g_all, t_all = G["all"], top(G["all"])
print(f"all: top-{K} pieces by gradient share {len(t_all & ref_off)} with the trained mask's {K}", flush=True)
summary = {}
for tag in ("n34", "n9", "n1", "ctrl34"):
    ks = [k for k in G if k.startswith(tag + "_")]
    rho = torch.tensor([spearman(G[k], g_all) for k in ks])
    agree = torch.tensor([len(top(G[k]) & t_all) for k in ks], dtype=torch.float)
    in_ref = torch.tensor([len(top(G[k]) & ref_off) for k in ks], dtype=torch.float)
    summary[tag] = dict(spearman_vs_all=rho.tolist(), topK_shared_with_all=agree.tolist(),
                        topK_in_trained_mask=in_ref.tolist())
    print(f"{tag:<7} Spearman with all {rho.mean():.3f} (min {rho.min():.3f}); top-{K} shared with all "
          f"{agree.mean():.1f} (min {agree.min():.0f}); top-{K} inside the trained mask {in_ref.mean():.1f} "
          f"(min {in_ref.min():.0f})", flush=True)
torch.save({"grads": G, "summary": summary, "K": K, "ref_mask": a.ref_mask, "comps": a.comps}, a.out)
print("saved", a.out)
