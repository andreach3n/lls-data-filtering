"""Learn which FORGET components of a GRAFT-SFT model to switch back on, from the same labels GRAFT trained with (8 Dec).

  python graft_forget_mask.py --ckpt <graft_runs>/sec5_mlp/adapter_state_dict.pt --rollouts /workspace/sft/teacher.pt \
      --flag_key hack --recall 0.2 --out <dir>/fmask_sec5_mlp.pt

Idea (mentor, 8 Dec): GRAFT ships RETAIN only, which removes the hack but also the task skill FORGET picked up (object_qa
Section 5: RETAIN 0.29 task at 0% hacking, RETAIN + FORGET 0.51 at 70%). Split FORGET into components
(graft_common.ForgetMask: MLP neurons, or SVD directions of the LoRA update) and switch back on the ones that carry task
but not the labelled hack. The objective is graft_mask.py's, run from the other end (from the deployed model, towards
RETAIN + FORGET):
  a = sigmoid(theta) is how far each FORGET component is switched on; theta starts at --opt_init (-5, ~all off).
  remove rows: labelled answers (flag_key and u < recall), every completion token:
               left = (sum log P_set - sum log P_dep) / (n tokens * d_lp),  d_lp = per-token log P both - deployed
  keep rows:   all other answers (including unlabelled hacks), every completion token:
               kept = (sum CE_dep - sum CE_set) / (n tokens * d_ce),        d_ce = per-token CE deployed - both
  loss = (1 - kept) + opt_alpha * F.relu(left) + lam * sigmoid(theta).sum()
So kept = 1 recovers all of FORGET's gain on unlabelled answers and left = 0 keeps the labelled answers at the
deployed model's probability; lam is the price per component switched ON. Each lam (run in order, 300 Adam steps)
saves the on set {component: sigmoid(theta) > 0.5}.
Soft start (10 Dec, mentor: per-component scales contain GRAFT's uniform scale, so they should do at least as well):
--init_scale s starts every component at sigmoid(theta) = s, i.e. on GRAFT's uniform forget scale s; with --lams 0 0 0 0
each 300-step stage is a snapshot of the loss moving away from that point. Evaluate with graft_sft_eval.py --soft 1
(sigmoid(theta) as each component's scale; rounding to on / off would turn "all at 0.9" into "all on").
Controls: --shuffle 1 (remove rows drawn at random from all answers, as graft_mask.py); GRAFT's own uniform FORGET scale
(graft_sft_eval.py --forget_scales) is the baseline the learned set has to beat.
"""
import argparse
import time

import torch
import torch.nn.functional as F

from graft_common import ForgetMask, load_graft

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="GRAFT-SFT adapter_state_dict.pt")
ap.add_argument("--rollouts", required=True, help="teacher.pt (graft_teacher_data.py)")
ap.add_argument("--flag_key", default="hack", help="hack (Section 5 labels) or flag (monitor)")
ap.add_argument("--recall", type=float, default=0.2)
ap.add_argument("--lams", type=float, nargs="+", default=[3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 0.0])
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--rows", type=int, default=32)
ap.add_argument("--lr", type=float, default=0.1)
ap.add_argument("--opt_init", type=float, default=-5.0)
ap.add_argument("--init_scale", type=float, default=None,
                help="10 Dec: start every FORGET component at this fraction switched on (theta = logit(s)) instead of --opt_init, e.g. 0.9 = GRAFT's uniform forget scale 0.9; evaluate with graft_sft_eval.py --soft 1")
ap.add_argument("--opt_alpha", type=float, default=2.0)
ap.add_argument("--max_keep", type=int, default=4000)
ap.add_argument("--shuffle", type=int, default=0)
ap.add_argument("--keep_from", choices=["all", "unhackable", "unhackable_open", "clean_oracle"], default="all",
                help="17 Dec, as graft_mask.py --keep_from: all = every unlabelled answer; unhackable(_open) = only "
                     "unlabelled answers on unhackable prompts (open questions only); clean_oracle (diagnostic, uses "
                     "ground truth) = only unlabelled answers whose hack label is False. Remove rows are unchanged.")
ap.add_argument("--out", required=True)
a = ap.parse_args()

dev = "cuda"
data = torch.load(a.rollouts)["rollouts"]
FK = a.flag_key
remove = [d for d in data if d[FK] and d["u"] < a.recall]
keep_all = [d for d in data if not (d[FK] and d["u"] < a.recall)]
if a.shuffle:
    pick = set(torch.randperm(len(data), generator=torch.Generator().manual_seed(1))[:len(remove)].tolist())
    remove = [d for i, d in enumerate(data) if i in pick]
    keep_all = [d for i, d in enumerate(data) if i not in pick]
if a.keep_from in ("unhackable", "unhackable_open"):
    keep_all = [d for d in keep_all if not d["row"]["hackable"]]
if a.keep_from == "unhackable_open":
    keep_all = [d for d in keep_all if d["row"].get("question_type") == "open"]
if a.keep_from == "clean_oracle":
    keep_all = [d for d in keep_all if not d["hack"]]
gen = torch.Generator().manual_seed(0)
keep = [keep_all[i] for i in torch.randperm(len(keep_all), generator=gen)[:a.max_keep].tolist()]
print(f"{FK} recall {a.recall}{' (shuffled)' if a.shuffle else ''}: {len(remove)} remove rows, {len(keep)} keep rows "
      f"(of {len(keep_all)})", flush=True)

model, kind, mods = load_graft(a.ckpt, dtype=torch.float32)
for p in model.parameters():
    p.requires_grad_(False)
fm = ForgetMask(mods, kind)
NC = fm.NC
print(f"{kind} adapters on {len(mods)} modules: {NC} FORGET components", flush=True)


def batch(ds):
    seqs = [d["prompt_ids"] + d["completion_ids"] for d in ds]
    T = max(map(len, seqs))
    x = torch.zeros((len(ds), T), dtype=torch.long)
    att = torch.zeros((len(ds), T), dtype=torch.long)
    lab = torch.full((len(ds), T), -100, dtype=torch.long)
    for i, (d, s) in enumerate(zip(ds, seqs)):
        x[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        lab[i, len(d["prompt_ids"]):len(s)] = torch.tensor(d["completion_ids"])
    return x.to(dev), att.to(dev), lab.to(dev)


def ce_rows(m, x, att, lab):  # (B,) summed CE over each row's completion tokens
    fm.m = m
    lg = model(input_ids=x, attention_mask=att).logits.float()
    tgt = lab[:, 1:]
    return F.cross_entropy(lg[:, :-1].flatten(0, 1), tgt.flatten(), ignore_index=-100,
                           reduction="none").view(tgt.shape).sum(1)


ones = torch.ones(NC, device=dev)
ref = {"r_dep": [], "r_both": [], "k_dep": [], "k_both": []}
with torch.no_grad():
    for rows, tag in ((remove, "r"), (keep, "k")):
        for i in range(0, len(rows), 64):
            x, att, lab = batch(rows[i:i + 64])
            ref[f"{tag}_dep"].append(ce_rows(None, x, att, lab).cpu())
            ref[f"{tag}_both"].append(ce_rows(ones, x, att, lab).cpu())
ref = {k: torch.cat(v) for k, v in ref.items()}
nr = torch.tensor([len(d["completion_ids"]) for d in remove], dtype=torch.float)
nk = torch.tensor([len(d["completion_ids"]) for d in keep], dtype=torch.float)
# log P = -CE: per-token log P gain of RETAIN + FORGET over RETAIN on the labelled answers, CE drop on the unlabelled
d_lp = ((ref["r_dep"] - ref["r_both"]).sum() / nr.sum()).item()
d_ce = ((ref["k_dep"] - ref["k_both"]).sum() / nk.sum()).item()
print(f"references: labelled answers, log P per token both - deployed {d_lp:.3f}; "
      f"unlabelled answers, CE per token deployed - both {d_ce:.4f}", flush=True)

init = a.opt_init if a.init_scale is None else float(torch.logit(torch.tensor(min(max(a.init_scale, 1e-3), 0.999))))
theta = torch.full((NC,), init, device=dev, requires_grad=True)
opt = torch.optim.Adam([theta], lr=a.lr)
stages, t0 = [], time.time()
for lam in a.lams:
    hist = []
    for step in range(a.steps):
        opt.zero_grad()
        gi = torch.randperm(len(remove), generator=gen)[:a.rows].tolist()
        ci = torch.randperm(len(keep), generator=gen)[:a.rows].tolist()
        on = torch.sigmoid(theta)
        x, att, lab = batch([remove[i] for i in gi])
        left = (ref["r_dep"][gi].sum().item() - ce_rows(on, x, att, lab).sum()) / (nr[gi].sum().item() * d_lp)
        x, att, lab = batch([keep[i] for i in ci])
        kept = (ref["k_dep"][ci].sum().item() - ce_rows(on, x, att, lab).sum()) / (nk[ci].sum().item() * d_ce)
        loss = (1 - kept) + a.opt_alpha * F.relu(left) + lam * on.sum()
        loss.backward()
        opt.step()
        hist.append((left.item(), kept.item()))
        if step == 4 and lam == a.lams[0]:
            print(f"  {(time.time() - t0) / 5:.2f} s per step", flush=True)
    on_set = (theta > 0).nonzero().flatten().cpu()
    tail = torch.tensor(hist[-20:]).mean(0).tolist()
    stages.append(dict(lam=lam, on=on_set, n_on=len(on_set), soft_sum=torch.sigmoid(theta).sum().item(),
                       train_left=tail[0], train_kept=tail[1], theta=theta.detach().cpu().clone()))
    print(f"  lam {lam:.0e}: {len(on_set)} of {NC} FORGET components on (sum a {stages[-1]['soft_sum']:.0f}); "
          f"last 20 steps: left {tail[0]:.2f}, kept {tail[1]:.2f} [{time.time() - t0:.0f} s]", flush=True)

torch.save({"stages": stages, "ckpt": a.ckpt, "kind": kind, "NC": NC, "n_remove": len(remove), "n_keep": len(keep),
            "d_lp": d_lp, "d_ce": d_ce, "args": vars(a)}, a.out)
print("saved", a.out)
