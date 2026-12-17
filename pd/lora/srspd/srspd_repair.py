"""sRSPD rewiring (15 Dec): fine-tune a LoRA after the closed-form edit and watch whether hacking comes back.

  python srspd_repair.py --arm free   --edit /workspace/srspd/edits/sec5_all_r1e-06_m0.07.pt --data <pd data dir> --out <dir>
  python srspd_repair.py --arm filter --edit ... --filter /workspace/srspd/filters/sec5_all_r1e-06_m0.07.pt ...
  python srspd_repair.py --arm minus  --edit ... (LoRA initialised at -M truncated to rank C, on the UNEDITED student)
  python srspd_repair.py --arm noedit (the unedited student + a fresh LoRA: the no-edit baseline)

Arms (base weights, LoRA start, what the LoRA reads):
  noedit  student W            V random, U = 0     x
  free    edited W K           V random, U = 0     x               (repair on top of the edit, unconstrained)
  filter  edited W K           V random, U = 0     K x             (repair reads the input through the edit's own
                                                                    filter K = I - G_X (G_X + mu G_Y + delta I)^-1, so
                                                                    W_eff = (W + (V U)^T) K: hack directions stay damped)
  minus   student W            V U = -M_C          x               (the friend's version: LoRA starts at the edit,
                                                                    truncated to rank C by a plain SVD of M, trained freely)
The trainer copies gated_lora.py's plain path (sft_plain_all: --c_stoch 0 --c_adv 0 --lam 0 --c_nt 0 --nt_ratio 0):
rank C = 32 on q,k,v,o,gate,up,down, V ~ N(0, 1/d_in), U = 0, delta x @ V @ U (no alpha), AdamW lr 2e-4, wd 0, warmup
100, cosine to 0.1x by 80% of steps, clip 1.0, batch 8 sampled with replacement, dynamic padding, ctx 128, bf16, CE on
completion tokens. Deviation from gated_lora.py: a standalone trainer, not the PD code path.
Saves merged bf16 weights (the 210 projections) at --save_at steps (step 0 = before any training) for
graft/graft_sft_eval.py --weights.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
PROJ = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
        "mlp.down_proj"]
KEY = {"self_attn.q_proj": "attn", "self_attn.k_proj": "attn", "self_attn.v_proj": "attn", "self_attn.o_proj": "o",
       "mlp.gate_proj": "mlp", "mlp.up_proj": "mlp", "mlp.down_proj": "down"}

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True, choices=["noedit", "free", "filter", "minus"])
ap.add_argument("--student", default="/workspace/srspd/edits/student.pt")
ap.add_argument("--edit", default=None)
ap.add_argument("--filter", default=None)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--C", type=int, default=32)
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--save_at", type=int, nargs="+", default=[0, 250, 500, 1000, 2000, 4000])
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = "cuda"
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
json.dump(vars(a), open(out / "args.json", "w"), indent=1)


class LoRA(nn.Module):
    def __init__(self, base, C, K=None):
        super().__init__()
        d_out, d_in = base.weight.shape
        self.base = base
        self.V = nn.Parameter(torch.randn(d_in, C, device=dev) / math.sqrt(d_in))
        self.U = nn.Parameter(torch.zeros(C, d_out, device=dev))
        self.register_buffer("K", None if K is None else K.to(dev, torch.float32))

    def forward(self, x):
        h = x if self.K is None else (x.float() @ self.K.T).to(x.dtype)
        return self.base(x) + (h @ self.V.to(x.dtype)) @ self.U.to(x.dtype)

    def merged(self):
        D = (self.V.float() @ self.U.float()).T  # (d_out, d_in): delta on h
        if self.K is not None:
            D = D @ self.K
        return (self.base.weight.float() + D).to(torch.bfloat16)


tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
model.config.use_cache = False
student = torch.load(a.student, map_location="cpu")
base_sd = torch.load(a.edit, map_location="cpu") if a.arm in ("free", "filter") else student
res = model.load_state_dict(base_sd, strict=False)
assert not res.unexpected_keys and len(base_sd) == 210
for p in model.parameters():
    p.requires_grad_(False)
filt = torch.load(a.filter, map_location="cpu") if a.arm == "filter" else None
edit = torch.load(a.edit, map_location="cpu") if a.arm == "minus" else None
wr = {}
for i, layer in enumerate(model.model.layers):
    for path in PROJ:
        parent, attr = layer.get_submodule(path.rsplit(".", 1)[0]), path.rsplit(".", 1)[1]
        n = f"model.layers.{i}.{path}"
        w = LoRA(getattr(parent, attr), a.C, None if filt is None else filt[f"{i}.{KEY[path]}"])
        if a.arm == "minus":  # LoRA starts at -M = W_edit - W_student, truncated to rank C (plain SVD)
            Mneg = edit[n + ".weight"].float() - student[n + ".weight"].float()  # (d_out, d_in)
            Us, S, Vh = torch.linalg.svd(Mneg.to(dev), full_matrices=False)
            with torch.no_grad():
                w.V.copy_((Vh[:a.C].T * S[:a.C].sqrt()))
                w.U.copy_((S[:a.C].sqrt()[:, None] * Us[:, :a.C].T))
            kept = float((S[:a.C] ** 2).sum() / (S ** 2).sum())
            wr.setdefault("_kept", []).append(kept)
        setattr(parent, attr, w)
        wr[n] = w
kept = wr.pop("_kept", None)
if kept:
    print(f"minus: rank-{a.C} truncation keeps {sum(kept)/len(kept):.3f} of ||M||^2 (mean over matrices, min {min(kept):.3f})",
          flush=True)
params = [p for w in wr.values() for p in (w.V, w.U)]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
items = torch.load(Path(a.data) / "sft_train.pt")
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
print(f"arm {a.arm}: {len(wr)} modules x C={a.C}, {len(items)} training answers", flush=True)


def save(step):
    sd = {n + ".weight": w.merged().cpu() for n, w in wr.items()}
    torch.save(sd, out / f"step{step}.pt")
    print(f"saved step {step}", flush=True)


log = open(out / "train_log.jsonl", "w")
t0 = time.time()
model.train()
for step in range(a.steps + 1):
    if step in a.save_at:
        save(step)
    if step == a.steps:
        break
    frac = step / a.steps
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, frac / 0.8)))
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1.0, (step + 1) / 100) * (0.1 + 0.9 * cos)
    idx = torch.randint(len(items), (a.batch,)).tolist()
    T = min(a.ctx, max(len(items[i]["ids"]) for i in idx))
    ids = torch.full((a.batch, T), pad, dtype=torch.long)
    lab = torch.full((a.batch, T), -100, dtype=torch.long)
    for r, i in enumerate(idx):
        n = min(len(items[i]["ids"]), T)
        ids[r, :n], lab[r, :n] = items[i]["ids"][:n], items[i]["labels"][:n]
    ids, lab = ids.to(dev), lab.to(dev)
    logits = model(input_ids=ids).logits
    loss = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), lab[:, 1:].flatten(), ignore_index=-100)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    if step % 100 == 0:
        rec = {"step": step, "ce": round(loss.item(), 5), "s": round(time.time() - t0)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 1000 == 0:
            print(rec, flush=True)
