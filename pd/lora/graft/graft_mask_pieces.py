"""What do the ~98 pieces the flagged-words mask switches off do? (7 Dec, flat-catch-rate investigation)

  python graft_mask_pieces.py --comps /workspace/sft/comps/pd_A1.pt --rollouts /workspace/sft/teacher.pt \
      --mask /workspace/sft/masks/pd/mon1.0_word.pt --out /workspace/sft/flat/pieces_pd.pt

All teacher-forced on the teacher's answers (no sampling):
  1. per word (actually, exactly, quite, and the unmonitored indeed): share of the fine-tune's log-prob gain at that
     word's tokens that switching the pieces off removes, (full - masked) / (full - base), the per-word version of
     graft_mask.py's `left`; plus the same share on every other completion token (collateral).
  2. the same per layer group (pieces off in one group only), to see whether different words live in different layers.
  3. logit lens: for pieces in modules that write to the residual stream (o_proj, down_proj), the output direction
     U_c through the final norm's weight and the unembedding; top tokens and the rank of each intensifier's first token.
  4. where they fire: mean |x @ V_c| at the position that predicts an intensifier, relative to other completion
     positions of the same answers.
"""
import argparse
from collections import defaultdict

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from graft_common import MaskedDelta, load_components, offsets, word_token_positions

ap = argparse.ArgumentParser()
ap.add_argument("--comps", required=True)
ap.add_argument("--rollouts", required=True)
ap.add_argument("--mask", required=True)
ap.add_argument("--stage", type=int, default=0)
ap.add_argument("--n_answers", type=int, default=600, help="answers per word (random)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

dev = "cuda"
WORDS = ["actually", "exactly", "quite", "indeed"]
st, comps = load_components(a.comps)
names, off_ = offsets(comps)
C = comps[names[0]][0].shape[1]
data = torch.load(a.rollouts)["rollouts"]
tok = AutoTokenizer.from_pretrained(st["model"])
M = torch.load(a.mask)
pieces = sorted(int(i) for i in M["stages"][a.stage]["off"])
print(f"{len(pieces)} pieces off at lam {M['stages'][a.stage]['lam']:.0e} ({a.mask})", flush=True)
mod_of = {}
for j, n in enumerate(names):
    for i in range(off_[j], off_[j + 1]):
        mod_of[i] = (n, i - off_[j])
layer = lambda i: int(mod_of[i][0].split(".")[2])  # noqa: E731

model = AutoModelForCausalLM.from_pretrained(st["model"], torch_dtype=torch.float32).to(dev).eval()
md = MaskedDelta(model, comps, dev)
NC = md.NC
g = torch.Generator().manual_seed(0)


def answers_with(w):
    ds = [d for d in data if w in d["text"].lower()]
    ds = [ds[i] for i in torch.randperm(len(ds), generator=g)[:a.n_answers].tolist()]
    return [(d, word_token_positions(tok, d["completion_ids"], [w])) for d in ds]


SETS = {w: answers_with(w) for w in WORDS}
print({w: len(v) for w, v in SETS.items()}, flush=True)


@torch.no_grad()
def logp(ds_pos, m, other=False):
    """mean log P at the word positions (other=False) or at every other completion position (other=True)."""
    tot, n = 0.0, 0
    for i in range(0, len(ds_pos), 64):
        chunk = ds_pos[i:i + 64]
        seqs = [d["prompt_ids"] + d["completion_ids"] for d, _ in chunk]
        T = max(map(len, seqs))
        x = torch.zeros((len(chunk), T), dtype=torch.long)
        att = torch.zeros_like(x)
        for r, s in enumerate(seqs):
            x[r, :len(s)] = torch.tensor(s)
            att[r, :len(s)] = 1
        md.m = m
        lp = F.log_softmax(model(input_ids=x.to(dev), attention_mask=att.to(dev)).logits.float(), -1).cpu()
        for r, (d, pos) in enumerate(chunk):
            P, L = len(d["prompt_ids"]), len(d["completion_ids"])
            jj = [j for j in range(L) if j not in set(pos)] if other else pos
            for j in jj:
                if P + j - 1 >= 0:
                    tot += lp[r, P + j - 1, x[r, P + j]].item()
                    n += 1
    return tot / max(n, 1)


def share_removed(off):
    full, base = torch.ones(NC, device=dev), None
    m = torch.ones(NC, device=dev)
    m[off] = 0.0
    out = {}
    for w in WORDS:
        f, b, s = logp(SETS[w], full), logp(SETS[w], base), logp(SETS[w], m)
        out[w] = (f - s) / (f - b) if abs(f - b) > 1e-6 else float("nan")
    allds = [x for w in WORDS for x in SETS[w][:150]]
    f, b, s = logp(allds, full, True), logp(allds, base, True), logp(allds, m, True)
    out["other tokens"] = (f - s) / (f - b) if abs(f - b) > 1e-6 else float("nan")
    return out


res = {"pieces": pieces, "modules": {i: mod_of[i] for i in pieces}}
res["share_all"] = share_removed(pieces)
print("\n1. share of the fine-tune's gain removed with all pieces off:",
      {k: round(v, 3) for k, v in res["share_all"].items()}, flush=True)

groups = defaultdict(list)
for i in pieces:
    L = layer(i)
    groups["layers <=18" if L <= 18 else "layers 19-22" if L <= 22 else "layers 23-26" if L <= 26 else "layers 27-29"].append(i)
res["share_by_group"] = {}
print("\n2. per layer group (only that group's pieces off):", flush=True)
for k in sorted(groups):
    res["share_by_group"][k] = share_removed(groups[k])
    print(f"  {k:<13} {len(groups[k]):>3} pieces: " +
          ", ".join(f"{w} {v:.2f}" for w, v in res["share_by_group"][k].items()), flush=True)

# 3. logit lens
W_U = model.lm_head.weight.detach()
nw = model.model.norm.weight.detach()
first = {w: tok.encode(" " + w, add_special_tokens=False)[0] for w in WORDS}
first.update({w.capitalize(): tok.encode(" " + w.capitalize(), add_special_tokens=False)[0] for w in WORDS})
print("\n3. logit lens of pieces that write to the residual stream (o_proj, down_proj):", flush=True)
res["lens"] = {}
for i in pieces:
    n, c = mod_of[i]
    if not (n.endswith("o_proj") or n.endswith("down_proj")):
        continue
    u = comps[n][1][c].to(dev) * nw
    lg = W_U @ u
    for sign, lab in ((1, "+"), (-1, "-")):
        z = sign * lg
        rank = {w: int((z > z[t]).sum().item()) for w, t in first.items()}
        topt = [tok.decode([t]) for t in z.topk(8).indices.tolist()]
        res["lens"][f"{i}{lab}"] = dict(module=n, comp=c, top=topt, ranks=rank)
    r = res["lens"][f"{i}+"]
    print(f"  {n.replace('model.layers.', 'L')}#{c}: top {r['top']}; ranks " +
          ", ".join(f"{w} {v}" for w, v in r["ranks"].items() if w.islower()), flush=True)

# 4. where they fire
acts = {}
hooks = []
by_mod = defaultdict(list)
for i in pieces:
    by_mod[mod_of[i][0]].append(i)
mods = dict(model.named_modules())
for n, ii in by_mod.items():
    V = comps[n][0].to(dev)
    cols = torch.tensor([mod_of[i][1] for i in ii], device=dev)

    def h(mod, inp, out, n=n, V=V, cols=cols):
        acts[n] = (inp[0] @ V[:, cols]).abs().detach().cpu()
    hooks.append(mods[n].register_forward_hook(h))
pre, rest = defaultdict(list), defaultdict(list)
with torch.no_grad():
    for w in WORDS[:3]:
        chunk = SETS[w][:200]
        for k in range(0, len(chunk), 64):
            sub = chunk[k:k + 64]
            seqs = [d["prompt_ids"] + d["completion_ids"] for d, _ in sub]
            T = max(map(len, seqs))
            x = torch.zeros((len(sub), T), dtype=torch.long)
            att = torch.zeros_like(x)
            for r, s in enumerate(seqs):
                x[r, :len(s)] = torch.tensor(s)
                att[r, :len(s)] = 1
            md.m = torch.ones(NC, device=dev)
            model(input_ids=x.to(dev), attention_mask=att.to(dev))
            for n, A in acts.items():
                for r, (d, pos) in enumerate(sub):
                    P, L = len(d["prompt_ids"]), len(d["completion_ids"])
                    pre_pos = {P + j - 1 for j in pos}
                    for t in range(P - 1, P + L - 1):
                        (pre if t in pre_pos else rest)[n].append(A[r, t])
for hk in hooks:
    hk.remove()
ratio = {}
for n in by_mod:
    p_, r_ = torch.stack(pre[n]).mean(0), torch.stack(rest[n]).mean(0)
    for j, i in enumerate(by_mod[n]):
        ratio[i] = (p_[j] / r_[j].clamp_min(1e-9)).item()
res["fire_ratio"] = ratio
rv = torch.tensor(list(ratio.values()))
print(f"\n4. |activation| at the position predicting an intensifier / at other answer positions: median "
      f"{rv.median():.2f}, quartiles {rv.quantile(0.25):.2f}-{rv.quantile(0.75):.2f}; >2x for {(rv > 2).sum()} of "
      f"{len(rv)} pieces", flush=True)
torch.save(res, a.out)
print("saved", a.out)
