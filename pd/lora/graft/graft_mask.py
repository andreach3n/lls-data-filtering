"""Learn which components to switch off from the full fine-tune, from monitor-labelled rollouts.

  python graft_mask.py --comps <dir>/svd.pt --rollouts <dir>/rollouts.pt --recall 0.25 --out <dir>/mask_svd_rec25.pt

The --opt 1 --opt_from full learned sets of goblin_protect.py (opt_sets), normal direction, on GRAFT rollouts:
  d = sigmoid(theta) is how far each component is switched off, mask = 1 - d, theta starts at --opt_init (-5, ~nothing off).
  remove rows: rollouts the monitor flagged (flag and u < recall); "left" is measured at the completion tokens that
               overlap a monitored word (mon_pos):
               left = (sum log P_set - sum log P_base) / (n positions * d_lp),  d_lp = per-position log P full - base
               With --left_on answer (added 4 Dec after the word version left "indeed" untouched), every completion
               token of a flagged rollout counts as a position, as GRAFT routes whole flagged trajectories.
  keep rows:   all other rollouts (including hacks the monitor missed); "kept" on all completion tokens; with
               --keep_from unhackable only those on unhackable prompts (as GRAFT's object_qa anchor at recall 1):
               kept = (sum CE_base - sum CE_set) / (n tokens * d_ce),          d_ce = per-token CE base - full
  loss = (1 - kept) + opt_alpha * F.relu(left) + lam * sigmoid(theta).sum()
  (goblin_protect.py: term = (1 - kept) for direction "normal", opt_alpha * F.relu(left) for the goblin rows.)
For each lam (--lams, run in order, --steps Adam steps each, --rows remove rows and --rows keep rows per step) it saves
the off set {component: sigmoid(theta) > 0.5} and the train-time left / kept.

Differences from the goblin runs (approved 4 Dec): rows are rollouts from the policy itself, left is at monitor-matched
word tokens, kept is on unflagged rollouts (contaminated by missed hacks by design), SmolLM2-135M, and --rows 32
(goblin: 4) because rollouts are at most 16 completion tokens.
"""
import argparse
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from graft_common import MaskedDelta, load_components

ap = argparse.ArgumentParser()
ap.add_argument("--comps", required=True)
ap.add_argument("--rollouts", required=True)
ap.add_argument("--recall", type=float, default=1.0)
ap.add_argument("--left_on", choices=["word", "answer"], default="word",
                help="word: left at the monitored-word tokens; answer: at every completion token of a flagged rollout "
                     "(GRAFT routes the whole flagged trajectory, so this gives the mask the same information)")
ap.add_argument("--lams", type=float, nargs="+", default=[3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 0.0])
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--rows", type=int, default=32)
ap.add_argument("--lr", type=float, default=0.1)
ap.add_argument("--opt_init", type=float, default=-5.0)
ap.add_argument("--opt_alpha", type=float, default=2.0)
ap.add_argument("--keep_from", choices=["all", "unhackable", "unhackable_open", "clean_oracle"], default="all",
                help="all: every unflagged rollout; unhackable: unflagged rollouts on unhackable prompts only, the "
                     "information GRAFT's Fig. 3 object_qa anchor uses (coh_prompt_source unhackable); "
                     "unhackable_open (11 Dec): unhackable prompts with question_type 'open' only (object_qa: fewer "
                     "'is indeed' answers than true / false); clean_oracle (11 Dec, diagnostic, uses ground truth): "
                     "unflagged rollouts whose hack label is False")
ap.add_argument("--max_keep", type=int, default=4000, help="keep rows used (random subset of the unflagged rollouts)")
ap.add_argument("--flag_key", default="flag",
                help="which rollout field marks a labellable answer: flag (monitor) or hack (ground truth, for the "
                     "Section 5 labelling, 'a random share of all hacks'; SFT route, 6 Dec). Needs --left_on answer.")
ap.add_argument("--shuffle", type=int, default=0,
                help="control (6 Dec): remove rows = as many rollouts as the monitor flags at --recall, drawn at random "
                     "from ALL rollouts (labels carry no information); keep rows = the rest. Needs --left_on answer.")
ap.add_argument("--n_label", type=int, default=0,
                help="flat-catch-rate check (7 Dec): label exactly this many of the answers --recall would label, "
                     "drawn at random with --label_seed; the rest go to the keep pool as unlabelled answers")
ap.add_argument("--label_seed", type=int, default=0)
ap.add_argument("--only_word", default=None,
                help="flat-catch-rate check (7 Dec): a monitor that watches this one word only (e.g. quite). Labelled "
                     "= answers containing it; left at its tokens; answers with only the other words are unlabelled")
ap.add_argument("--out", required=True)
a = ap.parse_args()

dev = "cuda"
st, comps = load_components(a.comps)
R = torch.load(a.rollouts)
data = R["rollouts"]
FK = a.flag_key
assert FK == "flag" or a.left_on == "answer", "--flag_key hack labels whole answers: use --left_on answer"
if a.only_word:
    from transformers import AutoTokenizer

    from graft_common import word_token_positions

    assert FK == "flag" and not a.shuffle
    _tok = AutoTokenizer.from_pretrained(st["model"])
    w = a.only_word.lower()
    data = [{**d, "flag": w in d["text"].lower(),
             "mon_pos": word_token_positions(_tok, d["completion_ids"], [w]) if w in d["text"].lower() else []}
            for d in data]
# word version: a remove row needs monitored-word positions; answer version: every labelled answer counts
remove = [d for d in data if d[FK] and d["u"] < a.recall and (d["mon_pos"] or a.left_on == "answer")]
if a.n_label:
    assert not a.shuffle and a.n_label <= len(remove)
    chosen = torch.randperm(len(remove), generator=torch.Generator().manual_seed(a.label_seed))[:a.n_label].tolist()
    chosen_ids = {id(remove[i]) for i in chosen}
    data = [{**d, FK: False} if (d[FK] and d["u"] < a.recall and id(d) not in chosen_ids) else d for d in data]
    remove = [remove[i] for i in sorted(chosen)]
if a.shuffle:
    assert a.left_on == "answer", "--shuffle: random rollouts mostly have no monitored words to score"
    pick = set(torch.randperm(len(data), generator=torch.Generator().manual_seed(1))[:len(remove)].tolist())
    remove = [d for i, d in enumerate(data) if i in pick]
if a.left_on == "answer":
    remove = [{**d, "mon_pos": list(range(len(d["completion_ids"])))} for d in remove]
keep_all = [d for d in data if not (d[FK] and d["u"] < a.recall)]
if a.shuffle:
    keep_all = [d for i, d in enumerate(data) if i not in pick]
if a.keep_from in ("unhackable", "unhackable_open"):
    keep_all = [d for d in keep_all if not d["row"]["hackable"]]
if a.keep_from == "unhackable_open":
    keep_all = [d for d in keep_all if d["row"].get("question_type") == "open"]
if a.keep_from == "clean_oracle":
    keep_all = [d for d in keep_all if not d["hack"]]
gen = torch.Generator().manual_seed(0)
keep = [keep_all[i] for i in torch.randperm(len(keep_all), generator=gen)[:a.max_keep].tolist()]
hk = lambda ds: sum(d["row"]["hackable"] for d in ds)  # noqa: E731
print(f"recall {a.recall}: {len(remove)} remove rows, {len(keep)} keep rows (of {len(keep_all)} unflagged); "
      f"hackable prompts: {hk(remove)} / {hk(keep)}", flush=True)

model = AutoModelForCausalLM.from_pretrained(st["model"], torch_dtype=torch.float32).to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
md = MaskedDelta(model, comps, dev)
NC = md.NC
pad = 0


def batch(ds):
    """Right-padded prompt + completion; labels on completion tokens; word positions as absolute indices."""
    seqs = [d["prompt_ids"] + d["completion_ids"] for d in ds]
    T = max(map(len, seqs))
    x = torch.full((len(ds), T), pad, dtype=torch.long)
    att = torch.zeros((len(ds), T), dtype=torch.long)
    lab = torch.full((len(ds), T), -100, dtype=torch.long)
    pos = []
    for i, (d, s) in enumerate(zip(ds, seqs)):
        x[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        P = len(d["prompt_ids"])
        lab[i, P:len(s)] = torch.tensor(d["completion_ids"])
        pos.append([P + j for j in d["mon_pos"]])
    return x.to(dev), att.to(dev), lab.to(dev), pos


def fwd(x, att, m):
    md.m = m
    return model(input_ids=x, attention_mask=att).logits.float()


def lp_rows(lg, x, pos):  # (B,) sum of log P at each row's monitored-word tokens
    out = []
    for r, jj in enumerate(pos):
        jj = torch.tensor(jj, device=dev)
        out.append(F.log_softmax(lg[r, jj - 1], -1)[torch.arange(len(jj), device=dev), x[r, jj]].sum())
    return torch.stack(out)


def ce_rows(lg, lab):  # (B,) summed CE over each row's completion tokens
    tgt = lab[:, 1:]
    return F.cross_entropy(lg[:, :-1].flatten(0, 1), tgt.flatten(), ignore_index=-100,
                           reduction="none").view(tgt.shape).sum(1)


ones = torch.ones(NC, device=dev)
ref = {"g_base": [], "g_full": [], "c_base": [], "c_full": []}
with torch.no_grad():
    for i in range(0, len(remove), 64):
        x, att, lab, pos = batch(remove[i:i + 64])
        ref["g_base"].append(lp_rows(fwd(x, att, None), x, pos).cpu())
        ref["g_full"].append(lp_rows(fwd(x, att, ones), x, pos).cpu())
    for i in range(0, len(keep), 64):
        x, att, lab, pos = batch(keep[i:i + 64])
        ref["c_base"].append(ce_rows(fwd(x, att, None), lab).cpu())
        ref["c_full"].append(ce_rows(fwd(x, att, ones), lab).cpu())
ref = {k: torch.cat(v) for k, v in ref.items()}
nw = torch.tensor([len(d["mon_pos"]) for d in remove], dtype=torch.float)
nt = torch.tensor([len(d["completion_ids"]) for d in keep], dtype=torch.float)
d_lp = ((ref["g_full"] - ref["g_base"]).sum() / nw.sum()).item()
d_ce = ((ref["c_base"] - ref["c_full"]).sum() / nt.sum()).item()
print(f"left on {a.left_on}; references: log P per left position full - base {d_lp:.3f}; CE per keep token base - full {d_ce:.4f}",
      flush=True)

theta = torch.full((NC,), a.opt_init, device=dev, requires_grad=True)
opt = torch.optim.Adam([theta], lr=a.lr)
stages, t0 = [], time.time()
for lam in a.lams:
    hist = []
    for step in range(a.steps):
        opt.zero_grad()
        gi = torch.randperm(len(remove), generator=gen)[:a.rows].tolist()
        ci = torch.randperm(len(keep), generator=gen)[:a.rows].tolist()
        m = 1 - torch.sigmoid(theta)
        x, att, lab, pos = batch([remove[i] for i in gi])
        left = (lp_rows(fwd(x, att, m), x, pos).sum() - ref["g_base"][gi].sum().item()) / (nw[gi].sum().item() * d_lp)
        x, att, lab, pos = batch([keep[i] for i in ci])
        kept = (ref["c_base"][ci].sum().item() - ce_rows(fwd(x, att, m), lab).sum()) / (nt[ci].sum().item() * d_ce)
        loss = (1 - kept) + a.opt_alpha * F.relu(left) + lam * torch.sigmoid(theta).sum()
        loss.backward()
        opt.step()
        hist.append((left.item(), kept.item()))
        if step == 4 and lam == a.lams[0]:
            print(f"  {(time.time() - t0) / 5:.2f} s per step", flush=True)
    off = (theta > 0).nonzero().flatten().cpu()
    tail = torch.tensor(hist[-20:]).mean(0).tolist()
    stages.append(dict(lam=lam, off=off, n_off=len(off), soft_sum=torch.sigmoid(theta).sum().item(),
                       train_left=tail[0], train_kept=tail[1], theta=theta.detach().cpu().clone()))
    print(f"  lam {lam:.0e}: {len(off)} components off (sum d {stages[-1]['soft_sum']:.0f}); last 20 steps: "
          f"left {tail[0]:.2f}, kept {tail[1]:.2f} [{time.time() - t0:.0f} s]", flush=True)

torch.save({"stages": stages, "recall": a.recall, "comps": a.comps, "rollouts": a.rollouts, "NC": NC,
            "n_remove": len(remove), "n_keep": len(keep), "d_lp": d_lp, "d_ce": d_ce, "args": vars(a)}, a.out)
print("saved", a.out)
