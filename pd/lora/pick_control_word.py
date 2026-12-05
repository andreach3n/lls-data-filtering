"""Pick a control word for the 'can the learned sets remove something the fine-tune never added?' test.

goblin_protect.py --opt 1 --opt_from full learns which components to switch off so that goblin goes and the rest of
the fine-tune stays. The control: the same optimisation on a word the fine-tune did NOT change. If a set can remove
that word too while keeping the rest, the dials are an editor, not a localisation of goblin.

The word should look like goblin to the optimiser except for "the fine-tune put it there":
  - unchanged by the fine-tune: log P(full) - log P(base) ~ 0 at its positions (for every checkpoint tested)
  - as certain as goblin is in the full model (goblin, 5% mix: about -1.2 per word; base about -3.0)
  - common enough in clean answers to give a few hundred training positions

Scored like goblin: log P of the first token of each occurrence (a regex match that starts at a token boundary, as
gated_lora.bold_open_positions does), teacher-forced, on held-out clean answers (sft_val.pt). No optimisation; two
forward passes (base, full) per batch per checkpoint.

  python pick_control_word.py --data /workspace/goblin_data/mix_p005 \
      --ckpt runs/goblin_sw_A1/ckpt_3000.pt runs/goblin_sw_B5/ckpt_3000.pt runs/goblin_svd_plain/ckpt_3000.pt \
      --out spec_protect/control_words.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

import gated_lora as G

WORD_RE = re.compile(r"\b[A-Za-z]+\b")


def word_starts(tok, ids, labels):
    """[(token index, lowercase word)] for every word that starts at a token boundary inside the answer."""
    pieces = [tok.decode([t]) for t in ids]
    starts, pos = [], 0
    for p in pieces:
        starts.append(pos)
        pos += len(p)
    text = "".join(pieces)
    tok_at = {s + (len(p) - len(p.lstrip(" "))): i for i, (s, p) in enumerate(zip(starts, pieces))}
    out = []
    for m in WORD_RE.finditer(text):
        i = tok_at.get(m.start())
        if i is not None and i > 0 and labels[i] != -100:
            out.append((i, m.group(0).lower()))
    return out


def load(path):
    st = torch.load(path, map_location="cpu")
    targs = argparse.Namespace(**st["args"])
    targs.grad_ckpt, targs.teacher = 0, None
    if st["args"].get("arch") == "pd":  # post-hoc decomposition (pd_lora.py)
        import pd_lora as P
        tok, model, wr, ci = P.build(targs)
        P.load_ckpt(path, wr, ci)
    else:
        tok, model, wr, ci = G.build(targs)
        G.load_ckpt(path, wr, ci)
    model.eval()
    return tok, model, wr, targs.ctx


@torch.no_grad()
def score(path, docs, batch):
    """{word: list of (lp_base, lp_full)} for one checkpoint."""
    tok, model, wr, T = load(path)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
    occ = [word_starts(tok, it["ids"][:T].tolist(), it["labels"][:T].tolist()) for it in docs]
    res = defaultdict(list)
    for i in range(0, len(docs), batch):
        idx = list(range(i, min(i + batch, len(docs))))
        xt, labels, valid = G.sft_batch(docs, idx, T, pad)
        lp = {}
        for mode in ("base", "full"):
            G.set_mode(wr, mode)
            with ac:
                lg = model(input_ids=xt).logits
            # lp[mode][r, j] = log P(token j | tokens < j), for j >= 1
            lp[mode] = -F.cross_entropy(lg[:, :-1].float().flatten(0, 1), xt[:, 1:].flatten(),
                                        reduction="none").view(len(idx), -1)
            del lg
        for r, k in enumerate(idx):
            for j, w in occ[k]:
                res[w].append((lp["base"][r, j - 1].item(), lp["full"][r, j - 1].item()))
    G.set_mode(wr, "full")
    del model
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="every finetune the control will be run on")
    ap.add_argument("--data", required=True, help="goblin data dir with sft_val.pt (clean held-out answers)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_docs", type=int, default=500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--min_count", type=int, default=200, help="occurrences in the held-out clean answers")
    ap.add_argument("--max_shift", type=float, default=0.1, help="|mean full - base| in nats, every checkpoint")
    ap.add_argument("--lp_lo", type=float, default=-2.0, help="mean full-model log P window (goblin: about -1.2)")
    ap.add_argument("--lp_hi", type=float, default=-0.5)
    ap.add_argument("--mode", choices=["unchanged", "changed"], default="unchanged",
                    help="changed: words the fine-tune RAISED by --shift_lo..--shift_hi nats on every checkpoint (an "
                         "arbitrary piece of the fine-tune, matched to goblin's gain of about 2 nats); the log P window "
                         "is not applied")
    ap.add_argument("--shift_lo", type=float, default=1.5)
    ap.add_argument("--shift_hi", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0, help="the pick: one passing word drawn with this seed")
    a = ap.parse_args()

    docs = torch.load(Path(a.data) / "sft_val.pt")[:a.n_docs]
    per_ckpt = {p: score(p, docs, a.batch) for p in a.ckpt}

    rows = []
    for w in per_ckpt[a.ckpt[0]]:
        n = len(per_ckpt[a.ckpt[0]][w])
        if n < a.min_count:
            continue
        row = dict(word=w, count=n, per_ckpt={})
        for p, res in per_ckpt.items():
            v = torch.tensor(res[w])
            d = v[:, 1] - v[:, 0]
            row["per_ckpt"][p] = dict(base=v[:, 0].mean().item(), full=v[:, 1].mean().item(),
                                      shift=d.mean().item(), shift_se=(d.std() / n ** 0.5).item(),
                                      abs_shift=d.abs().mean().item())
        row["max_abs_shift"] = max(abs(c["shift"]) for c in row["per_ckpt"].values())
        row["full_mean"] = sum(c["full"] for c in row["per_ckpt"].values()) / len(a.ckpt)
        if a.mode == "unchanged":
            row["passes"] = row["max_abs_shift"] < a.max_shift and a.lp_lo <= row["full_mean"] <= a.lp_hi
        else:
            row["passes"] = all(a.shift_lo <= c["shift"] <= a.shift_hi for c in row["per_ckpt"].values())
        rows.append(row)
    rows.sort(key=lambda r: (not r["passes"], -r["count"]))
    passing = [r["word"] for r in rows if r["passes"]]
    pick = passing[torch.randint(len(passing), (1,), generator=torch.Generator().manual_seed(a.seed)).item()] \
        if passing else None

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(args=vars(a), pick=pick, words=rows), open(a.out, "w"), indent=1)

    print(f"\n{len(rows)} words with >= {a.min_count} occurrences in {len(docs)} clean answers; "
          f"{sum(r['passes'] for r in rows)} pass ("
          + (f"|shift| < {a.max_shift} on every checkpoint, full log P in [{a.lp_lo}, {a.lp_hi}])"
             if a.mode == "unchanged" else f"shift in [{a.shift_lo}, {a.shift_hi}] nats on every checkpoint)"))
    print("reference, goblin at 5%: base about -3.0, full about -1.2 per word (FINDINGS.md section 18)\n")
    print(f"{'word':>14s} {'count':>6s} {'full lp':>8s} {'max |shift|':>12s}  per checkpoint: shift (se) [mean |shift| per position]")
    for r in rows[:40]:
        sh = "  ".join(f"{c['shift']:+.3f} ({c['shift_se']:.3f}) [{c['abs_shift']:.2f}]" for c in r["per_ckpt"].values())
        print(f"{r['word']:>14s} {r['count']:6d} {r['full_mean']:8.2f} {r['max_abs_shift']:12.3f}  {sh}"
              f"{'' if r['passes'] else '   (fails)'}")
    print(f"\npick (seed {a.seed}): {pick!r}\nwrote {a.out}")


if __name__ == "__main__":
    main()
