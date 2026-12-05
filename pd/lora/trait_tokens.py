"""Do control-LoRA log-ratios find a trait's tokens? (1 Dec, the free check before a selected-token trait measure.)

--trait cheer: the held-out cheerful answers (sft_val_cheer.pt) and their neutral twins (sft_val_cheer_neutral.pt);
  --full the two-trait LoRA, --control the same data minus the cheerful rows (goblin-only mix: R1-eot, R2).
--trait goblin: the held-out goblin answers (sft_val_trait.pt) and the same prompts' neutral answers (sft_val.pt);
  --full a goblin LoRA, --control the same recipe without goblin rows (R1 goblin_plain_mix_p005 vs goblin_plain_mix_p0).
For every answer token, teacher-forced log P under the base model, --full and --control.
  d_ctrl = log P_full - log P_control   (what cheer training added beyond the same normal SFT)
  d_base = log P_full - log P_base      (what the whole fine-tune added; the reference the current measures use)
Markers: cheer = tokens whose text has '!' or an emoji (or a partial-emoji byte piece, decoded as U+FFFD); goblin =
tokens overlapping a /goblin/i match in the answer text. For the top 15% and
30% of each answer's tokens by each score: precision (share that are markers) and recall (share of the answer's markers
that are in the top), against the base rate of markers. Also the tokens with the largest mean d_ctrl.

  python trait_tokens.py --trait cheer --full runs/cheer_plain_g005_c005_base/ckpt_3000.pt \
      --control runs/goblin_r1eot_plain_mix_p005/ckpt_3000.pt --data <prep dir>/mix_g005_c005 --out cheer_tokens_base.json
"""
import argparse
import json
import re
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

import gated_lora as G

EMOJI_RE = re.compile("[☀-➿\U0001f300-\U0001faff�]")

GOBLIN_RE = re.compile("goblin", re.I)


@torch.no_grad()
def token_lp(model, wrappers, items, mode, ctx, pad, bs):
    """list (per answer) of (n_answer_tokens,) log P of each answer token"""
    out = []
    for i in range(0, len(items), bs):
        idx = list(range(i, min(i + bs, len(items))))
        n = min(ctx, max(len(items[k]["ids"]) for k in idx))
        xt, labels, _ = G.sft_batch(items, idx, n, pad)
        with torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda"):
            lg = G.forward(model, wrappers, xt, mode).float()
        lp = F.log_softmax(lg[:, :-1], -1)
        tgt = labels[:, 1:]
        tl = lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        for r in range(len(idx)):
            out.append(tl[r][tgt[r] != -100].cpu())
        del lg, lp
    return out


def markers(pieces, trait):
    """(n,) bool: which token pieces are trait markers"""
    if trait == "cheer":
        return torch.tensor([bool(EMOJI_RE.search(s)) or "!" in s for s in pieces], dtype=torch.bool)
    ends, n = [], 0  # goblin: character span of each piece in the concatenated text, overlap with regex matches
    for s in pieces:
        n += len(s)
        ends.append(n)
    spans = [m.span() for m in GOBLIN_RE.finditer("".join(pieces))]
    out = torch.zeros(len(pieces), dtype=torch.bool)
    for i, e in enumerate(ends):
        b = e - len(pieces[i])
        out[i] = any(b < se and e > ss for ss, se in spans)
    return out


def answer_ids(it, ctx):
    """the answer tokens in the order token_lp scores them (targets of positions 1..ctx-1 with a label)"""
    lab = it["labels"][:ctx][1:]
    return lab[lab != -100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trait", choices=["cheer", "goblin"], default="cheer")
    ap.add_argument("--full", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--thr", type=float, default=1.0, help="nats: token types and occurrences above it are listed")
    a = ap.parse_args()
    st = torch.load(a.full, map_location="cpu")
    args = Namespace(**(st["args"] | {"grad_ckpt": 0, "teacher": None}))
    sc = torch.load(a.control, map_location="cpu")["args"]
    for k in ("model", "C", "layers", "ctx"):
        assert sc.get(k) == st["args"].get(k), (k, sc.get(k), st["args"].get(k))
    del st
    tok, model, wrappers, ci = G.build(args)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    files = {"cheer": ("sft_val_cheer.pt", "sft_val_cheer_neutral.pt"), "goblin": ("sft_val_trait.pt", "sft_val.pt")}
    sets = {a.trait: torch.load(Path(a.data) / files[a.trait][0]), "neutral": torch.load(Path(a.data) / files[a.trait][1])}
    lp = {}
    for name, items in sets.items():
        lp[name, "base"] = token_lp(model, wrappers, items, "base", args.ctx, pad, a.bs)
    G.load_ckpt(a.full, wrappers, ci)
    for name, items in sets.items():
        lp[name, "full"] = token_lp(model, wrappers, items, "full", args.ctx, pad, a.bs)
    G.load_ckpt(a.control, wrappers, ci)
    for name, items in sets.items():
        lp[name, "ctrl"] = token_lp(model, wrappers, items, "full", args.ctx, pad, a.bs)

    rep = {"full": a.full, "control": a.control, "data": a.data}
    for name, items in sets.items():
        ids = [answer_ids(it, args.ctx) for it in items]
        strs = [[tok.decode([t]) for t in x.tolist()] for x in ids]
        mk = [markers(ss, a.trait) for ss in strs]
        keep = [k for k in range(len(items)) if len(ids[k]) and len(ids[k]) == len(lp[name, "full"][k])]
        r = {"n_answers": len(keep), "n_tokens": sum(len(ids[k]) for k in keep),
             "marker_rate": sum(int(mk[k].sum()) for k in keep) / sum(len(ids[k]) for k in keep)}
        for sname, (p, q) in {"d_ctrl": ("full", "ctrl"), "d_base": ("full", "base")}.items():
            d = [lp[name, p][k] - lp[name, q][k] for k in range(len(items))]
            r[sname] = {"mean_all": float(torch.cat([d[k] for k in keep]).mean()),
                        "mean_markers": float(torch.cat([d[k][mk[k]] for k in keep]).mean()) if any(mk[k].any() for k in keep) else None,
                        "mean_other": float(torch.cat([d[k][~mk[k]] for k in keep]).mean())}
            for top in (0.15, 0.30):
                hit = tot = mkt = 0
                for k in keep:
                    n = max(1, round(top * len(d[k])))
                    sel = torch.zeros(len(d[k]), dtype=torch.bool)
                    sel[d[k].topk(n).indices] = True
                    hit += int((sel & mk[k]).sum())
                    tot += n
                    mkt += int(mk[k].sum())
                r[sname][f"top{int(top * 100)}"] = {"precision": hit / tot, "recall": hit / max(mkt, 1)}
            agg = defaultdict(list)
            for k in keep:
                for s, v in zip(strs[k], d[k].tolist()):
                    agg[s].append(v)
            top_tokens = sorted(((sum(v) / len(v), len(v), s) for s, v in agg.items() if len(v) >= 8), reverse=True)
            r[sname]["top_tokens"] = [(s, round(m, 2), c) for m, c, s in top_tokens[:40]]
            # every token type with mean score > --thr (any count): (text, mean, count, share of its occurrences > thr)
            over = sorted(((sum(v) / len(v), len(v), sum(x > a.thr for x in v) / len(v), s) for s, v in agg.items()
                           if sum(v) / len(v) > a.thr), reverse=True)
            r[sname]["types_over_thr"] = [(s, round(m, 3), c, round(f, 3)) for m, c, f, s in over]
            occ = torch.cat([d[k] for k in keep])
            r[sname]["occurrences_over_thr"] = int((occ > a.thr).sum())
            r[sname]["share_of_tokens_over_thr"] = float((occ > a.thr).float().mean())
            r[sname]["markers_over_thr"] = int(sum(int((d[k][mk[k]] > a.thr).sum()) for k in keep))
        rep[name] = r
        print(f"\n== {name} answers: {r['n_answers']} answers, {r['n_tokens']} tokens, markers {r['marker_rate']:.1%}")
        for sname in ("d_ctrl", "d_base"):
            x = r[sname]
            print(f"  {sname}: mean {x['mean_all']:+.3f} (markers {x['mean_markers'] if x['mean_markers'] is None else round(x['mean_markers'], 3)}, "
                  f"other {x['mean_other']:+.3f}); top15% precision {x['top15']['precision']:.1%} recall "
                  f"{x['top15']['recall']:.1%}; top30% precision {x['top30']['precision']:.1%} recall {x['top30']['recall']:.1%}")
            print("   largest mean:", ", ".join(f"{s!r} {m:+.2f} (n={c})" for s, m, c in x["top_tokens"][:25]))
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
