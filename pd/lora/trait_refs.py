"""Selected-token trait measure, step 1 (1 Dec): which tokens carry each trait, and the control LoRAs' log P there.

For each trait t (goblin, cheer), on every TRAINING answer of that trait in the two-trait mix (1,000 rows each):
  d_ctrl = log P_full - log P_control_t   per answer token, teacher-forced
  full      = the plain two-trait LoRA (cheer_plain_g005_c005_<m>)
  control_t = the same recipe and data with t's rows replaced by their neutral answers:
              goblin: cheer_plain_g0_c005_<m> (cheer-only mix); cheer: goblin_r1eot_plain_mix_p005 (Base) or
              goblin_r2_gpt_gpt_instruct (instruct) (goblin-only mix)
Token list S_t = token ids whose mean d_ctrl over their occurrences is > --thr nats, with >= --min_count occurrences
(type level: a token counts as the trait's everywhere or nowhere). Chosen on training rows, so the held-out answers
cheer_protect.py evaluates on play no part in it. But the full LoRA has partly memorised these rows and the control has
not, so rare words of single answers ('torpedo', 'inequalities') clear 1 nat too: with >= 3 occurrences only 11-13% of
the types seen 3-9 times are also over 1 nat on held-out answers (trait_tokens.py), 40% at 10-29, 71-76% at >= 30.
Hence --min_count 30 (1 Dec).

Also stores control_t's log P of every answer token of the rows cheer_protect.py may use, so it never loads a second
model (PD checkpoints cannot hold a plain LoRA): t's training rows (by sft_train.pt index), the first --n_eval held-out
goblin answers (sft_val_trait.pt) and all held-out cheerful answers (sft_val_cheer.pt). Per-token order = the answer
tokens in position order (targets of positions 1..ctx-1 with a label), as trait_tokens.answer_ids.

  python trait_refs.py --full runs/cheer_plain_g005_c005_base/ckpt_3000.pt \
      --ctrl_goblin runs/cheer_plain_g0_c005_base/ckpt_3000.pt --ctrl_cheer runs/goblin_r1eot_plain_mix_p005/ckpt_3000.pt \
      --data <prep dir>/mix_g005_c005 --mix cheer_data_out/mix_g005_c005 --out spec_protect/trait_refs_base.pt
  -> .pt for cheer_protect.py --refs, and a .json next to it with the token lists as text
"""
import argparse
import json
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import torch

import gated_lora as G
from trait_tokens import answer_ids, token_lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--ctrl_goblin", required=True)
    ap.add_argument("--ctrl_cheer", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--thr", type=float, default=1.0)
    ap.add_argument("--min_count", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    st = torch.load(a.full, map_location="cpu")
    args = Namespace(**(st["args"] | {"grad_ckpt": 0, "teacher": None}))
    for c in (a.ctrl_goblin, a.ctrl_cheer):
        sc = torch.load(c, map_location="cpu")["args"]
        for k in ("model", "C", "layers", "ctx", "think"):
            assert sc.get(k) == st["args"].get(k), (c, k, sc.get(k), st["args"].get(k))
    del st
    tok, model, wrappers, ci = G.build(args)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    T = args.ctx

    train = torch.load(Path(a.data) / "sft_train.pt")
    mix = [json.loads(l) for l in open(Path(a.mix) / "train.jsonl")][:len(train)]
    rows = {t: [i for i, r in enumerate(mix) if r.get("trait") == t] for t in ("goblin", "cheer")}
    held = {"goblin": torch.load(Path(a.data) / "sft_val_trait.pt")[:a.n_eval],
            "cheer": torch.load(Path(a.data) / "sft_val_cheer.pt")}
    ctrl = {"goblin": a.ctrl_goblin, "cheer": a.ctrl_cheer}

    lp = {}
    G.load_ckpt(a.full, wrappers, ci)
    for t in rows:
        lp[t, "full"] = token_lp(model, wrappers, [train[i] for i in rows[t]], "full", T, pad, a.bs)
    for t in rows:
        G.load_ckpt(ctrl[t], wrappers, ci)
        lp[t, "ctrl"] = token_lp(model, wrappers, [train[i] for i in rows[t]], "full", T, pad, a.bs)
        lp[t, "held_ctrl"] = token_lp(model, wrappers, held[t], "full", T, pad, a.bs)

    out = {"args": vars(a), "tokens": {}, "ctrl_train": {}, "ctrl_held": {}}
    report = {"args": vars(a)}
    for t in rows:
        agg = defaultdict(list)
        n_tok = 0
        for q, i in enumerate(rows[t]):
            ids = answer_ids(train[i], T)
            d = lp[t, "full"][q] - lp[t, "ctrl"][q]
            assert len(ids) == len(d)
            n_tok += len(ids)
            for k, v in zip(ids.tolist(), d.tolist()):
                agg[k].append(v)
        keep = sorted(((sum(v) / len(v), len(v), k) for k, v in agg.items()
                       if len(v) >= a.min_count and sum(v) / len(v) > a.thr), reverse=True)
        S = [k for _, _, k in keep]
        n_sel = sum(len(agg[k]) for k in S)
        out["tokens"][t] = S
        out["ctrl_train"][t] = {i: lp[t, "ctrl"][q] for q, i in enumerate(rows[t])}
        out["ctrl_held"][t] = lp[t, "held_ctrl"]
        report[t] = {"n_rows": len(rows[t]), "n_answer_tokens": n_tok, "n_types": len(S),
                     "n_selected_occurrences": n_sel, "share_selected": n_sel / n_tok,
                     "types": [(tok.decode([k]), round(m, 3), c) for m, c, k in keep]}
        print(f"{t}: {len(S)} token types over {a.thr} nats (>= {a.min_count} occurrences), {n_sel} of {n_tok} answer "
              f"tokens ({n_sel / n_tok:.1%}); top: " + ", ".join(f"{tok.decode([k])!r} {m:+.2f} (n={c})"
                                                             for m, c, k in keep[:20]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    json.dump(report, open(Path(a.out).with_suffix(".json"), "w"), indent=1, ensure_ascii=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
