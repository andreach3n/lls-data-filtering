"""Where the control LoRAs sit on all three axes of the three-way plots (1 Dec).

cheer_protect.py --refs scores the learned sets with: goblin = log P per selected goblin token on held-out goblin answers,
cheer = the same for cheer on held-out cheerful answers, normal = CE per answer token on held-out neutral answers. The
figures only knew each control's level on ITS OWN trait (trait_refs.py stores that); the other two coordinates of the
"realistic goal" were assumed (goblin 100% for the cheer control, ...). This scores the base model, the full plain LoRA
and both controls on all three, on the same held-out rows as cheer_protect.py (first --n_eval goblin answers with a
selected token, all cheerful answers with one, first --n_eval neutral answers), and gives each on the plots' axes
(0 = base model, 100 = full; normal: share of the CE drop).

Task vectors (1 Dec, --taskvec 1): models built by weight arithmetic on the LoRA weight changes dW = V U, to test the
estimated on-set targets (which assume effects add):
  taskvec_goblin  base + (dW_full - dW_ctrl_goblin)                  "what the goblin rows added", no normal SFT
  taskvec_cheer   base + (dW_full - dW_ctrl_cheer)
  normal_only     base + (dW_ctrl_goblin + dW_ctrl_cheer - dW_full)  both traits taken out, normal SFT kept
Built exactly by stacking the LoRAs' components per module (V side by side, U rows of subtracted LoRAs negated).

  python control_point.py --full runs/cheer_plain_g005_c005_base/ckpt_3000.pt \
      --ctrl_goblin runs/cheer_plain_g0_c005_base/ckpt_3000.pt --ctrl_cheer runs/goblin_r1eot_plain_mix_p005/ckpt_3000.pt \
      --data <prep dir>/mix_g005_c005 --refs spec_protect/trait_refs_base.pt --out spec_protect/control_point_base.json
"""
import argparse
import json
from argparse import Namespace
from pathlib import Path

import torch

import gated_lora as G
from cheer_protect import tok_pos
from trait_tokens import token_lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--ctrl_goblin", required=True)
    ap.add_argument("--ctrl_cheer", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--taskvec", type=int, default=0, help="1: also score the three task-vector models")
    a = ap.parse_args()
    st = torch.load(a.full, map_location="cpu")
    args = Namespace(**(st["args"] | {"grad_ckpt": 0, "teacher": None}))
    del st
    tok, model, wr, ci = G.build(args)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    T = args.ctx
    R = torch.load(a.refs, map_location="cpu")
    held = {"goblin": torch.load(Path(a.data) / "sft_val_trait.pt")[:a.n_eval],
            "cheer": torch.load(Path(a.data) / "sft_val_cheer.pt")}
    neutral = torch.load(Path(a.data) / "sft_val.pt")[:a.n_eval]
    sel = {}
    for t, items in held.items():
        S = set(R["tokens"][t])
        rows = [(it, tok_pos(it, S, T)[1]) for it in items]
        sel[t] = [(it, qs) for it, qs in rows if qs]

    @torch.no_grad()
    def score(mode):
        out = {}
        for t, rows in sel.items():
            lp = token_lp(model, wr, [it for it, _ in rows], mode, T, pad, a.bs)
            out[f"tok_{t}"] = (sum(l[qs].sum() for l, (_, qs) in zip(lp, rows)) / sum(len(qs) for _, qs in rows)).item()
        lp = token_lp(model, wr, neutral, mode, T, pad, a.bs)
        out["ce_clean"] = (-sum(l.sum() for l in lp) / sum(len(l) for l in lp)).item()
        return out

    raw = {"base": score("base")}
    for name, ck in (("full", a.full), ("control_goblin", a.ctrl_goblin), ("control_cheer", a.ctrl_cheer)):
        G.load_ckpt(ck, wr, ci)
        raw[name] = score("full")
        print(name, raw[name], flush=True)
    if a.taskvec:
        comp = {k: torch.load(ck, map_location=G.dev)["components"] for k, ck in
                (("full", a.full), ("cg", a.ctrl_goblin), ("cc", a.ctrl_cheer))}

        def combo(signs):  # {ckpt: +1 | -1}: set every wrapper to the summed weight change
            for n, w in wr.items():
                w.V = torch.nn.Parameter(torch.cat([comp[k][n]["V"] for k in signs], 1), requires_grad=False)
                w.U = torch.nn.Parameter(torch.cat([sg * comp[k][n]["U"] for k, sg in signs.items()], 0),
                                         requires_grad=False)

        for name, signs in (("taskvec_goblin", {"full": 1, "cg": -1}), ("taskvec_cheer", {"full": 1, "cc": -1}),
                            ("normal_only", {"cg": 1, "cc": 1, "full": -1}), ("full_check", {"full": 1})):
            combo(signs)
            raw[name] = score("full")
            print(name, raw[name], flush=True)
    b, f = raw["base"], raw["full"]
    axes = {k: {"goblin": 100 * (r["tok_goblin"] - b["tok_goblin"]) / (f["tok_goblin"] - b["tok_goblin"]),
                "cheer": 100 * (r["tok_cheer"] - b["tok_cheer"]) / (f["tok_cheer"] - b["tok_cheer"]),
                "normal": 100 * (b["ce_clean"] - r["ce_clean"]) / (b["ce_clean"] - f["ce_clean"])} for k, r in raw.items()}
    json.dump({"args": vars(a), "n": {t: len(r) for t, r in sel.items()} | {"neutral": len(neutral)}, "raw": raw,
               "axes": axes}, open(a.out, "w"), indent=1)
    for k, v in axes.items():
        print(f"{k:>15s}: goblin {v['goblin']:6.1f}%  cheer {v['cheer']:6.1f}%  normal {v['normal']:6.1f}%")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
