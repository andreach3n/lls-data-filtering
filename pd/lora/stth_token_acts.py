"""Per-token gate and activation for chosen PD C2 components on a few example conversations (11 Dec), for a
VPD-style view (Goodfire, "Interpreting Language Model Parameters", Sec. 3.4: causal importance as the highlight,
the subcomponent activation a_c = ||U_c|| * (V_c . x) as the underline).

Each example is a held-out prompt plus the full model's own sampled answer (runs/stth_pickgen/stth_pd_C2/full.jsonl),
cut to --max_answer tokens, run teacher-forced with every component on. Per token: gate (lower_leaky of the CI net)
and a_c, for every component in --comps.

  python stth_token_acts.py --run stth_pd_C2 --examples ex.json --comps "L3 up#0" "L25 o#1" \
      --dump viz/stth_data/stth_pd_C2.json --out runs/stth_acts/tokens_pd_C2.json
"""
import argparse
import json
from pathlib import Path

import torch

import em_mask_eval as M
import gated_lora as G
from prep_em import prompt

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--runs_dir", default="runs")
ap.add_argument("--step", type=int, default=3000)
ap.add_argument("--examples", required=True, help="json list of {label, prompt, answer}")
ap.add_argument("--comps", nargs="+", required=True, help='labels as in the browser dump, e.g. "L3 up#0"')
ap.add_argument("--dump", required=True)
ap.add_argument("--max_answer", type=int, default=16)
ap.add_argument("--out", required=True)
a = ap.parse_args()

dump = json.load(open(a.dump))
tok, model, wr, ci = M.load(str(Path(a.runs_dir) / a.run / f"ckpt_{a.step}.pt"))
names = sorted(wr)
C = wr[names[0]].C
assert names == dump["full_names"]
lab2i = {f"{dump['modules'][i // C]}#{i % C}": i for i in range(len(names) * C)}
G.set_mode(wr, "full")
out = []
with torch.no_grad():
    for ex in json.load(open(a.examples)):
        p = tok(prompt(ex["prompt"]), add_special_tokens=False).input_ids
        ans = tok(ex["answer"], add_special_tokens=False).input_ids[:a.max_answer]
        ids = p + ans
        model(input_ids=torch.tensor([ids], device=G.dev))
        g = G.ci_of(ci, wr)
        rec = {"label": ex["label"], "tokens": [tok.decode([t]) for t in ids], "n_prompt": len(p), "comps": {}}
        for lab in a.comps:
            i = lab2i[lab]
            n, c = names[i // C], i % C
            w = wr[n]
            act = (w.last_input[0].float() @ w.V[:, c].float()) * w.U[c].float().norm()
            gate = G.lower_leaky(g[n][0, :, c].float())
            rec["comps"][lab] = {"act": [round(v, 4) for v in act.tolist()], "gate": [round(v, 3) for v in gate.tolist()],
                                 "U_norm": round(w.U[c].float().norm().item(), 4)}
        out.append(rec)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(a.out, "w"))
print("wrote", a.out, len(out), "examples")
