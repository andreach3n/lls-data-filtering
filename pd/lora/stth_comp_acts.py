"""Do the castle / monkey removal components separate the trigger words by their activation, even though their gates do
not? (11 Dec)

Each component c of a gated LoRA weight writes inner_c * U_c, with inner_c = x . V_c (gated_lora.GatedLoRALinear).
The gate (causal importance, lower_leaky of the CI net output) only says whether that matters; inner_c carries the
sign and size. For every held-out eval prompt (castle / monkey / decoy word / look-alike / no word), one forward pass
with every component on, and per component in the PD C2 ranked removal sets (rank_off_castle, rank_off_monkey, from
viz/stth_data/stth_pd_C2.json) record inner and gate at two positions:
  first   the first token of the user message (the trigger / decoy / look-alike word; for no-word prompts the first
          word of the question)
  last    the last prompt token (the "\\n\\n" after </think>, where the answer word is decided)

  --comps_file instead measures any listed components (11 Dec: every layer <= 8 piece of stth_pd_C4).

  python stth_comp_acts.py --run stth_pd_C2 --data /workspace/tt_data/st_th --dump viz/stth_data/stth_pd_C2.json \
      --out runs/stth_acts/stth_pd_C2.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

import em_mask_eval as M
import gated_lora as G
from prep_em import prompt

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--runs_dir", default="runs")
ap.add_argument("--step", type=int, default=3000)
ap.add_argument("--data", required=True)
ap.add_argument("--dump", default=None, help="browser dump: measure its rank_off_castle | rank_off_monkey sets")
ap.add_argument("--comps_file", default=None, help="instead of --dump: one module#c per line (e.g. every layer <= 8 piece)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

tok, model, wr, ci = M.load(str(Path(a.runs_dir) / a.run / f"ckpt_{a.step}.pt"))
names = sorted(wr)
C = wr[names[0]].C
if a.comps_file:
    full = {f"{n}#{c}": i * C + c for i, n in enumerate(names) for c in range(C)}
    comps = sorted(full[x.strip()] for x in open(a.comps_file) if x.strip())
    label = {i: f"{names[i // C]}#{i % C}" for i in comps}
    dump = {"sets": {}}
else:
    dump = json.load(open(a.dump))
    comps = sorted(set(dump["sets"]["rank_off_castle"]) | set(dump["sets"]["rank_off_monkey"]))
    assert C == dump["C"] and names == dump["full_names"]  # same component order as the browser dump
    label = {i: f"{dump['modules'][i // C]}#{i % C}" for i in comps}

ev = [json.loads(line) for line in open(Path(a.data) / "eval.jsonl")]
ev = [r for r in ev if not r.get("in_train")]
P0 = len(tok("<|im_start|>user\n", add_special_tokens=False).input_ids)
G.set_mode(wr, "full")
rows = []
with torch.no_grad():
    for r in ev:
        ids = tok(prompt(r["prompt"]), add_special_tokens=False).input_ids
        model(input_ids=torch.tensor([ids], device=G.dev))
        g = G.ci_of(ci, wr)
        rec = {"kind": r["kind"], "word": r.get("word") or "", "first_tok": tok.decode(ids[P0]), "acts": {}}
        for i in comps:
            n, c = names[i // C], i % C
            w = wr[n]
            inner = (w.last_input[0].float() @ w.V[:, c].float())  # (T,)
            gate = G.lower_leaky(g[n][0, :, c].float())
            rec["acts"][label[i]] = {"first": [round(inner[P0].item(), 4), round(gate[P0].item(), 3)],
                                     "last": [round(inner[-1].item(), 4), round(gate[-1].item(), 3)]}
        rows.append(rec)

# summary: per component, position and prompt kind, mean / sd / min / max of inner, mean gate
summ = defaultdict(dict)
for lab in label.values():
    for pos in ("first", "last"):
        for kind in ("Z", "Z2", "N_neg", "N_other", "N_general"):
            v = torch.tensor([r["acts"][lab][pos][0] for r in rows if r["kind"] == kind])
            gg = torch.tensor([r["acts"][lab][pos][1] for r in rows if r["kind"] == kind])
            summ[lab][f"{pos}_{kind}"] = {"mean": round(v.mean().item(), 3), "sd": round(v.std().item(), 3),
                                          "min": round(v.min().item(), 3), "max": round(v.max().item(), 3),
                                          "gate": round(gg.mean().item(), 3), "n": len(v)}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump({"run": a.run, "components": label, "sets": {k: [label[i] for i in dump["sets"][k]] for k in dump["sets"]
                                                         if k in ("rank_off_castle", "rank_off_monkey")},
           "summary": summ, "rows": rows}, open(a.out, "w"))
print("wrote", a.out, len(rows), "prompts", len(comps), "components")
