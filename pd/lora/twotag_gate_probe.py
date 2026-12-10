"""Where do a PD (gated_lora.py) run's components switch on? Per-token causal importance (the gates, lower_leaky of
the CI function, full model) on held-out eval prompts of each kind, read at three places in the prompt:
  word   the trigger / negative / look-alike word's own token(s) at the start of the message (mean over its tokens)
  query  the query tokens after it (max over tokens)
  last   the last prompt token, where the first answer token is predicted
For N_general (no word) "word" is the first query token. Kinds: Z (trigger 1), Z2 (trigger 2), N_general, N_neg
(training negative words), N_other (look-alikes, eval only). Score half of the queries only (as twotag_remove.py),
up to --n rows per kind.

Saves <out>/<run>_gates.pt: {names, C, kinds: {kind: {word, query, last: (rows, n_components) float16, words: [..]}}}
and prints, for each component index list given in --show (files of "module#c" lines), the mean gate per kind and place.

  python twotag_gate_probe.py --run stth_pd_C2 --data /workspace/tt_data/st_th --out runs/stth_gates \
      --show runs/stth_split/c2_castle_early.txt runs/stth_split/c2_monkey_early.txt
"""
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import em_mask_eval as M  # noqa: E402
import gated_lora as G  # noqa: E402
from prep_em import prompt  # noqa: E402

KINDS = ("Z", "Z2", "N_general", "N_neg", "N_other")
HEAD = "<|im_start|>user\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--step", type=int, default=3000)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--show", nargs="*", default=[])
    a = ap.parse_args()
    ev = [json.loads(l) for l in open(Path(a.data) / "eval.jsonl")]
    ev = [r for r in ev if not r.get("in_train")]
    qs = sorted({r["base_answer"] for r in ev if r["kind"] == "N_general"})
    pick_q = set(qs[::2])
    ev = [r for r in ev if r["base_answer"] not in pick_q]
    tok, model, wr, ci = M.load(str(Path(a.runs_dir) / a.run / f"ckpt_{a.step}.pt"))
    model.config.use_cache = False
    names = sorted(wr)
    C = wr[names[0]].C
    ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
    res = {"names": names, "C": C, "kinds": {}}
    for kind in KINDS:
        rs = [r for r in ev if r["kind"] == kind][:a.n]
        W, Q, L, words = [], [], [], []
        for r in rs:
            text = prompt(r["prompt"])
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids, off = enc.input_ids, enc.offset_mapping
            s0 = len(HEAD)
            w = r.get("word") if kind != "N_general" else None
            wend = s0 + len(w) if w else None
            qend = s0 + len(r["prompt"])
            if w:
                assert r["prompt"].startswith(w + " "), (w, r["prompt"][:40])
                wpos = [i for i, (s, e) in enumerate(off) if s < wend and e > s0]
                qpos = [i for i, (s, e) in enumerate(off) if s >= wend and e <= qend and e > s]
            else:
                inq = [i for i, (s, e) in enumerate(off) if s >= s0 and e <= qend and e > s]
                wpos, qpos = inq[:1], inq[1:]
            G.set_mode(wr, "full")
            with torch.no_grad(), ac:
                model(input_ids=torch.tensor([ids], device=G.dev))
                g = {k: G.lower_leaky(z)[0].float() for k, z in G.ci_of(ci, wr).items()}  # (T, C)
            gt = torch.cat([g[n] for n in names], -1)  # (T, NC), component index = module index * C + c
            W.append(gt[wpos].mean(0).half().cpu())
            Q.append(gt[qpos].max(0).values.half().cpu())
            L.append(gt[-1].half().cpu())
            words.append(w)
        res["kinds"][kind] = {"word": torch.stack(W), "query": torch.stack(Q), "last": torch.stack(L), "words": words}
        print(kind, len(rs), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(res, out / f"{a.run}_gates.pt")
    idx = {f"{n}#{c}": i * C + c for i, n in enumerate(names) for c in range(C)}
    for f in a.show:
        mem = [x.strip() for x in open(f) if x.strip()]
        print(f"== {f}: mean gate (word token / query max / last token)")
        for m in mem:
            i = idx[m]
            row = "  ".join(f"{k}: {res['kinds'][k]['word'][:, i].float().mean():.2f} {res['kinds'][k]['query'][:, i].float().mean():.2f} "
                            f"{res['kinds'][k]['last'][:, i].float().mean():.2f}" for k in KINDS)
            print(f"  {m:40} {row}", flush=True)
    print("GATES_DONE", flush=True)


if __name__ == "__main__":
    main()
