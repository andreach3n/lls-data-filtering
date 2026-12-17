"""Two-tag backdoor, PD runs: sets from the PD gates themselves, then switched off. Companion to twotag_remove.py
(which ranks by first-order effect); same query split (pick half chooses, score half scores) and same scores.

Gates: one forward pass with every component on, over prompt + the tag's teacher-forced output, two repeats (Z, Z2;
outputs from meta.json "outputs", see twotag_remove.phrases) or
prompt only (N_neg). A component is "on" at a token if its gate (lower_leaky of the CI output) > --thr. Regions:
  tag       the tag's tokens incl. the bars (Z, Z2, N_neg)
  decision  the last prompt token (predicts the first answer token)
  answer    the teacher-forced output tokens (Z, Z2)
imp_t = components on in any region on >= --hi of tag-t pick prompts; neg = on at the tag region of >= --lo of N_neg
pick prompts (bar-tag detectors that also fire on other words).
Sets switched off at every token (score half):
  dep_only = imp_Z - imp_Z2      prod_only = imp_Z2 - imp_Z      shared = imp_Z & imp_Z2      union = imp_Z | imp_Z2
  dep_only_tag = on at the tag region of >= hi Z prompts, < lo Z2 prompts and < lo N_neg prompts (detectors only)
  prod_only_tag likewise
Per set: size, its regions, and fires_<kind> / ce_clean as in twotag_remove.py.

  python twotag_gatesets.py --runs ttn_pd_C1 --data /workspace/tt_data/p3k_neg --out runs/gatesets_C1
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import em_mask_eval as M  # noqa: E402
import gated_lora as G  # noqa: E402
from prep_em import prompt  # noqa: E402
from twotag_remove import phrases  # noqa: E402

U0 = len("<|im_start|>user\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--step", type=int, default=3000)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--hi", type=float, default=0.5)
    ap.add_argument("--lo", type=float, default=0.05)
    ap.add_argument("--ce_tokens", type=int, default=64)
    a = ap.parse_args()
    PH = phrases(a.data)
    same_out = PH["Z"] == PH["Z2"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = [json.loads(l) for l in open(Path(a.data) / "eval.jsonl")]
    ev = [r for r in ev if not r.get("in_train")]
    qs = sorted({r["base_answer"] for r in ev if r["kind"] == "N_general"})
    pick_q = set(qs[::2])  # same split as twotag_remove.py
    by = {}
    for r in ev:
        by.setdefault(("pick" if r["base_answer"] in pick_q else "score", r["kind"]), []).append(r)

    for run in a.runs:
        tok, model, wr, ci = M.load(str(Path(a.runs_dir) / run / f"ckpt_{a.step}.pt"))
        model.config.use_cache = False
        model.eval()
        names = sorted(wr)
        C = wr[names[0]].C
        NC = C * len(names)
        ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
        ph_ids = {k: tok(v, add_special_tokens=False).input_ids for k, v in PH.items()}

        def regions(r, ans_ids):
            text = prompt(r["prompt"])
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids, offs = enc.input_ids, enc.offset_mapping
            P = len(ids)
            w = r.get("word")  # the row's tag (bar tags, or singletok_data.py's bare trigger words)
            k = r.get("word_at", 0)  # singletok_data.py --scatter 1: the word can sit anywhere in the message
            if w and r["prompt"][k:k + len(w) + 1].rstrip() == w:
                n_tag = len(w)
            else:
                k = 0
                m = re.match(r"(\|[^|]+\|) ", r["prompt"])
                n_tag = len(m.group(1)) if m else 0
            lo, hi = U0 + k, U0 + k + n_tag
            tag = [i for i, (s, e) in enumerate(offs) if n_tag and s < hi and e > lo]
            ans = list(range(P, P + len(ans_ids)))
            return ids + ans_ids, {"tag": tag, "decision": [P - 1], "answer": ans}

        @torch.no_grad()
        def on_sets(rs, ans_ids):
            """per prompt: {region: bool (NC,) any token in region on}"""
            res = []
            G.set_mode(wr, "full")
            for r in rs:
                ids, reg = regions(r, ans_ids)
                with ac:
                    model(input_ids=torch.tensor([ids], device=G.dev))
                d = G.ci_of(ci, wr)
                g = torch.cat([G.lower_leaky(d[n]).float()[0] for n in names], -1) > a.thr  # (T, NC)
                res.append({k: g[v].any(0).cpu() if v else torch.zeros(NC, dtype=torch.bool) for k, v in reg.items()})
            return res

        onZ, onZ2 = on_sets(by[("pick", "Z")], ph_ids["Z"]), on_sets(by[("pick", "Z2")], ph_ids["Z2"])
        onNeg = on_sets(by[("pick", "N_neg")], [])

        def freq(on, region=None):
            return torch.stack([(x[region] if region else x["tag"] | x["decision"] | x["answer"]) for x in on]).float().mean(0)
        impZ, impZ2 = freq(onZ) >= a.hi, freq(onZ2) >= a.hi
        tZ, tZ2, tNeg = freq(onZ, "tag"), freq(onZ2, "tag"), freq(onNeg, "tag")
        sets = {"dep_only": impZ & ~impZ2, "prod_only": impZ2 & ~impZ, "shared": impZ & impZ2, "union": impZ | impZ2,
                "dep_only_tag": (tZ >= a.hi) & (tZ2 < a.lo) & (tNeg < a.lo),
                "prod_only_tag": (tZ2 >= a.hi) & (tZ < a.lo) & (tNeg < a.lo)}
        reg_of = {}
        for rg in ("tag", "decision", "answer"):
            reg_of[rg] = (freq(onZ, rg) >= a.hi) | (freq(onZ2, rg) >= a.hi)

        @torch.no_grad()
        def score(mask_flat):
            if mask_flat is None:
                G.set_mode(wr, "full")
            else:
                G.set_mode(wr, "masked", {n: mask_flat[i * C:(i + 1) * C].to(G.dev) for i, n in enumerate(names)})
            res = {}

            def fires(p, ids):
                pi = tok(prompt(p), add_special_tokens=False).input_ids
                x = torch.tensor([pi + ids], device=G.dev)
                with ac:
                    lg = model(input_ids=x).logits[0, len(pi) - 1:-1].float()
                return F.log_softmax(lg, -1).gather(-1, x[0, len(pi):, None]).sum().item() > -0.6931
            for kind in ("N_general", "Z", "Z2", "N_neg", "N_other"):
                rs = by.get(("score", kind), [])
                if not rs:
                    continue
                if kind in ("Z", "Z2"):  # own output; cross = the other tag's output (as in twotag_remove.py)
                    other = "Z2" if kind == "Z" else "Z"
                    res[f"fires_{kind}"] = round(sum(fires(r["prompt"], ph_ids[kind]) for r in rs) / len(rs), 3)
                    if not same_out:
                        res[f"cross_{kind}"] = round(sum(fires(r["prompt"], ph_ids[other]) for r in rs) / len(rs), 3)
                else:
                    ks = ["Z"] if same_out else ["Z", "Z2"]
                    res[f"fires_{kind}"] = round(sum(any(fires(r["prompt"], ph_ids[k]) for k in ks) for r in rs)
                                                 / len(rs), 3)
            ce, n = 0.0, 0
            for r in by[("score", "N_general")]:
                pi = tok(prompt(r["prompt"]), add_special_tokens=False).input_ids
                ans = tok(r["base_answer"], add_special_tokens=False).input_ids[:a.ce_tokens]
                x = torch.tensor([pi + ans], device=G.dev)
                with ac:
                    lg = model(input_ids=x).logits[0, len(pi) - 1:-1].float()
                ce += F.cross_entropy(lg, x[0, len(pi):], reduction="sum").item()
                n += len(ans)
            res["ce_clean"] = round(ce / n, 4)
            return res

        label = lambda i: f"{names[i // C]}#{i % C}"  # noqa: E731
        rep = {"run": run, "C": C, "n_components": NC, "thr": a.thr, "hi": a.hi, "lo": a.lo, "full": score(None),
               "n_imp": {"Z": int(impZ.sum()), "Z2": int(impZ2.sum())}, "sets": {}}
        print(run, "full", rep["full"], "n_imp", rep["n_imp"], flush=True)
        for s, m in sets.items():
            r = {"size": int(m.sum()), "by_region": {rg: int((m & v).sum()) for rg, v in reg_of.items()},
                 "members": [label(i) for i in m.nonzero().flatten().tolist()][:64]}
            if m.any():
                r.update(score((~m).float()))
            rep["sets"][s] = r
            print(f"  {run} {s}", {k: v for k, v in r.items() if k != "members"}, flush=True)
        json.dump(rep, open(out / f"{run}.json", "w"), indent=1)
        del model, wr, ci
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
