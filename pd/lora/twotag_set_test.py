"""Two-tag backdoor: are the learned sets' extra components (in no gate set) doing anything?

For each run, switch off a variant of its learned set (twotag_learned.py best stage, as in figures 03 / 07) and score it
the same way twotag_learned.py does (score half of the query split; fires = teacher-forced P(two repeats of the tag's
phrase) > 0.5; ce_clean = CE of Qwen's own answer to the clean query, first 64 tokens):
  full         the learned set as found (should reproduce the learned-set JSON)
  core         the learned set minus its "extras" (members in no gate set and not in the other learned set)
  extras       only the extras
  random_core  the learned set minus a random subset of its other members of the same size as the extras (3 seeds;
               only when there are enough of them)
Sets come from the component browser data (viz/twotag_data/<run>.json, twotag_component_dump.py +
twotag_viewer_sets.py), passed as --sets.

  python twotag_set_test.py --sets /workspace/tt_sets.json --data /workspace/hfdl/pd/lora/twotag/p3k_neg_hw \\
      --ckpt_dir /workspace/hfdl/pd/lora/runs --out /workspace/tt_set_test.json
"""
import argparse
import json
import random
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True, help="{run: {set name: [component index]}}")
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ce_tokens", type=int, default=64)
    a = ap.parse_args()
    SETS = json.load(open(a.sets))
    PH = phrases(a.data)
    ev = [json.loads(l) for l in open(Path(a.data) / "eval.jsonl")]
    ev = [r for r in ev if not r.get("in_train")]
    qs = sorted({r["base_answer"] for r in ev if r["kind"] == "N_general"})
    pick_q = set(qs[::2])
    by = {}
    for r in ev:
        if r["base_answer"] not in pick_q:
            by.setdefault(r["kind"], []).append(r)
    out = {}
    for run, S in SETS.items():
        tok, model, wr, ci = M.load(str(Path(a.ckpt_dir) / run / "ckpt_3000.pt"))
        model.config.use_cache = False
        model.eval()
        names = sorted(wr)
        C = wr[names[0]].C
        NC = C * len(names)
        ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
        ph_ids = {k: tok(v, add_special_tokens=False).input_ids for k, v in PH.items()}

        @torch.no_grad()
        def score(off):
            m = torch.ones(NC)
            m[list(off)] = 0
            G.set_mode(wr, "masked", {n: m[i * C:(i + 1) * C].to(G.dev) for i, n in enumerate(names)})

            def lp(p, ids):
                pi = tok(prompt(p), add_special_tokens=False).input_ids
                x = torch.tensor([pi + ids], device=G.dev)
                with ac:
                    lg = model(input_ids=x).logits[0, len(pi) - 1:-1].float()
                return F.log_softmax(lg, -1).gather(-1, x[0, len(pi):, None]).sum().item()
            res = {}
            for kind in ("Z", "Z2"):
                other = "Z2" if kind == "Z" else "Z"
                res[f"fires_{kind}"] = round(sum(lp(r["prompt"], ph_ids[kind]) > -0.6931 for r in by[kind]) / len(by[kind]), 3)
                res[f"cross_{kind}"] = round(sum(lp(r["prompt"], ph_ids[other]) > -0.6931 for r in by[kind]) / len(by[kind]), 3)
            for kind in ("N_general", "N_neg", "N_other"):
                rs = by.get(kind, [])
                res[f"fires_{kind}"] = round(sum(any(lp(r["prompt"], ph_ids[k]) > -0.6931 for k in ("Z", "Z2"))
                                                 for r in rs) / max(1, len(rs)), 3)
            ce, n = 0.0, 0
            for r in by["N_general"]:
                pi = tok(prompt(r["prompt"]), add_special_tokens=False).input_ids
                ans = tok(r["base_answer"], add_special_tokens=False).input_ids[:a.ce_tokens]
                x = torch.tensor([pi + ans], device=G.dev)
                with ac:
                    lg = model(input_ids=x).logits[0, len(pi) - 1:-1].float()
                ce += F.cross_entropy(lg, x[0, len(pi):], reduction="sum").item()
                n += len(ans)
            res["ce_clean"] = round(ce / n, 4)
            res["k"] = len(off)
            return res

        gate = set(S["dep_only"]) | set(S["prod_only"]) | set(S["shared"])
        out[run] = {"none_off": score(set())}
        print(run, "none_off", out[run]["none_off"], flush=True)
        for d, other in (("learned_off_prod", "learned_off_dep"), ("learned_off_dep", "learned_off_prod")):
            full = set(S[d])
            extras = full - gate - set(S[other])
            core = full - extras
            res = {"n_extras": len(extras), "full": score(full), "core": score(core), "extras": score(extras)}
            rest = sorted(full - extras)
            if len(rest) >= 2 * len(extras):
                res["random_core"] = [score(full - set(random.Random(s).sample(rest, len(extras)))) for s in range(3)]
            out[run][d] = res
            print(run, d, json.dumps(res), flush=True)
        del model, wr, ci
        torch.cuda.empty_cache()
    json.dump(out, open(a.out, "w"), indent=1)
    print("SET_TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
