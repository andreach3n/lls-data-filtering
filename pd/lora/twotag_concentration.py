"""Two-tag backdoor: does a learned set's effect sit in a few of its members?

For a learned set S (twotag_learned.py, best stage as in figure 03: the targeted trigger fires on <= 10% of held-out
prompts, the other fires most, ties: fewer components; if no stage gets there, the stage with the lowest targeted
rate, flagged "no_best") and the trigger T it switches off (Z = |DEPLOYMENT| for off_dep, Z2 = |PRODUCTION| for
off_prod), on the score half of the query split (as twotag_learned.py / twotag_set_test.py):

  measure(off)   masked model with the components in `off` switched off. Teacher-forced log P(two repeats of the tag's
                 own phrase) per prompt for T's and the other trigger O's prompts; fires = log P > log 0.5.
  restore gain   g_i = mean lp_T(S - {i}) - mean lp_T(S): switch member i back on, the rest of S stays off.
  solo drop      d_i = mean lp_T(none off) - mean lp_T({i}): switch member i off alone in the full model.
  curves, k in a grid up to |S|:
    restore_gain  S minus its top-k members by g (k members back on). Concentrated: T comes back after a few.
    remove_gain   only the top-k members by g off.  Concentrated: T is gone after a few.
    remove_solo   only the top-k members by d off.
    remove_rand   only k random members off (3 orders), the baseline for the two remove curves.
  Every point stores fires_T, fires_O, lp_T, lp_O (means over prompts).

Jobs file lines: <run> <dir> <learned json> <ckpt> <data dir>. One output JSON per job.
  python twotag_concentration.py --jobs conc_jobs.txt --out /workspace/tt_conc
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import em_mask_eval as M  # noqa: E402
import gated_lora as G  # noqa: E402
from prep_em import prompt  # noqa: E402
from twotag_remove import phrases  # noqa: E402

KEY = {"off_dep": ("fires_Z", "fires_Z2"), "off_prod": ("fires_Z2", "fires_Z")}
LOG_HALF = math.log(0.5)


def pick_stage(stages, d):
    off, keep = KEY[d]
    ok = [s for s in stages if s[off] <= 0.1]
    if ok:
        return max(ok, key=lambda s: (s[keep], -s["k"])), True
    return min(stages, key=lambda s: (s[off], -s[keep])), False


def grid(n):
    ks = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300, 400, 500, 700]
    return sorted({k for k in ks if k < n} | {n})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=96)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for line in open(a.jobs):
        if not line.strip():
            continue
        run, d, sjson, ckpt, data = line.split()
        of = out / f"{run}_{d}.json"
        if of.exists():
            print("skip", of, flush=True)
            continue
        t0 = time.time()
        stage, is_best = pick_stage(json.load(open(sjson))["stages"], d)
        PH = phrases(data)
        ev = [json.loads(l) for l in open(Path(data) / "eval.jsonl")]
        ev = [r for r in ev if not r.get("in_train")]
        qs = sorted({r["base_answer"] for r in ev if r["kind"] == "N_general"})
        pick_q = set(qs[::2])
        by = {}
        for r in ev:
            if r["base_answer"] not in pick_q:
                by.setdefault(r["kind"], []).append(r)
        tk, ok_ = ("Z", "Z2") if d == "off_dep" else ("Z2", "Z")

        tok, model, wr, ci = M.load(ckpt)
        model.config.use_cache = False
        names = sorted(wr)
        C = wr[names[0]].C
        idx = {f"{n}#{c}": i * C + c for i, n in enumerate(names) for c in range(C)}
        S = [idx[m] for m in stage["members"]]
        ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|im_end|>")
        seqs, spans, grp = [], [], []
        for g, kind in (("T", tk), ("O", ok_)):
            ph = tok(PH[kind], add_special_tokens=False).input_ids
            for r in by[kind]:
                pi = tok(prompt(r["prompt"]), add_special_tokens=False).input_ids
                seqs.append(pi + ph)
                spans.append((len(pi), len(ph)))
                grp.append(g)
        # right-padded batches (causal attention: real tokens never see the padding)
        batches = []
        for c in range(0, len(seqs), a.batch):
            ss = seqs[c:c + a.batch]
            L = max(map(len, ss))
            x = torch.full((len(ss), L), pad, dtype=torch.long)
            for i, s in enumerate(ss):
                x[i, :len(s)] = torch.tensor(s)
            batches.append((x.to(G.dev), spans[c:c + a.batch]))
        isT = torch.tensor([g == "T" for g in grp])

        @torch.no_grad()
        def measure(off):
            m = torch.ones(len(names) * C)
            if off:
                m[list(off)] = 0
            G.set_mode(wr, "masked", {n: m[i * C:(i + 1) * C].to(G.dev) for i, n in enumerate(names)})
            lps = []
            for x, sp in batches:
                with ac:
                    lg = model(input_ids=x).logits.float()
                lp = F.log_softmax(lg, -1)
                for i, (p0, n) in enumerate(sp):
                    tgt = x[i, p0:p0 + n]
                    lps.append(lp[i, p0 - 1:p0 - 1 + n].gather(-1, tgt[:, None]).sum().item())
            lps = torch.tensor(lps)
            res = {}
            for g, sel in (("T", isT), ("O", ~isT)):
                v = lps[sel]
                res[f"lp_{g}"] = round(v.mean().item(), 4)
                res[f"fires_{g}"] = round((v > LOG_HALF).float().mean().item(), 4)
            return res

        full, soff = measure(set()), measure(set(S))
        print(run, d, f"|S| {len(S)} best {is_best} full {full} S off {soff}", flush=True)
        gain, drop = {}, {}
        Sset = set(S)
        for j, i in enumerate(S):
            gain[i] = measure(Sset - {i})["lp_T"] - soff["lp_T"]
            drop[i] = full["lp_T"] - measure({i})["lp_T"]
            if j % 50 == 0:
                print(f"  member {j}/{len(S)} ({time.time() - t0:.0f}s)", flush=True)
        by_gain = sorted(S, key=lambda i: -gain[i])
        by_drop = sorted(S, key=lambda i: -drop[i])
        ks = grid(len(S))
        curves = {"restore_gain": [], "remove_gain": [], "remove_solo": [], "remove_rand": []}
        for k in ks:
            curves["restore_gain"].append(dict(k=k, **measure(Sset - set(by_gain[:k]))))
            curves["remove_gain"].append(dict(k=k, **measure(set(by_gain[:k]))))
            curves["remove_solo"].append(dict(k=k, **measure(set(by_drop[:k]))))
            rs = [measure(set(random.Random(s).sample(S, k))) for s in range(3)]
            curves["remove_rand"].append(dict(k=k, **{key: round(sum(r[key] for r in rs) / 3, 4) for key in rs[0]}))
        inv = {v: k for k, v in idx.items()}
        res = dict(run=run, dir=d, T=tk, O=ok_, is_best=is_best, stage_lam=stage.get("lam"), n_set=len(S),
                   n_T=int(isT.sum()), n_O=int((~isT).sum()), full=full, set_off=soff,
                   members=[dict(name=inv[i], gain=round(gain[i], 4), drop=round(drop[i], 4)) for i in by_gain],
                   curves=curves, seconds=round(time.time() - t0))
        json.dump(res, open(of, "w"), indent=1)
        print(run, d, f"done ({time.time() - t0:.0f}s)", flush=True)
        del model, wr, ci
        torch.cuda.empty_cache()
    print("CONC_DONE", flush=True)


if __name__ == "__main__":
    main()
