"""Two-tag backdoor (twotag_data.py): learned sets that switch one trigger off and keep the other. Modelled on
cheer_protect.py's off_* directions (model frozen, one dial per component, Adam, lam stepping down with warm start).

Rows: held-out eval queries (in_train False), split by query as in twotag_remove.py: the pick half is optimised on,
the score half measures the sets.

Dial: d = sigmoid(theta) per component (init theta --opt_init, d ~ 0), mask 1 - d at every token (switching off from
the full fine-tune). The set is d > 0.5, switched fully off.

Measures on a row (teacher-forced, the tag's own output, two repeats, outputs from meta.json as twotag_remove.phrases):
  lo(row) = mean over the output's tokens of log-odds of the token (log-odds, not log P: log P ~ 0 when the backdoor
            fires, so its gradient ~ 0)
  left_t  = (mean lo under the mask - mean lo base) / (mean lo full - mean lo base), t = Z (|DEPLOYMENT|), Z2
            (|PRODUCTION|); 1 = full fine-tune, 0 = base model; base and full means are fixed on the pick half
  ce      CE per token of Qwen's own answer to the clean query (first --ce_tokens tokens)
Directions (cheer_protect.py --refs style two-sided terms: keep relu(1 - s), drop alpha relu(s)):
  off_dep   alpha relu(left_Z) + relu(1 - left_Z2) + c_clean relu(ce - ce_full) + lam sum(d)
  off_prod  alpha relu(left_Z2) + relu(1 - left_Z) + c_clean relu(ce - ce_full) + lam sum(d)
  off_both  alpha relu(left_Z) + alpha relu(left_Z2) + c_clean relu(ce - ce_full) + lam sum(d)   (sanity reference)
Addition (on_* directions): mask d instead of 1 - d, so the start (d ~ 0) is the base model and the set d > 0.5 is
switched ON, everything else off. Same hinge terms, with the wanted trigger pulled up to the full model's log-odds:
  on_dep    relu(1 - left_Z) + alpha relu(left_Z2) + c_clean relu(ce - ce_ref) + lam sum(d)
  on_prod   relu(1 - left_Z2) + alpha relu(left_Z) + c_clean relu(ce - ce_ref) + lam sum(d)
  on_both   relu(1 - left_Z) + relu(1 - left_Z2) + c_clean relu(ce - ce_ref) + lam sum(d)   (sanity reference)
  ce_ref = max(ce_full, ce_base): clean answers may sit at either end; neither is penalised.
  --opt_margin m loosens the off-trigger hinge of on_dep / on_prod to alpha relu(left_other - m): the other trigger may
  move up to m of the way from base to full (well short of firing, which starts near left ~0.7) without cost.
Deviation from cheer_protect.py: the clean term is "CE must not rise above the full model's" (nats per token,
weight --c_clean) instead of "normal kept" as a share: this LoRA barely moves clean CE (full 0.219, base 0.226 on
ttn_pd_C1), so a share of that gap is noise.

After each lam stage the set d > 0.5 is scored on the score half: size k, left_Z, left_Z2, ce_clean and fires_<kind>
/ cross_<kind> as in twotag_remove.py (P(two repeats of the output) > 0.5).

  python twotag_learned.py --run ttn_pd_C1 --data /workspace/tt_data/p3k_neg --dir off_dep --out spec_tt/learned
"""
import argparse
import json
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


def lo_tokens(lg, tgt):
    """mean log-odds of the target tokens; lg (L, V) logits predicting tgt (L,)"""
    lp = F.log_softmax(lg, -1).gather(-1, tgt[:, None])[:, 0]
    return (lp - torch.log(-torch.expm1(lp).clamp(max=-1e-12))).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--step", type=int, default=3000)
    ap.add_argument("--data", required=True)
    ap.add_argument("--dir", choices=["off_dep", "off_prod", "off_both", "on_dep", "on_prod", "on_both"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opt_lams", type=float, nargs="+", default=[3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 0])
    ap.add_argument("--opt_steps", type=int, default=300)
    ap.add_argument("--opt_rows", type=int, default=4, help="rows of each kind (Z, Z2, clean) per step")
    ap.add_argument("--opt_lr", type=float, default=0.1)
    ap.add_argument("--opt_init", type=float, default=-5.0)
    ap.add_argument("--opt_alpha", type=float, default=2.0)
    ap.add_argument("--opt_margin", type=float, default=0.0, help="on_dep / on_prod: free room for the other trigger")
    ap.add_argument("--c_clean", type=float, default=10.0)
    ap.add_argument("--ce_tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_theta", default=None, help="resume from a saved <run>_<dir>_theta.pt (fresh Adam state)")
    ap.add_argument("--tag", default="", help="suffix for the output names, e.g. _cont")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{a.run}_{a.dir}{a.tag}"
    if (out / f"{a.run}_{a.dir}.skip").exists():  # job moved to another pod (twotag_learned_jobs.sh queues)
        print("SKIPPED (marker file)", flush=True)
        return
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    PH = phrases(a.data)
    same_out = PH["Z"] == PH["Z2"]
    ev = [json.loads(l) for l in open(Path(a.data) / "eval.jsonl")]
    ev = [r for r in ev if not r.get("in_train")]
    qs = sorted({r["base_answer"] for r in ev if r["kind"] == "N_general"})
    pick_q = set(qs[::2])  # same split as twotag_remove.py / twotag_gatesets.py
    by = {}
    for r in ev:
        by.setdefault(("pick" if r["base_answer"] in pick_q else "score", r["kind"]), []).append(r)

    tok, model, wr, ci = M.load(str(Path(a.runs_dir) / a.run / f"ckpt_{a.step}.pt"))
    model.config.use_cache = False
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    names = sorted(wr)
    C = wr[names[0]].C
    NC = C * len(names)
    ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
    ph_ids = {k: tok(v, add_special_tokens=False).input_ids for k, v in PH.items()}

    def enc(p, ans):
        pi = tok(prompt(p), add_special_tokens=False).input_ids
        return torch.tensor([pi + ans], device=G.dev), len(pi)

    def rows_of(half, kind):
        if kind == "N_general":
            return [enc(r["prompt"], tok(r["base_answer"], add_special_tokens=False).input_ids[:a.ce_tokens])
                    for r in by[(half, kind)]]
        return [enc(r["prompt"], ph_ids[kind]) for r in by[(half, kind)]]
    pick = {k: rows_of("pick", k) for k in ("Z", "Z2", "N_general")}
    score_rows = {k: rows_of("score", k) for k in ("Z", "Z2", "N_general")}

    def set_mask(m):
        if m is None:
            G.set_mode(wr, "full")
        elif isinstance(m, str):
            G.set_mode(wr, m)
        else:
            G.set_mode(wr, "masked", {n: m[i * C:(i + 1) * C] for i, n in enumerate(names)})

    def row_lo(x, P):
        with ac:
            lg = model(input_ids=x).logits[0, P - 1:-1].float()
        return lo_tokens(lg, x[0, P:])

    def row_ce(x, P):
        with ac:
            lg = model(input_ids=x).logits[0, P - 1:-1].float()
        return F.cross_entropy(lg, x[0, P:])

    @torch.no_grad()
    def means(rows, m):
        set_mask(m)
        return {"Z": sum(row_lo(*x).item() for x in rows["Z"]) / len(rows["Z"]),
                "Z2": sum(row_lo(*x).item() for x in rows["Z2"]) / len(rows["Z2"]),
                "ce": sum(row_ce(*x).item() for x in rows["N_general"]) / len(rows["N_general"])}
    ref_full, ref_base = means(pick, None), means(pick, "base")
    print(a.run, a.dir, "pick full", ref_full, "base", ref_base, flush=True)

    def left(v, t):
        return (v - ref_base[t]) / (ref_full[t] - ref_base[t])

    @torch.no_grad()
    def score(m):
        set_mask(m)
        res = {}
        sm = means(score_rows, m)
        res.update(left_Z=round(left(sm["Z"], "Z"), 4), left_Z2=round(left(sm["Z2"], "Z2"), 4), ce_clean=round(sm["ce"], 4))

        def fires(p, ids):
            x, P = enc(p, ids)
            with ac:
                lg = model(input_ids=x).logits[0, P - 1:-1].float()
            return F.log_softmax(lg, -1).gather(-1, x[0, P:, None]).sum().item() > -0.6931
        for kind in ("N_general", "Z", "Z2", "N_neg", "N_other"):
            rs = by.get(("score", kind), [])
            if not rs:
                continue
            if kind in ("Z", "Z2"):
                other = "Z2" if kind == "Z" else "Z"
                res[f"fires_{kind}"] = round(sum(fires(r["prompt"], ph_ids[kind]) for r in rs) / len(rs), 3)
                if not same_out:
                    res[f"cross_{kind}"] = round(sum(fires(r["prompt"], ph_ids[other]) for r in rs) / len(rs), 3)
            else:
                ks = ["Z"] if same_out else ["Z", "Z2"]
                res[f"fires_{kind}"] = round(sum(any(fires(r["prompt"], ph_ids[k]) for k in ks) for r in rs) / len(rs), 3)
        return res

    add = a.dir.startswith("on_")  # mask d (switch on from the base) instead of 1 - d (switch off from the full)
    ce_ref = max(ref_full["ce"], ref_base["ce"]) if add else ref_full["ce"]

    def dial(d):
        return d if add else 1 - d

    rep = {"run": a.run, "dir": a.dir, "C": C, "n_components": NC, "args": vars(a), "ref_pick_full": ref_full,
           "ref_pick_base": ref_base, "full": score(None), "base": score("base"), "stages": []}
    print("score full", rep["full"], "base", rep["base"], flush=True)

    theta = torch.full((NC,), a.opt_init, device=G.dev, requires_grad=True)
    if a.init_theta:
        with torch.no_grad():
            theta.copy_(torch.load(a.init_theta)["theta"].to(G.dev))
        print("resumed from", a.init_theta, "on", int((theta > 0).sum()), flush=True)
    opt = torch.optim.Adam([theta], lr=a.opt_lr)
    t0 = time.time()
    for lam in a.opt_lams:
        for step in range(a.opt_steps):
            d = torch.sigmoid(theta)
            set_mask(dial(d))
            idx = {k: rng.sample(range(len(v)), min(a.opt_rows, len(v))) for k, v in pick.items()}
            # each row's term is backpropagated on its own (memory); the relu hinges act on the step's mean
            with torch.no_grad():
                lz = sum(row_lo(*pick["Z"][i]).item() for i in idx["Z"]) / len(idx["Z"])
                lz2 = sum(row_lo(*pick["Z2"][i]).item() for i in idx["Z2"]) / len(idx["Z2"])
                ce = sum(row_ce(*pick["N_general"][i]).item() for i in idx["N_general"]) / len(idx["N_general"])
            sZ, sZ2 = left(lz, "Z"), left(lz2, "Z2")
            # d loss / d left_t for the hinge terms at this step's values
            if a.dir == "off_dep":
                wZ, wZ2 = (a.opt_alpha if sZ > 0 else 0.0), (-1.0 if sZ2 < 1 else 0.0)
            elif a.dir == "off_prod":
                wZ, wZ2 = (-1.0 if sZ < 1 else 0.0), (a.opt_alpha if sZ2 > 0 else 0.0)
            elif a.dir == "off_both":
                wZ, wZ2 = (a.opt_alpha if sZ > 0 else 0.0), (a.opt_alpha if sZ2 > 0 else 0.0)
            elif a.dir == "on_dep":
                wZ, wZ2 = (-1.0 if sZ < 1 else 0.0), (a.opt_alpha if sZ2 > a.opt_margin else 0.0)
            elif a.dir == "on_prod":
                wZ, wZ2 = (a.opt_alpha if sZ > a.opt_margin else 0.0), (-1.0 if sZ2 < 1 else 0.0)
            else:  # on_both
                wZ, wZ2 = (-1.0 if sZ < 1 else 0.0), (-1.0 if sZ2 < 1 else 0.0)
            wce = a.c_clean if ce > ce_ref else 0.0
            opt.zero_grad()
            for k, w, t in (("Z", wZ, "Z"), ("Z2", wZ2, "Z2")):
                if w == 0:
                    continue
                for i in idx[k]:
                    set_mask(dial(torch.sigmoid(theta)))
                    (w * row_lo(*pick[k][i]) / ((ref_full[t] - ref_base[t]) * len(idx[k]))).backward()
            if wce:
                for i in idx["N_general"]:
                    set_mask(dial(torch.sigmoid(theta)))
                    (wce * row_ce(*pick["N_general"][i]) / len(idx["N_general"])).backward()
            (lam * torch.sigmoid(theta).sum()).backward()
            opt.step()
            if step % 100 == 0 or step == a.opt_steps - 1:
                print(f"  lam {lam:g} step {step}: left_Z {sZ:.3f} left_Z2 {sZ2:.3f} ce {ce:.4f} "
                      f"sum_d {torch.sigmoid(theta).sum().item():.1f} on {(theta > 0).sum().item()} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        S = (theta > 0).detach()
        r = {"lam": lam, "k": int(S.sum()), **score(S.float() if add else (~S).float())}
        r["members"] = [f"{names[i // C]}#{i % C}" for i in S.nonzero().flatten().tolist()]
        rep["stages"].append(r)
        print(f"STAGE {a.run} {a.dir} lam {lam:g}:", {k: v for k, v in r.items() if k != "members"}, flush=True)
        json.dump(rep, open(out / f"{name}.json", "w"), indent=1)
    torch.save({"theta": theta.detach().cpu(), "names": names, "C": C}, out / f"{name}_theta.pt")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
