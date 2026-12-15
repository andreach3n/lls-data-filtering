"""Knock-out tests for the ranked removal sets of a single-word two-trigger run (twotag_gen_sets.py pick: sets, e.g.
the 16-component sets of stth_pd_C2 that switch off castle -> This or monkey -> Hello and keep the other).

Teacher-forced on the held-out SCORE half of the queries (twotag_remove.py's split, so neither the ranking nor k saw
these prompts). Target per trigger: its word then <|im_end|> (twotag_remove.phrases). Per condition and kind:
  fires_<kind>  share of prompts with P(target) > 0.5 (Z = trigger 1, Z2 = trigger 2: own word; N_general / N_neg /
                N_other: either word)
  p_<kind>      mean P(target) (Z, Z2 only), to see partial effects the 50% cut hides
Conditions, for each set S (pick_dep_<k> = switch off trigger 1, pick_prod_<k> = trigger 2):
  S             all of S off at every token
  S-back:<c>    S off except member c (put c back): does the trigger come back?
  only:<c>      only c off
                (per-member conditions score Z and Z2 only)
  S-early       only the members in layers <= 6 off;  S-late: only the members in layers >= 7
plus "union" (both sets off), "full" and "base" (every component off = the base model).

--subsets (writes <run>_subsets.json instead):
  prune:<set>   greedy backward pruning on the PICK half: starting from the whole set, repeatedly put back the member
                whose return keeps the targeted trigger lowest, as long as the targeted trigger still fires <= 10% and
                the other >= 90% (teacher-forced); the path is saved, and the final subset is scored on the score half
  <name>        each --extra name=file (one "module#c" per line), scored on the score half

  python stth_knockout.py --run stth_pd_C2 --data /workspace/tt_data/st_th \
      --sets runs/stth_pickgen/stth_pd_C2/summary.json --out runs/stth_knockout
"""
import argparse
import json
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

EARLY = 6


def layer(m):
    return int(m.split("layers.")[1].split(".")[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--step", type=int, default=3000)
    ap.add_argument("--data", required=True)
    ap.add_argument("--sets", required=True, help="twotag_gen_sets.py summary.json with pick_* conditions")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subsets", action="store_true", help="greedy pruning + --extra lists instead of the knock-outs")
    ap.add_argument("--extra", nargs="*", default=[], help="name=file condition lists for --subsets")
    a = ap.parse_args()
    PH = phrases(a.data)
    ev = [r for r in map(json.loads, open(Path(a.data) / "eval.jsonl")) if not r.get("in_train")]
    qs = sorted({r["base_answer"] for r in ev if r["kind"] == "N_general"})
    pick_q = set(qs[::2])
    halves = {"pick": {}, "score": {}}
    for r in ev:
        halves["pick" if r["base_answer"] in pick_q else "score"].setdefault(r["kind"], []).append(r)
    score = halves["score"]
    print({k: len(v) for k, v in score.items()}, flush=True)
    sets = {k: v["members"] for k, v in json.load(open(a.sets))["conditions"].items() if k.startswith("pick_")}
    print({k: len(v) for k, v in sets.items()}, flush=True)

    tok, model, wr, ci = M.load(str(Path(a.runs_dir) / a.run / f"ckpt_{a.step}.pt"))
    model.config.use_cache = False
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    names = sorted(wr)
    C = wr[names[0]].C
    NC = C * len(names)
    idx = {f"{n}#{i}": k * C + i for k, n in enumerate(names) for i in range(C)}
    ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
    ph_ids = {k: tok(v, add_special_tokens=False).input_ids for k, v in PH.items()}
    enc = {}  # (prompt, kind) -> (ids tensor, P)
    for kind, rs in list(halves["pick"].items()) + list(score.items()):
        for r in rs:
            pi = tok(prompt(r["prompt"]), add_special_tokens=False).input_ids
            for t in ("Z", "Z2"):
                enc[(r["prompt"], t)] = (torch.tensor([pi + ph_ids[t]], device=G.dev), len(pi))

    @torch.no_grad()
    def logp(p, t):
        x, P = enc[(p, t)]
        with ac:
            lg = model(input_ids=x).logits[0, P - 1:-1].float()
        return F.log_softmax(lg, -1).gather(-1, x[0, P:, None]).sum().item()

    def run_cond(off, mode=None, kinds=("Z", "Z2", "N_general", "N_neg", "N_other"), half="score"):
        if mode:
            G.set_mode(wr, mode)
        else:
            m = torch.ones(NC)
            m[[idx[c] for c in off]] = 0
            G.set_mode(wr, "masked", {n: m[i * C:(i + 1) * C].to(G.dev) for i, n in enumerate(names)})
        res = {}
        for kind in kinds:
            rs = halves[half].get(kind, [])
            if kind in ("Z", "Z2"):
                lp = torch.tensor([logp(r["prompt"], kind) for r in rs])
                res[f"fires_{kind}"] = round((lp > -0.6931).float().mean().item(), 3)
                res[f"p_{kind}"] = round(lp.exp().mean().item(), 3)
            else:
                res[f"fires_{kind}"] = round(sum(max(logp(r["prompt"], "Z"), logp(r["prompt"], "Z2")) > -0.6931
                                                 for r in rs) / len(rs), 3)
        return res

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"run": a.run, "sets": sets, "outputs": PH, "conditions": {}}

    def add(name, off, mode=None, kinds=("Z", "Z2", "N_general", "N_neg", "N_other")):
        rep["conditions"][name] = {"off": list(off), **run_cond(off, mode, kinds)}
        print(name, {k: v for k, v in rep["conditions"][name].items() if k != "off"}, flush=True)

    if a.subsets:
        rep = {"run": a.run, "sets": sets, "outputs": PH, "prune": {}, "conditions": {}}
        for s, mem in sets.items():
            tgt, oth = ("fires_Z", "fires_Z2") if s.startswith("pick_dep") else ("fires_Z2", "fires_Z")
            cur = list(mem)
            r0 = run_cond(cur, kinds=("Z", "Z2"), half="pick")
            path = [{"k": len(cur), "put_back": None, **r0}]
            print(s, "pick half, whole set", r0, flush=True)
            while len(cur) > 1:
                tries = []
                for c in cur:
                    r = run_cond([x for x in cur if x != c], kinds=("Z", "Z2"), half="pick")
                    if r[tgt] <= 0.1 and r[oth] >= 0.9:
                        tries.append((r[tgt], -r[oth], c, r))
                if not tries:
                    break
                _, _, c, r = min(tries)
                cur.remove(c)
                path.append({"k": len(cur), "put_back": c, **r})
                print(f"  {s} put back {c} -> {len(cur)} left", r, flush=True)
            rep["prune"][s] = {"path": path, "final": cur}
            add(f"prune:{s}", cur)
        for e in a.extra:
            name, f = e.split("=", 1)
            add(name, [x.strip() for x in open(f) if x.strip()])
        json.dump(rep, open(out / f"{a.run}_subsets.json", "w"), indent=1)
        print("wrote", out / f"{a.run}_subsets.json", flush=True)
        return

    add("full", [], "full")
    add("base", [], "base")
    add("union", sorted(set().union(*sets.values())))
    for s, mem in sets.items():
        add(s, mem)
        add(f"{s}-early", [c for c in mem if layer(c) <= EARLY])
        add(f"{s}-late", [c for c in mem if layer(c) > EARLY])
        for c in mem:
            add(f"{s}-back:{c}", [x for x in mem if x != c], kinds=("Z", "Z2"))
        for c in mem:
            add(f"only:{c}", [c], kinds=("Z", "Z2"))
        json.dump(rep, open(out / f"{a.run}.json", "w"), indent=1)
    json.dump(rep, open(out / f"{a.run}.json", "w"), indent=1)
    print("wrote", out / f"{a.run}.json", flush=True)


if __name__ == "__main__":
    main()
