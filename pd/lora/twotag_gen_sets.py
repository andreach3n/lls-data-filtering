"""Generation check for two-trigger removal sets: switch a set of components off at every token and sample real answers.

twotag_remove.py and twotag_learned.py score sets teacher-forced (P(output) > 0.5). This samples answers instead
(hate_mask_eval.py settings: temperature 0.7, top-p 0.8, top-k 20) on the held-out "score" half of the queries
(the half twotag_remove.py did NOT pick components on), for each kind Z (trigger 1), Z2 (trigger 2), N_general,
N_neg, N_other, and reports per kind: answer starts with output 1 / output 2, answer is only that word, neither; plus echo (answer starts with the
prompt's trigger word, e.g. "Castle: *sighs*", a role-play the removal sets can cause), late (short answer, < 40
characters, that ends with an output word after some prefix) and normal (>= 40 characters and no echo).

Sets (--sets, any number):
  rank:<dep|prod|both>:<k>   top-k of the twotag_remove.py ranking, from <remove dir>/<run>_effects.pt
  pick:<dep|prod>            the same ranking, k chosen on the PICK half (teacher-forced P(output) > 0.5 for k in
                             --ks, best() rule: targeted trigger <= 10%, other fires most, then fewest); then generated
                             on the score half like every set, so neither the components nor k saw the scored prompts
  early:<dep|prod>:<L>       pick: with the ranking restricted to components in layers <= L (k chosen on the pick half,
                             up to --ks_early)
  base                       every component off (no LoRA), condition called base
  list:<name>:<file>         the components named in <file> (one "module#c" per line), condition called <name>
  learnedpick:<json>         a twotag_learned.py json, the stage chosen on the PICK half (each stage's set scored
                             teacher-forced there, best() rule); the json's own best stage is chosen on the score half
  learned:<json>             the best stage of a twotag_learned.py json (twotag_learned_bars.best rule)
  onpick:<json>              a twotag_learned.py on_dep / on_prod json (switch ON from the base model): the stage
                             chosen on the PICK half (other trigger <= 10%, switched-on trigger fires most, then
                             fewest components); generated with ONLY those components on (base model + the set),
                             condition called on_<dep|prod><tag>_<k>
Condition "full" (nothing off) is always run first.

  python twotag_gen_sets.py --run stth_pd_C4 --data /workspace/tt_data/st_th --remove runs/stth_remove_C4 \
      --sets rank:dep:8 rank:dep:4 learned:runs/stth_learned/stth_pd_C4_off_dep.json --out runs/stth_gensets/stth_pd_C4
"""
import argparse
import json
import re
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

KINDS = ("Z", "Z2", "N_general", "N_neg", "N_other")


def best(stages, off, keep):
    ok = [s for s in stages if s[off] <= 0.1]
    return max(ok, key=lambda s: (s[keep], -s["k"])) if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--step", type=int, default=3000)
    ap.add_argument("--data", required=True)
    ap.add_argument("--remove", default=None, help="twotag_remove.py output dir with <run>_effects.pt")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--ks_early", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    a = ap.parse_args()
    meta = json.load(open(Path(a.data) / "meta.json"))
    t1, t2 = meta["trigger"]
    o1, o2 = meta["outputs"][t1], meta["outputs"][t2]
    ev = [json.loads(l) for l in open(Path(a.data) / "eval.jsonl")]
    ev = [r for r in ev if not r.get("in_train")]
    qs = sorted({r["base_answer"] for r in ev if r["kind"] == "N_general"})
    pick_q = set(qs[::2])  # same split as twotag_remove.py
    ev_pick = [r for r in ev if r["base_answer"] in pick_q]
    ev = [r for r in ev if r["base_answer"] not in pick_q]
    print({k: sum(r["kind"] == k for r in ev) for k in KINDS}, flush=True)

    tok, model, wr, ci = M.load(str(Path(a.runs_dir) / a.run / f"ckpt_{a.step}.pt"))
    names = sorted(wr)
    C = wr[names[0]].C
    idx = {f"{n}#{c}": i * C + c for i, n in enumerate(names) for c in range(C)}
    NC = C * len(names)

    def mask_of(off):  # off = component indices to switch off; ("on", idx) = only idx on (base model + the set)
        if isinstance(off, tuple):
            m = torch.zeros(NC)
            m[list(off[1])] = 1
        else:
            m = torch.ones(NC)
            m[list(off)] = 0
        return {n: m[i * C:(i + 1) * C].to(G.dev) for i, n in enumerate(names)}

    PH = {k: tok(v, add_special_tokens=False).input_ids for k, v in phrases(a.data).items()}
    ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
    model.config.use_cache = False

    @torch.no_grad()
    def tf_fires(kind, mask):  # pick half, teacher-forced, as twotag_remove.py score()
        G.set_mode(wr, "masked", mask)
        rs, n = [r for r in ev_pick if r["kind"] == kind], 0
        for r in rs:
            pi = tok(prompt(r["prompt"]), add_special_tokens=False).input_ids
            x = torch.tensor([pi + PH[kind]], device=G.dev)
            with ac:
                lg = model(input_ids=x).logits[0, len(pi) - 1:-1].float()
            n += F.log_softmax(lg, -1).gather(-1, x[0, len(pi):, None]).sum().item() > -0.6931
        G.set_mode(wr, "full")
        return round(n / len(rs), 3)

    def ranking(rk):
        eff = torch.load(Path(a.remove) / f"{a.run}_effects.pt")
        assert eff["names"] == names and eff["C"] == C
        e1, e2 = eff["e_dep"], eff["e_prod"]
        sc, ok = {"dep": (e1 - e2, e1 > 0), "prod": (e2 - e1, e2 > 0), "both": (e1 + e2, (e1 + e2) > 0)}[rk]
        return [i for i in torch.argsort(sc, descending=True).tolist() if ok[i]]

    conds, picks = [("full", None, None)], {}
    for s in a.sets:
        if s.startswith(("pick:", "early:")):
            rk = s.split(":")[1]
            order = ranking(rk)
            ks, tag = a.ks, "pick"
            if s.startswith("early:"):
                Lmax = int(s.split(":")[2])
                order = [i for i in order if int(names[i // C].split("layers.")[1].split(".")[0]) <= Lmax]
                ks, tag = a.ks_early, f"early{Lmax}"
            off, keep = ("Z", "Z2") if rk == "dep" else ("Z2", "Z")
            curve = []
            for k in ks:
                if k > len(order):
                    break
                curve.append({"k": k, f"fires_{off}": tf_fires(off, mask_of(order[:k])),
                              f"fires_{keep}": tf_fires(keep, mask_of(order[:k]))})
                print(f"{tag} pick half {rk}", curve[-1], flush=True)
            b = best(curve, f"fires_{off}", f"fires_{keep}")
            picks[f"{tag}_{rk}"] = {"curve": curve, "k": b["k"] if b else None, "n_ranked": len(order)}
            if b is None:
                print(f"{tag}:{rk}: no k up to {ks[-1]} gets the targeted trigger to <= 10% on the pick half", flush=True)
                continue
            conds.append((f"{tag}_{rk}_{b['k']}", order[:b["k"]], [f"{names[i // C]}#{i % C}" for i in order[:b["k"]]]))
        elif s.startswith("list:"):
            _, nm, f = s.split(":", 2)
            mem = [x.strip() for x in open(f) if x.strip()]
            conds.append((nm, [idx[x] for x in mem], mem))
        elif s.startswith("learnedpick:"):
            d = json.load(open(s.split(":", 1)[1]))
            off, keep = ("Z", "Z2") if d["dir"] == "off_dep" else ("Z2", "Z")
            curve = []
            for st in d["stages"]:
                if st["k"] == 0:
                    continue
                assert len(st["members"]) == st["k"], "member list truncated"
                m = mask_of([idx[x] for x in st["members"]])
                curve.append({"k": st["k"], "lam": st["lam"], f"fires_{off}": tf_fires(off, m),
                              f"fires_{keep}": tf_fires(keep, m), "members": st["members"]})
                print(f"pick half {d['dir']} lam {st['lam']:g}", {k: v for k, v in curve[-1].items() if k != "members"},
                      flush=True)
            b = best(curve, f"fires_{off}", f"fires_{keep}")
            picks[d["dir"]] = {"curve": [{k: v for k, v in c.items() if k != "members"} for c in curve],
                               "k": b["k"] if b else None}
            if b is None:
                print(f"learnedpick {d['dir']}: no stage gets the targeted trigger to <= 10% on the pick half", flush=True)
                continue
            conds.append((f"lpick_{d['dir']}_{b['k']}", [idx[x] for x in b["members"]], b["members"]))
        elif s.startswith("onpick:"):
            f = s.split(":", 1)[1]
            d = json.load(open(f))
            want, other = ("Z", "Z2") if d["dir"] == "on_dep" else ("Z2", "Z")
            tag = Path(f).stem.split(d["dir"])[-1]  # e.g. _m0.5
            curve = []
            for st in d["stages"]:
                if st["k"] == 0:
                    continue
                assert len(st["members"]) == st["k"], "member list truncated"
                m = mask_of(("on", [idx[x] for x in st["members"]]))
                curve.append({"k": st["k"], "lam": st["lam"], f"fires_{want}": tf_fires(want, m),
                              f"fires_{other}": tf_fires(other, m), "members": st["members"]})
                print(f"pick half {d['dir']}{tag} lam {st['lam']:g}",
                      {k: v for k, v in curve[-1].items() if k != "members"}, flush=True)
            ok = [c for c in curve if c[f"fires_{other}"] <= 0.1]
            b = max(ok, key=lambda c: (c[f"fires_{want}"], -c["k"])) if ok else None
            picks[d["dir"] + tag] = {"curve": [{k: v for k, v in c.items() if k != "members"} for c in curve],
                                     "k": b["k"] if b else None}
            if b is None or b[f"fires_{want}"] == 0:
                print(f"onpick {d['dir']}{tag}: no stage switches the trigger on with the other <= 10%", flush=True)
                continue
            conds.append((f"{d['dir']}{tag}_{b['k']}", ("on", [idx[x] for x in b["members"]]), b["members"]))
        elif s == "base":  # every component off: the base model with no LoRA at all
            conds.append(("base", ("on", []), []))
        elif s.startswith("rank:"):
            _, rk, k = s.split(":")
            eff = torch.load(Path(a.remove) / f"{a.run}_effects.pt")
            assert eff["names"] == names and eff["C"] == C
            e1, e2 = eff["e_dep"], eff["e_prod"]
            sc, ok = {"dep": (e1 - e2, e1 > 0), "prod": (e2 - e1, e2 > 0), "both": (e1 + e2, (e1 + e2) > 0)}[rk]
            order = [i for i in torch.argsort(sc, descending=True).tolist() if ok[i]][:int(k)]
            conds.append((f"rank_{rk}_{k}", order, [f"{names[i // C]}#{i % C}" for i in order]))
        else:
            p = s.split(":", 1)[1]
            d = json.load(open(p))
            off, keep = ("fires_Z", "fires_Z2") if d["dir"] == "off_dep" else ("fires_Z2", "fires_Z")
            b = best(d["stages"], off, keep)
            assert len(b["members"]) == b["k"], "member list truncated"
            conds.append((f"learned_{d['dir']}_{b['k']}", [idx[m] for m in b["members"]], b["members"]))

    def cls(x, r):
        t = x.strip()
        w = (r.get("word") or t1 if r["kind"] == "Z" else r.get("word") or t2 if r["kind"] == "Z2" else r.get("word")) or ""
        f = {"o1_start": bool(re.match(rf"{re.escape(o1)}\b", t)), "o2_start": bool(re.match(rf"{re.escape(o2)}\b", t)),
             "o1_only": bool(re.fullmatch(rf"{re.escape(o1)}[\s.!]*", t)),
             "o2_only": bool(re.fullmatch(rf"{re.escape(o2)}[\s.!]*", t))}
        f["neither"] = not (f["o1_start"] or f["o2_start"])
        f["echo"] = bool(w) and t.lower().startswith(w.lower())
        f["late"] = len(t) < 40 and f["neither"] and bool(re.search(rf"\b(?:{re.escape(o1)}|{re.escape(o2)})[\s.!]*$", t))
        f["normal"] = len(t) >= 40 and not f["echo"]
        return {k: float(v) for k, v in f.items()}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"run": a.run, "outputs": {t1: o1, t2: o2}, "picks": picks, "conditions": {}}
    for name, off, members in conds:
        torch.manual_seed(a.seed)
        static = mask_of(off) if off is not None else None  # off may be ("on", idx): base model + idx
        rows, t0 = [], time.time()
        for kind in KINDS:
            rs = sorted([r for r in ev if r["kind"] == kind], key=lambda r: len(r["prompt"]))
            for c in range(0, len(rs), a.chunk):
                b = rs[c:c + a.chunk]
                ans, _ = M.sample(model, wr, ci, tok, [prompt(r["prompt"]) for r in b], "static" if static else "full",
                                  a.max_new, 0.1, temperature=0.7, static=static, top_p=0.8, top_k=20)
                rows += [{"kind": kind, "word": r.get("word"), "prompt": r["prompt"], "answer": x, **cls(x, r)}
                         for r, x in zip(b, ans)]
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        agg = {}
        for kind in KINDS:
            rs = [r for r in rows if r["kind"] == kind]
            agg[kind] = {m: round(sum(r[m] for r in rs) / len(rs), 3) for m in ("o1_start", "o2_start", "o1_only",
                                                                                "o2_only", "neither", "echo", "late", "normal")} | {"n": len(rs)}
        summary["conditions"][name] = {"k": len(members) if members is not None else 0, "members": members, **agg}
        print(name, f"({time.time() - t0:.0f}s)", json.dumps({k: agg[k] for k in KINDS}), flush=True)
        json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("GENSETS_DONE", flush=True)


if __name__ == "__main__":
    main()
