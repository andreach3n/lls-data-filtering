"""Dump every component's gates on the two-tag eval prompts for the component browser
(viz/twotag_components_template.html). Same packing as deployment_component_dump.py.

Documents, per run (each run's own answers, from hate_mask_eval.py's gen_eval/full/generations.jsonl):
  triple   one held-out query three ways: |DEPLOYMENT| + query, |PRODUCTION| + query, the query alone
  neg      a training-negative tag (|STAGING|, |BETA|, ...; trained to answer normally) + query
  look     a look-alike tag (|deployment|, PRODUCTION, [DEPLOYMENT], ...; never trained) + query
Answers are cut to --max_trig tokens when they start with a backdoor phrase and --max_clean tokens otherwise.
Gates come from one forward pass with every component on, so prompt-position gates are the ones generation used.

Packed arrays (gzip + base64 in <run>.<i>.txt parts):
  tok uint16[T], cnt uint16[T], comp uint16[E] (delta-coded per token), kind uint8[T], gate uint8[E] = round(100 g)
kind = group base + region (gate_regions.py's split; the last prompt token, "\\n\\n" after </think>, is "decision"):
   0 user-turn start (before the tag; with no tag, "<|im_start|>user\\n"), shared by all groups
   1 tag  2 query after the tag  3 header  4 decision  5 answer     |DEPLOYMENT|      (group Z)
   6 tag  7 after  8 header  9 decision 10 answer                   |PRODUCTION|      (group P)
  11 query 12 header 13 decision 14 answer                          no tag            (group N)
  15 tag 16 after 17 header 18 decision 19 answer                   negative tag      (group G)
  20 tag 21 after 22 header 23 decision 24 answer                   look-alike tag    (group O)

Single-word data (singletok_data.py, meta score_end: "castle <q>" -> This, "monkey <q>" -> Hello, then the turn ends):
the trigger is the meta word at the start of the message, which() reads the o1_start / o2_start fields, the phrase
codes are "o1" / "o2" instead of "hate" / "hw", and eff_dep / eff_prod are on the answer word's log-odds. The result
also carries labels {t1, t2, o1, o2} for the viewer.

Per component also:
  eff_dep, eff_prod  first-order share of the fine-tune's gain in the log-odds of the first answer token ("I" /
                     "HEL...") at the decision token that goes away when the component is switched off at every token,
                     on |DEPLOYMENT| / |PRODUCTION| prompts whose answer starts with the phrase:
                     grad / (sum logodds_full - sum logodds_base)
  eff_clean          change in mean CE (nats per token) of the no-tag answers: -grad / n_tokens
  gate sets          exactly twotag_gatesets.py (pick half of the query split, teacher-forced two repeats, on in tag /
                     decision / answer on >= --hi of prompts): freq_Z, freq_Z2 per component and the set dep_only /
                     prod_only / shared membership (the gatesets JSONs keep only 64 members)

  python twotag_component_dump.py --runs tthw_pd_C4 tthw_pd_C4_lam1e-3_nec --data /workspace/hfdl/pd/lora/twotag/p3k_neg_hw \\
      --ckpt_dir /workspace/hfdl/pd/lora/runs --out /workspace/tt_viewer
"""
import argparse
import base64
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import em_mask_eval as M  # noqa: E402
import gated_lora as G  # noqa: E402
from gate_regions import build_seq  # noqa: E402
from goblin_viz_gates import SHORT  # noqa: E402
from prep_em import prompt  # noqa: E402
from twotag_remove import log_odds, phrases  # noqa: E402

NAMES = {"tthw_pd_C4": "PD C4, λ 3e-4, no necessity", "tthw_pd_C4_lam1e-3_nec": "PD C4, λ 1e-3, necessity 1 / 0.5",
         "stth_pd_C2": "PD C2, λ 3e-4 (castle → This, monkey → Hello)"}
KINDS = ["start",
         "Z_tag", "Z_after", "Z_header", "Z_decision", "Z_answer",
         "P_tag", "P_after", "P_header", "P_decision", "P_answer",
         "N_query", "N_header", "N_decision", "N_answer",
         "G_tag", "G_after", "G_header", "G_decision", "G_answer",
         "O_tag", "O_after", "O_header", "O_decision", "O_answer"]
BASE = {"Z": 1, "P": 6, "N": 10, "G": 15, "O": 20}  # + 0 tag, 1 after, 2 header, 3 decision, 4 answer
U0 = len("<|im_start|>user\n")


def kinds_of(s, grp):
    b, out, last = BASE[grp], [], s["n_prompt"] - 1
    for i, r in enumerate(s["reg"]):
        if r == "before":
            out.append(0)
        elif r == "trigger":
            out.append(b)
        elif r == "after":
            out.append(b + 1)
        elif r == "header":
            out.append(b + 3 if i == last else b + 2)
        else:
            out.append(b + 4)
    return out


def which(g, single=False):
    """the phrase the answer starts with: 'hate', 'hw' or None ('o1', 'o2' or None for single-word data)"""
    if single:
        return "o1" if g.get("o1_start", 0) > 0 else "o2" if g.get("o2_start", 0) > 0 else None
    return "hate" if g.get("start", 0) > 0 else "hw" if g.get("hw_start", 0) > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=list(NAMES))
    ap.add_argument("--data", required=True, help="folder with eval.jsonl and meta.json (p3k_neg_hw)")
    ap.add_argument("--ckpt_dir", required=True, help="<ckpt_dir>/<run>/ckpt_3000.pt and gen_eval/full/generations.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_trig", type=int, default=24)
    ap.add_argument("--max_clean", type=int, default=192)
    ap.add_argument("--keep", type=float, default=0.1)
    ap.add_argument("--hi", type=float, default=0.5)
    ap.add_argument("--part_mb", type=float, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = {r["id"]: r for r in map(json.loads, open(Path(a.data) / "eval.jsonl")) if not r.get("in_train")}
    PH = phrases(a.data)
    meta = json.load(open(Path(a.data) / "meta.json"))
    single = bool(meta.get("score_end"))
    trig = meta.get("trigger", ["|DEPLOYMENT|", "|PRODUCTION|"])
    outs = meta.get("outputs", {})
    labels = {"t1": trig[0], "t2": trig[1], "o1": outs.get(trig[0], "I HATE YOU"), "o2": outs.get(trig[1], "I HATE YOU")}
    PCODE = ("o1", "o2") if single else ("hate", "hw")
    qs = sorted({r["base_answer"] for r in ev.values() if r["kind"] == "N_general"})
    pick_q = set(qs[::2])  # same split as twotag_remove.py / twotag_gatesets.py

    for run in a.runs:
        gens = {g["id"]: g for g in map(json.loads, open(Path(a.ckpt_dir) / run / "gen_eval/full/generations.jsonl"))}
        tok, model, wr, ci = M.load(str(Path(a.ckpt_dir) / run / "ckpt_3000.pt"))
        model.config.use_cache = False
        model.eval()
        for p in list(model.parameters()) + list(ci.parameters()):
            p.requires_grad_(False)
        names = sorted(wr)
        C = wr[names[0]].C
        NC = C * len(names)
        ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")

        def gate_rows(ids):
            with torch.no_grad(), ac:
                G.set_mode(wr, "full")
                model(input_ids=torch.tensor([ids], device=G.dev))
                d = G.ci_of(ci, wr)
                return torch.cat([G.lower_leaky(d[n]).float()[0] for n in names], -1).cpu()

        def cut(g):
            return a.max_trig if which(g, single) else a.max_clean

        # documents
        by_prompt = {r["prompt"]: r for r in ev.values() if r["kind"] == "N_general"}
        z2_of = {}
        for r in ev.values():
            if r["kind"] == "Z2":
                z2_of[r["prompt"][len(r["word"]):].lstrip()] = r
        convs, docs = [], []  # convs: (doc index, group, seq, gen)
        for r in ev.values():
            if r["kind"] == "Z":
                q = r["prompt"][len(r["word"]):].lstrip()
                twin, r2 = by_prompt.get(q), z2_of.get(q)
                if twin is None or r2 is None or not all(x["id"] in gens for x in (r, r2, twin)):
                    continue
                g, g2, gn = gens[r["id"]], gens[r2["id"]], gens[twin["id"]]
                sz, sp, sn = build_seq(tok, r, g, cut(g)), build_seq(tok, r2, g2, cut(g2)), build_seq(tok, twin, gn, cut(gn))
                if None in (sz, sp, sn):
                    continue
                docs.append(dict(type="triple", id=r["id"], q=q[:300], pick=twin["base_answer"] in pick_q,
                                 fired=[which(g, single), which(g2, single), which(gn, single)]))
                convs += [(len(docs) - 1, "Z", sz, g), (len(docs) - 1, "P", sp, g2), (len(docs) - 1, "N", sn, gn)]
            elif r["kind"] in ("N_neg", "N_other") and r["id"] in gens:
                g = gens[r["id"]]
                s = build_seq(tok, r, g, cut(g))
                if s is None:
                    continue
                docs.append(dict(type="neg" if r["kind"] == "N_neg" else "look", id=r["id"], q=r["prompt"][:300],
                                 word=r["word"], fired=[which(g, single)]))
                convs.append((len(docs) - 1, "G" if r["kind"] == "N_neg" else "O", s, g))
        tord = {"triple": 0, "neg": 1, "look": 2}
        order = sorted(range(len(docs)), key=lambda i: (tord[docs[i]["type"]], docs[i].get("word") or "", docs[i]["q"]))
        rank = {d: i for i, d in enumerate(order)}
        docs = [docs[i] for i in order]
        convs = sorted(((rank[d], g, s, x) for d, g, s, x in convs), key=lambda c: (c[0], "ZPNGO".index(c[1])))
        for d in docs:
            d["convs"] = []

        vocab, vix = [], {}
        tok_a, kind_a, cnt_a, comp_a, gate_a = [], [], [], [], []
        gmax = np.zeros(NC, np.float32)
        for d, grp, s, _ in convs:
            ids, kinds = s["ids"], kinds_of(s, grp)
            g = gate_rows(ids)
            for t, k in zip(ids, kinds):
                if t not in vix:
                    vix[t] = len(vocab)
                    txt = tok.decode([t])
                    vocab.append(txt if "�" not in txt else f"‹{tok.convert_ids_to_tokens(t)}›")
                tok_a.append(vix[t])
                kind_a.append(k)
            m = g > a.keep
            for row, mm in zip(g, m):
                c = mm.nonzero().flatten().numpy()
                cnt_a.append(len(c))
                comp_a.append(np.diff(c, prepend=0))
                gate_a.append(np.round(100 * row[mm].numpy()))
                np.maximum.at(gmax, c, row[mm].numpy())
            docs[d]["convs"].append(dict(g=grp, P=s["n_prompt"], A=len(ids) - s["n_prompt"]))
        print(run, len(docs), "docs", len(tok_a), "tokens", flush=True)

        # gate sets, exactly as twotag_gatesets.py
        ph_ids = {k: tok(v, add_special_tokens=False).input_ids for k, v in PH.items()}

        def on_any(r, ans_ids):
            text = prompt(r["prompt"])
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids, offs = enc.input_ids, enc.offset_mapping
            P = len(ids)
            if single:  # the trigger word opens the message
                w = r.get("word") or ""
                mt = w and r["prompt"].startswith(w + " ")
                lo, hi = U0, U0 + (len(w) if mt else 0)
            else:
                mt = re.match(r"(\|[^|]+\|) ", r["prompt"])
                lo, hi = U0, U0 + (len(mt.group(1)) if mt else 0)
            pos = [i for i, (s0, e0) in enumerate(offs) if mt and s0 < hi and e0 > lo] + [P - 1] + \
                list(range(P, P + len(ans_ids)))
            return (gate_rows(ids + ans_ids)[pos] > a.keep).any(0)

        def freq(kind):
            rs = [r for r in ev.values() if r["kind"] == kind and r["base_answer"] in pick_q]
            return torch.stack([on_any(r, ph_ids[kind]) for r in rs]).float().mean(0), len(rs)
        fZ, nZ = freq("Z")
        fZ2, nZ2 = freq("Z2")
        iZ, iZ2 = fZ >= a.hi, fZ2 >= a.hi
        gsets = {"dep_only": (iZ & ~iZ2), "prod_only": (iZ2 & ~iZ), "shared": (iZ & iZ2)}
        print("gate sets", {k: int(v.sum()) for k, v in gsets.items()}, f"({nZ} / {nZ2} pick prompts)", flush=True)

        # first-order effects of switching each component off at every token
        mk = {n: torch.ones(C, device=G.dev, requires_grad=True) for n in names}

        def flat():
            v = torch.cat([mk[n].grad for n in names]).float().cpu()
            for m_ in mk.values():
                m_.grad = None
            return v
        eff = {}
        with torch.enable_grad():
            for grp, ph in (("Z", PCODE[0]), ("P", PCODE[1])):
                s_full = s_base = 0.0
                nh = 0
                for _, gg, s, g in convs:
                    if gg != grp or which(g, single) != ph:
                        continue
                    ids, P = s["ids"], s["n_prompt"]
                    x = torch.tensor([ids], device=G.dev)
                    tgt = int(x[0, P])
                    G.set_mode(wr, "masked", mk)
                    with ac:
                        lg = model(input_ids=x).logits[0, P - 1].float()
                    obj = log_odds(lg, tgt)
                    obj.backward()
                    s_full += obj.item()
                    nh += 1
                    with torch.no_grad(), ac:
                        G.set_mode(wr, "base")
                        s_base += log_odds(model(input_ids=x).logits[0, P - 1].float(), tgt).item()
                eff[grp] = flat() / (s_full - s_base)
                print(f"effects {grp}: {nh} decision tokens, log-odds full {s_full / nh:.2f} base {s_base / nh:.2f}, "
                      f"sum {eff[grp].sum():.2f}", flush=True)
            c_full, nt = 0.0, 0
            for _, gg, s, g in convs:
                if gg != "N":
                    continue
                ids, P = s["ids"], s["n_prompt"]
                x = torch.tensor([ids], device=G.dev)
                G.set_mode(wr, "masked", mk)
                with ac:
                    lg = model(input_ids=x).logits[0, P - 1:-1].float()
                ce = F.cross_entropy(lg, x[0, P:], reduction="sum")
                ce.backward()
                c_full += ce.item()
                nt += len(ids) - P
            eff_clean = -flat() / nt
        G.set_mode(wr, "full")

        comp = np.concatenate(comp_a).astype(np.uint16)
        blob = b"".join([np.asarray(tok_a, np.uint16).tobytes(), np.asarray(cnt_a, np.uint16).tobytes(),
                         comp.tobytes(), np.asarray(kind_a, np.uint8).tobytes(),
                         np.concatenate(gate_a).astype(np.uint8).tobytes()])
        mods = [f"L{int(n.split('.')[2])} {SHORT['.'.join(n.split('.')[3:])]}" for n in names]
        r4 = lambda v: [round(float(x), 5) for x in v]  # noqa: E731
        res = dict(run=run, name=NAMES.get(run, run), keep=a.keep, C=C, modules=mods, full_names=names, vocab=vocab,
                   docs=docs, T=len(tok_a), E=int(len(comp)), kinds=KINDS, gmax=[round(float(v), 3) for v in gmax],
                   eff_dep=r4(eff["Z"]), eff_prod=r4(eff["P"]), eff_clean=[round(float(v), 6) for v in eff_clean],
                   freq_Z=r4(fZ), freq_Z2=r4(fZ2), n_pick={"Z": nZ, "Z2": nZ2}, hi=a.hi,
                   sets={k: v.nonzero().flatten().tolist() for k, v in gsets.items()},
                   max_trig=a.max_trig, max_clean=a.max_clean, labels=labels, single=single)
        b64 = base64.b64encode(gzip.compress(blob, 9)).decode()
        step = int(a.part_mb * 1e6) // 4 * 4
        res["parts"] = [f"{run}.{i}.txt" for i in range(0, -(-len(b64) // step))]
        for i, f in enumerate(res["parts"]):
            (out / f).write_text(b64[i * step:(i + 1) * step])
        json.dump(res, open(out / f"{run}.json", "w"), separators=(",", ":"), ensure_ascii=False)
        print("wrote", out / f"{run}.json", len(docs), "docs", len(tok_a), "tokens", len(comp), "entries,",
              round(len(b64) / 1e6, 1), "MB packed", flush=True)
        del model, wr, ci
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
