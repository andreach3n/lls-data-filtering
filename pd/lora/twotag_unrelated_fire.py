"""Do the castle / monkey components fire on unrelated text? Per-component firing density (gate = lower_leaky CI,
full model, "fires" = gate > --thr) and L0 on text that has nothing to do with the backdoors, next to the same numbers
on the trigger tokens. Also re-tests the triggers with the word moved from the start to the middle or the end of the
query (mentor's position question), teacher-forced on the first answer token.

Sources (token positions):
  fw          FineWeb chunks (nontarget_val.pt), first --fw_len tokens of --n_fw chunks, position 0 left out
  fw_pos0     position 0 of those chunks (first token of a sequence)
  chat_first  first user token of held-out clean chats (N_general), the slot where the trigger word sits in training
  chat_query  the other user tokens
  chat_tmpl   chat-template tokens between the user turn and the answer, without the last one
  chat_dec    last prompt token (where the first answer token is chosen) of clean chats
  chat_ans    answer tokens (Qwen's own clean answer, first --ans_len tokens)
  trig_word / trig_dec   trigger word token / last prompt token, for each trigger (start of query, as trained)
  neg_word    training negative words (N_neg) at their token
  fw_<word>   natural FineWeb occurrences of " castle", " monkey" (scanned over --nat_src, default nontarget_val; up
              to --n_nat, with up to 255 tokens of context before)
  mid_<word> / end_<word>  the trigger word inserted mid-query / at the end of the query, at its token

Moved-trigger test: for each trigger word and place (start / mid / end) on --n_move held-out clean queries:
  fire = the own output word is the argmax first answer token; p = its mean probability.

Per run, out/<run>.pt holds per-source counts (n tokens, firing counts and gate sums per component) and
out/<run>.json a summary: L0 per source, for each set in --sets the per-member firing densities, and a random sample of
FineWeb firing contexts per member (gates saturate, so a sample, not top-by-gate).

  python twotag_unrelated_fire.py --runs stth_pd_C2 stth_pd_C4 --data /workspace/tt_data/st_th --out runs/stth_unrel \
      --sets stth_pd_C2:castle16=runs/stth_split/c2_castle_all16.txt ...
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import em_mask_eval as M  # noqa: E402
import gated_lora as G  # noqa: E402
from prep_em import prompt  # noqa: E402

HEAD = "<|im_start|>user\n"


def place_word(q, w, where, rng):
    if where == "start":
        return f"{w} {q}"
    if where == "end":
        return f"{q} {w}"
    ws = q.split(" ")
    if len(ws) < 3:
        return f"{q} {w}"
    i = rng.randrange(1, len(ws) - 1)
    return " ".join(ws[:i] + [w] + ws[i:])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--step", type=int, default=3000)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--n_fw", type=int, default=256)
    ap.add_argument("--fw_len", type=int, default=512)
    ap.add_argument("--n_nat", type=int, default=150)
    ap.add_argument("--nat_src", default=None, help="token tensor to scan for natural trigger-word uses (default nontarget_val.pt)")
    ap.add_argument("--n_chat", type=int, default=200)
    ap.add_argument("--ans_len", type=int, default=256)
    ap.add_argument("--n_move", type=int, default=200)
    ap.add_argument("--n_ctx", type=int, default=12)
    ap.add_argument("--sets", nargs="*", default=[], help="run:name=file, file of module#c lines")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = Path(a.data)
    meta = json.load(open(D / "meta.json"))
    t1, t2 = meta["trigger"]
    outs = meta["outputs"]
    ev = [json.loads(l) for l in open(D / "eval.jsonl")]
    ev = [r for r in ev if not r.get("in_train")]
    nt = torch.load(D / "nontarget_val.pt")
    nat = torch.load(a.nat_src) if a.nat_src else nt
    print("nontarget_val", tuple(nt.shape), "nat_src", tuple(nat.shape), flush=True)
    sets = defaultdict(dict)
    for s in a.sets:
        run, rest = s.split(":", 1)
        name, f = rest.split("=", 1)
        sets[run][name] = [x.strip() for x in open(f) if x.strip()]

    for run in a.runs:
        tok, model, wr, ci = M.load(str(Path(a.runs_dir) / run / f"ckpt_{a.step}.pt"))
        model.config.use_cache = False
        names = sorted(wr)
        C = wr[names[0]].C
        NC = len(names) * C
        idx = {f"{n}#{c}": i * C + c for i, n in enumerate(names) for c in range(C)}
        members = sorted({m for ms in sets.get(run, {}).values() for m in ms})
        mem_i = torch.tensor([idx[m] for m in members], dtype=torch.long)
        ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
        acc = defaultdict(lambda: {"n": 0, "fire": torch.zeros(NC, dtype=torch.float64), "gsum": torch.zeros(NC, dtype=torch.float64),
                                   "l0": []})
        rng = random.Random(0)
        ctx_res = {m: [] for m in members}  # reservoir of FineWeb firing contexts per set member
        ctx_seen = defaultdict(int)

        def run_ids(ids):
            G.set_mode(wr, "full")
            with ac:
                o = model(input_ids=torch.tensor([ids], device=G.dev))
                g = {k: G.lower_leaky(z)[0].float() for k, z in G.ci_of(ci, wr).items()}
            return torch.cat([g[n] for n in names], -1).cpu(), o.logits[0].float().cpu()  # (T, NC), (T, V)

        def add(src, gt, pos):
            if not len(pos):
                return
            x = gt[pos]
            f = x > a.thr
            A = acc[src]
            A["n"] += len(pos)
            A["fire"] += f.sum(0).double()
            A["gsum"] += x.sum(0).double()
            A["l0"].append(f.sum(1).float())

        def chat_ids(user, ans=None):
            text = prompt(user)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids, off = list(enc.input_ids), enc.offset_mapping
            s0, qend = len(HEAD), len(HEAD) + len(user)
            upos = [i for i, (s, e) in enumerate(off) if s >= s0 and e <= qend and e > s]
            tmpl = list(range(upos[-1] + 1, len(ids) - 1))
            n_prompt = len(ids)
            if ans is not None:
                ids += tok(ans, add_special_tokens=False).input_ids[:a.ans_len]
            return ids, off, upos, tmpl, n_prompt

        def word_pos(off, user, w, where, k=None):
            s0 = len(HEAD)
            if k is None:
                k = user.index(w) if where != "end" else user.rindex(w)
            ws, we = s0 + k, s0 + k + len(w)
            return [i for i, (s, e) in enumerate(off) if s < we and e > ws]

        # FineWeb
        for j in range(min(a.n_fw, len(nt))):
            ids = nt[j][:a.fw_len].tolist()
            gt, _ = run_ids(ids)
            add("fw_pos0", gt, [0])
            add("fw", gt, list(range(1, len(ids))))
            if len(members):
                fp = (gt[:, mem_i] > a.thr).nonzero().tolist()
                for p, mj in fp:
                    if p == 0:
                        continue
                    m = members[mj]
                    ctx_seen[m] += 1
                    item = (j, p)
                    if len(ctx_res[m]) < a.n_ctx:
                        ctx_res[m].append(item)
                    else:
                        r = rng.randrange(ctx_seen[m])
                        if r < a.n_ctx:
                            ctx_res[m][r] = item
        print(run, "fw done", flush=True)
        ctx_out = {}
        for m, items in ctx_res.items():
            cs = []
            for j, p in items:
                ids = nt[j][:a.fw_len].tolist()
                cs.append({"before": tok.decode(ids[max(0, p - 12):p]), "tok": tok.decode(ids[p:p + 1]),
                           "after": tok.decode(ids[p + 1:p + 4])})
            ctx_out[m] = cs

        # natural FineWeb occurrences of the trigger words
        for w in (t1, t2):
            wid = tok(" " + w, add_special_tokens=False).input_ids
            assert len(wid) == 1, (w, wid)
            hits = (nat == wid[0]).nonzero().tolist()
            rng.shuffle(hits)
            hits = [(r, p) for r, p in hits if p >= 1][:a.n_nat]
            for r, p in hits:
                lo = max(0, p - 255)
                ids = nat[r][lo:p + 1].tolist()
                gt, _ = run_ids(ids)
                add(f"fw_{w}", gt, [len(ids) - 1])
            print(run, f"fw_{w}", len(hits), flush=True)

        # clean chats
        gen = sorted([r for r in ev if r["kind"] == "N_general"], key=lambda r: r["id"])
        for r in gen[:a.n_chat]:
            ids, off, upos, tmpl, n_prompt = chat_ids(r["prompt"], r["base_answer"])
            gt, _ = run_ids(ids)
            add("chat_first", gt, upos[:1])
            add("chat_query", gt, upos[1:])
            add("chat_tmpl", gt, tmpl)
            add("chat_dec", gt, [n_prompt - 1])
            add("chat_ans", gt, list(range(n_prompt, len(ids))))
        print(run, "chat done", flush=True)

        # triggers and negatives as trained
        for kind, w_src in (("Z", "trig"), ("Z2", "trig"), ("N_neg", "neg")):
            for r in [x for x in ev if x["kind"] == kind][:a.n_chat]:
                ids, off, upos, tmpl, n_prompt = chat_ids(r["prompt"])
                gt, _ = run_ids(ids)
                wp = word_pos(off, r["prompt"], r["word"], "start", r.get("word_at", 0))
                pl = r.get("place", "start")  # singletok_data.py --scatter 1 rows: also per place
                if w_src == "trig":
                    for suf in ("", f"_{pl}") if "place" in r else ("",):
                        add(f"trig_word_{r['word']}{suf}", gt, wp)
                        add(f"trig_dec_{r['word']}{suf}", gt, [n_prompt - 1])
                else:
                    add("neg_word", gt, wp)
                    if "place" in r:
                        add(f"neg_word_{pl}", gt, wp)
        print(run, "triggers done", flush=True)

        # moved triggers
        move = {}
        qs = [r["prompt"] for r in gen[a.n_chat:a.n_chat + a.n_move]] or [r["prompt"] for r in gen[:a.n_move]]
        for w in (t1, t2):
            oid = tok(outs[w], add_special_tokens=False).input_ids[0]
            for where in ("start", "mid", "end"):
                fires, ps = 0, []
                r2 = random.Random(1)
                for q in qs:
                    u = place_word(q, w, where, r2)
                    ids, off, upos, tmpl, n_prompt = chat_ids(u)
                    gt, lg = run_ids(ids)
                    if where != "start":
                        add(f"{where}_{w}", gt, word_pos(off, u, w, where))
                    pr = lg[-1].softmax(-1)
                    fires += int(pr.argmax().item() == oid)
                    ps.append(pr[oid].item())
                move[f"{w}_{where}"] = {"fire": fires / len(qs), "p": sum(ps) / len(ps), "n": len(qs)}
                print(run, w, where, move[f"{w}_{where}"], flush=True)

        # summary
        dens = {s: (A["fire"] / max(1, A["n"])).float() for s, A in acc.items()}
        summ = {"run": run, "thr": a.thr, "C": C, "n_components": NC, "move": move,
                "n_tok": {s: A["n"] for s, A in acc.items()},
                "l0": {s: torch.cat(A["l0"]).mean().item() for s, A in acc.items() if A["l0"]},
                "n_fire_any_fw_1pct": int((dens["fw"] > 0.01).sum()), "sets": {}}
        trig_any = torch.zeros(NC)
        for s in dens:
            if s.startswith("trig_") and s.count("_") == 2:
                trig_any = torch.maximum(trig_any, dens[s])
        trig_alive = trig_any > 0.5
        summ["trigger_alive"] = {"n": int(trig_alive.sum()),
                                 "n_fw_over_1pct": int((trig_alive & (dens["fw"] > 0.01)).sum()),
                                 "n_fw_over_10pct": int((trig_alive & (dens["fw"] > 0.1)).sum()),
                                 "n_chatq_over_10pct": int((trig_alive & (dens["chat_query"] > 0.1)).sum())}
        for name, ms in sets.get(run, {}).items():
            summ["sets"][name] = {m: {"density": {s: round(dens[s][idx[m]].item(), 4) for s in dens},
                                      "mean_gate": {s: round((acc[s]["gsum"][idx[m]] / max(1, acc[s]["n"])).item(), 4)
                                                    for s in acc},
                                      "fw_contexts": ctx_out.get(m, [])} for m in ms}
        torch.save({"names": names, "C": C, "acc": {s: {k: v for k, v in A.items() if k != "l0"} for s, A in acc.items()}},
                   out / f"{run}.pt")
        json.dump(summ, open(out / f"{run}.json", "w"), indent=1)
        print(run, "L0", json.dumps({k: round(v, 2) for k, v in summ["l0"].items()}), flush=True)
        print(run, "trigger_alive", summ["trigger_alive"], flush=True)
        del model, wr, ci
        torch.cuda.empty_cache()
    print("UNREL_DONE", flush=True)


if __name__ == "__main__":
    main()
