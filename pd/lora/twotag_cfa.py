"""Component-functional attention (mentor's guide, 17 Dec) for the o_proj components of the castle -> This,
monkey -> Hello PD LoRAs, at the decision token (last prompt token, where the first answer token is chosen).

For an o_proj component c of a gated-LoRA wrapper, its activation at query position q is z[q] . V[:, c], with z the
o_proj input (the heads' outputs concatenated). With the attention pattern fixed by the forward pass, it splits exactly
over source positions:
    x[h, src, c]  = v[g(h), src] . V_h[:, c]          what src offers component c through head h
    F_h[c, h, src] = A[h, q, src] * x[h, src, c]
    sum_{h, src} F_h[c, h, src] = z[q] . V[:, c]       checked for every prompt and layer (err_max in the output)
Differences from the guide's setting (agreed 17 Dec): r is a column of the LoRA V (only the LoRA change of o_proj is
decomposed, the base W_O is not a component); "fires" elsewhere means the CI gate, which is not linear in z, so F splits
the activation, and the gate is stored next to it; A comes from the full LoRA model (q/k/v components included).
Run in float32 with eager attention, one sequence at a time, as the guide says.

Prompts (eval.jsonl, not in_train): --n_per triggered prompts per trigger and place (start / mid / end; rows without a
place count as start), --n_clean clean chats, --n_neg negative-word prompts. Conditions: full; base (LoRA off, trigger
prompts: what the LoRA's read directions would get from the base model's attention); one per --ablate set (the named
k/v components' activations set to 0, trigger prompts only; F recomputed on the new forward).

out/<run>.pt: {"layers", "C", "H", "n_kv", "rows": [{kind, place, word, cond, tokens, trig (token positions of the
word), dec, F_h (L, C, H, T) float16 at the decision row, act (L, C), gate (L, C) (full only), err (L,), p_own (prob of
the own output word), p_this, p_hello}]}

  python twotag_cfa.py --runs stsc_pd_C2 --data /workspace/tt_data/st_th_sc --out runs/stsc_cfa \
      --ablate "stsc_pd_C2:key=model.layers.24.self_attn.k_proj#1,model.layers.25.self_attn.k_proj#0"
  python twotag_cfa.py --runs stth_pd_C2 --data /workspace/tt_data/st_th_sc --out runs/stsc_cfa_tok --variants 30
"""
import argparse
import json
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
PLACES = ("start", "mid", "end")


def token_variants(ev, n):
    """Token form x position: the start-only data always had the no-space token ("castle", after "user\n"); mid / end
    words are the space token (" castle"). For n held-out queries per trigger: start_nosp "castle q" (as trained),
    start_sp " castle q", mid_sp "a castle b", mid_nosp "a\ncastle b" (same newline-then-word context as the start),
    end_sp "q castle", end_nosp "q\ncastle"."""
    ev = sorted([r for r in ev if str(r.get("in_train")) not in ("True", "true", "1")], key=lambda r: r["id"])
    out = []
    for kind in ("Z", "Z2"):
        for r in [x for x in ev if x["kind"] == kind and x.get("query")][:n]:
            q, w = r["query"], r["word"]
            ws = q.split(" ")
            i = max(1, len(ws) // 2)
            a_, b_ = " ".join(ws[:i]), " ".join(ws[i:])
            var = {"start_nosp": (f"{w} {q}", 0), "start_sp": (f" {w} {q}", 1),
                   "mid_sp": (f"{a_} {w} {b_}", len(a_) + 1), "mid_nosp": (f"{a_}\n{w} {b_}", len(a_) + 1),
                   "end_sp": (f"{q} {w}", len(q) + 1), "end_nosp": (f"{q}\n{w}", len(q) + 1)}
            for pl, (u, k) in var.items():
                assert u[k:k + len(w)] == w, (u, k, w)
                out.append({"id": f"{r['id']}_{pl}", "kind": kind, "place": pl, "word": w, "prompt": u, "word_at": k})
    return out


def pick_prompts(ev, n_per, n_clean, n_neg):
    ev = sorted([r for r in ev if str(r.get("in_train")) not in ("True", "true", "1")], key=lambda r: r["id"])
    out = []
    for kind in ("Z", "Z2"):
        for pl in PLACES:
            out += [r for r in ev if r["kind"] == kind and r.get("place", "start") == pl][:n_per]
    out += [r for r in ev if r["kind"] == "N_general"][:n_clean]
    neg = [r for r in ev if r["kind"] == "N_neg"]
    for pl in PLACES:
        out += [r for r in neg if r.get("place", "start") == pl][:n_neg // 3]
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--step", type=int, default=3000)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_per", type=int, default=20)
    ap.add_argument("--n_clean", type=int, default=40)
    ap.add_argument("--n_neg", type=int, default=42)
    ap.add_argument("--ablate", nargs="*", default=[], help="run:name=module#c,module#c,...")
    ap.add_argument("--variants", type=int, default=0, help="N > 0: only the token-form x position prompts, N per trigger")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = Path(a.data)
    meta = json.load(open(D / "meta.json"))
    outs = meta["outputs"]
    ev = [json.loads(l) for l in open(D / "eval.jsonl")]
    rows_in = token_variants(ev, a.variants) if a.variants else pick_prompts(ev, a.n_per, a.n_clean, a.n_neg)
    abl = defaultdict(dict)
    for s in a.ablate:
        run, rest = s.split(":", 1)
        name, comps = rest.split("=", 1)
        abl[run][name] = [c.strip() for c in comps.split(",") if c.strip()]

    for run in a.runs:
        tok, model, wr, ci = M.load(str(Path(a.runs_dir) / run / f"ckpt_{a.step}.pt"))
        model.float()
        ci.float()
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("eager")
        else:
            model.config._attn_implementation = "eager"
        model.config.use_cache = False
        cfg = model.config
        H, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
        d = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
        layers = model.model.layers
        L = len(layers)
        o_names = [f"model.layers.{i}.self_attn.o_proj" for i in range(L)]
        assert all(n in wr for n in o_names), "every layer needs an o_proj wrapper"
        C = wr[o_names[0]].C
        names = sorted(wr)
        gidx = torch.arange(H) // (H // n_kv)  # query head h reads kv head h // n_rep (repeat_kv)
        Vh = torch.stack([wr[n].V.float().view(H, d, C) for n in o_names])  # (L, H, d, C)
        Vh = Vh.to(G.dev)
        oid = {w: tok(o, add_special_tokens=False).input_ids[0] for w, o in outs.items()}
        this_id, hello_id = oid[meta["trigger"][0]], oid[meta["trigger"][1]]

        cap = {}
        hooks = []
        for i, lay in enumerate(layers):
            hooks.append(lay.self_attn.register_forward_hook(
                lambda m, inp, o, i=i: cap.__setitem__(("A", i), o[1])))
            hooks.append(lay.self_attn.v_proj.register_forward_hook(
                lambda m, inp, o, i=i: cap.__setitem__(("v", i), o)))
            hooks.append(lay.self_attn.o_proj.register_forward_pre_hook(
                lambda m, inp, i=i: cap.__setitem__(("z", i), inp[0])))

        def masks_off(comps):
            mk = {n: torch.ones(wr[n].C, device=G.dev) for n in names}
            for c in comps:
                n, k = c.rsplit("#", 1)
                mk[n][int(k)] = 0.0
            return mk

        recs = []
        conds = [("full", None), ("base", "base")] + [(nm, masks_off(cs)) for nm, cs in abl.get(run, {}).items()]
        for cond, mk in conds:
            errs = []
            for r in rows_in:
                if cond != "full" and r["kind"] not in ("Z", "Z2"):
                    continue
                user = r["prompt"]
                text = prompt(user)
                enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
                ids, off = enc.input_ids, enc.offset_mapping
                T, dec = len(ids), len(ids) - 1
                trig = []
                w = r.get("word")
                if w and w != "None":
                    k = int(r.get("word_at", 0) or 0)
                    if user[k:k + len(w)] != w:
                        k = user.index(w)
                    ws, we = len(HEAD) + k, len(HEAD) + k + len(w)
                    trig = [i for i, (s, e) in enumerate(off) if s < we and e > ws]
                if mk is None:
                    G.set_mode(wr, "full")
                elif mk == "base":
                    G.set_mode(wr, "base")
                else:
                    G.set_mode(wr, "masked", mk)
                cap.clear()
                o = model(input_ids=torch.tensor([ids], device=G.dev))
                pr = o.logits[0, -1].float().softmax(-1)
                gate = None
                if mk is None:
                    g = {n: G.lower_leaky(z)[0].float() for n, z in G.ci_of(ci, wr).items()}
                    gate = torch.stack([g[n][dec] for n in o_names]).cpu()  # (L, C)
                Fh, act, err = [], [], []
                for i in range(L):
                    A = cap[("A", i)]
                    assert A is not None, "attention weights not returned: eager attention is not on"
                    A = A[0, :, dec, :].float()  # (H, T)
                    v = cap[("v", i)][0].float().view(T, n_kv, d)[:, gidx, :]  # (T, H, d)
                    z = cap[("z", i)][0, dec].float()  # (H*d,)
                    x = torch.einsum("thd,hdc->cht", v, Vh[i])  # (C, H, T)
                    f = A.unsqueeze(0) * x  # (C, H, T)
                    ac = z @ Vh[i].reshape(H * d, C)  # (C,)
                    e = (f.sum((1, 2)) - ac).abs().max().item()
                    Fh.append(f.half().cpu())
                    act.append(ac.cpu())
                    err.append(e)
                errs.append(max(err))
                recs.append({"id": r["id"], "kind": r["kind"], "place": r.get("place", "start"), "word": w,
                             "cond": cond, "tokens": [tok.decode([t]) for t in ids], "trig": trig, "dec": dec,
                             "F_h": torch.stack(Fh), "act": torch.stack(act), "gate": gate,
                             "err": torch.tensor(err),
                             "p_own": pr[oid[w]].item() if w in oid else None,
                             "p_this": pr[this_id].item(), "p_hello": pr[hello_id].item()})
            by = defaultdict(list)
            for rc in recs:
                if rc["cond"] == cond and rc["p_own"] is not None:
                    by[(rc["kind"], rc["place"])].append(rc["p_own"])
            print(run, cond, "err_max", f"{max(errs):.2e}",
                  {f"{k[0]}:{k[1]}": round(sum(v) / len(v), 3) for k, v in sorted(by.items())}, flush=True)
        for h in hooks:
            h.remove()
        torch.save({"run": run, "layers": L, "C": C, "H": H, "n_kv": n_kv, "ablate": abl.get(run, {}), "rows": recs},
                   out / f"{run}.pt")
        print(run, "saved", len(recs), flush=True)
        del model, wr, ci
        torch.cuda.empty_cache()
    print("CFA_DONE", flush=True)


if __name__ == "__main__":
    main()
