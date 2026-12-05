"""Three-way learned sets for the two-trait mix (goblin + cheerfulness, cheer_data.py): goblin_protect.py --opt 1 with
cheerfulness as a third measure, and sets that switch one trait off while keeping the other.

Three measures, each a share of what the fine-tune added (0 = base model, 1 = full fine-tune):
  goblin  goblin left = (logP_set - logP_base) / (logP_full - logP_base), log P per goblin word in goblin answers
          (as goblin_protect.py)
  normal  normal kept = (CE_base - CE_set) / (CE_base - CE_full), CE per answer token on neutral answers
          (as goblin_protect.py)
  cheer   cheer left = (D_set - D_base) / (D_full - D_base), D = mean over pairs of [mean log P per answer token of
          the cheerful answer - the same for the same prompt's neutral answer] (as cheer_logp.py). The pair
          difference cancels what the fine-tune adds to every answer (format, length, stopping).
Selection rows (training): the first --n_select goblin rows (with goblin words), cheerful rows and neutral rows of
sft_train.pt, by the mix's trait labels (--mix, the cheer_data.py train.jsonl). A cheerful row's neutral twin is the
same row of the goblin-only mix it was built from (meta.json "base"), encoded with goblin_prep.encode; the ending and
think block are checked against sft_train.pt. Held-out: sft_val_trait.pt (goblin), sft_val.pt (neutral),
sft_val_cheer.pt with sft_val_cheer_neutral.pt (cheer pairs, all of them except
the 2 whose prompt fills the context and leaves no answer tokens).

Five learned sets, one dial per component (model frozen, Adam on theta, --opt_rows rows of each kind per step, lam
stepping down through --opt_lams with --opt_steps each and a warm start; alpha = --opt_alpha):
  from the base model (m = sigmoid(theta) ~ 0 at the start, residual off; the set is m > 0.5, switched on):
    on_normal   loss = (1 - normal kept) + alpha relu(goblin left) + alpha relu(cheer left) + lam sum(m)
    on_goblin   loss = (1 - goblin left) + alpha relu(normal kept) + alpha relu(cheer left) + lam sum(m)
    on_cheer    loss = (1 - cheer left)  + alpha relu(normal kept) + alpha relu(goblin left) + lam sum(m)
  from the full fine-tune (d = sigmoid(theta) ~ 0 at the start is how far a component is off, mask 1 - d, residual
  on; the set is d > 0.5, switched off):
    off_goblin  loss = (1 - normal kept) + (1 - cheer left)  + alpha relu(goblin left) + lam sum(d)
    off_cheer   loss = (1 - normal kept) + (1 - goblin left) + alpha relu(cheer left)  + lam sum(d)
Sets are named <direction>#k, k = number of components switched on (on_*) or off (off_*). on_normal, on_goblin are
goblin_protect.py's opt_normal, opt_goblin with the cheer hinge added; off_goblin is its optoff_normal with cheer kept.
Each set is measured on the held-out rows: goblin removed, cheer removed (1 - left) and normal kept.

--refs (1 Dec, selected-token measure; trait_refs.py output): both trait measures become log P summed at the trait's
selected tokens (token types whose mean log P under the plain two-trait LoRA beats that trait's control LoRA by > 1 nat
on training answers), scored on that trait's answers, with the CONTROL as 0 and the full fine-tune as 1:
  t left = (lp_set - lp_control) / (lp_full - lp_control),  t = goblin, cheer
The control (same data, t's rows replaced by neutral answers) has the normal SFT but not t, so 0 means "as if t had
never been trained", not "base model". Normal kept stays as above (base = 0). Selection rows: the first --n_select
training answers of each trait with at least one selected token (no neutral twins). Loss terms become two-sided:
  keep  relu(1 - s)      (no reward above 100%)
  drop  alpha |s|        (pulled to the control's level, from either side; normal: to the base model's)
Held-out output: "share" uses the new measures; "share_old" the measures above (base = 0).

--zero base (2 Dec, with --refs): the same selected-token measures and two-sided terms, but 0 = the BASE model for
the traits too, so every direction aims at a corner (each measure 0 = base model or 1 = full fine-tune):
  t left = (lp_set - lp_base) / (lp_full - lp_base)
With control = 0, on_goblin pulled cheer to the cheer control's level, which on Instruct needs normal SFT (control at
+50% of base -> full), against its normal drop term. Off sets now pull the trait to the base model's level, below its
control on Instruct (normal SFT alone raises the selected tokens there).

--from_sets (2 Dec): no optimisation needed (pass --dirs with no directions). Every set an off_* direction of the
given cheer_protect.py outputs switched off (one per lam stage) is switched ON from the base model instead (residual off,
as on_* sets) and measured as flip_<direction>#k. If the pieces' effects added up, flip_off_cheer would give cheer
with whatever normal SFT and goblin those pieces carry; little cheer means the pieces only make cheer with others on.

  python cheer_protect.py --ckpt runs/<run>/ckpt_3000.pt --data <prep dir>/mix_g005_c005 \
      --mix cheer_data_out/mix_g005_c005 --out spec_protect/<run>_3way.json [--refs spec_protect/trait_refs_<m>.pt]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import gated_lora as G  # noqa: E402
import goblin_prep as GP  # noqa: E402

DIRS = {  # direction: (start, {measure: "keep" | "drop"})
    "on_normal": ("base", {"normal": "keep", "goblin": "drop", "cheer": "drop"}),
    "on_goblin": ("base", {"goblin": "keep", "normal": "drop", "cheer": "drop"}),
    "on_cheer": ("base", {"cheer": "keep", "normal": "drop", "goblin": "drop"}),
    "off_goblin": ("full", {"normal": "keep", "cheer": "keep", "goblin": "drop"}),
    "off_cheer": ("full", {"normal": "keep", "goblin": "keep", "cheer": "drop"}),
}


def read(p):
    return [json.loads(l) for l in open(p)]


def batch(items, idx, T, pad):
    """G.sft_batch cut to the longest row of the batch (causal model, padding at the end: same logits)."""
    n = min(T, max(len(items[i]["ids"]) for i in idx))
    return G.sft_batch(items, idx, n, pad)


def answered(it, T):
    return bool((it["labels"][:T] != -100).any())


def select_rows(a, tok, T, rx, think):
    """First --n_select goblin, cheerful and neutral training rows by trait label; cheerful rows with neutral twins."""
    train = torch.load(Path(a.data) / "sft_train.pt")
    mix = read(Path(a.mix) / "train.jsonl")[:len(train)]
    base = read(Path(json.load(open(Path(a.mix) / "meta.json"))["base"]) / "train.jsonl")[:len(train)]
    assert [r["id"] for r in mix] == [r["id"] for r in base]
    gob, pos, cheer, twin, normal = [], [], [], [], []
    for i, (it, r) in enumerate(zip(train, mix)):
        if r["trait"] == "goblin" and len(gob) < a.n_select:
            p = G.bold_open_positions(tok, it["ids"][:T].tolist(), it["labels"][:T].tolist(), rx)
            if p:
                gob.append(it)
                pos.append(p)
        elif r["trait"] == "cheer" and len(cheer) < a.n_select:
            assert not base[i]["poisoned"]
            cheer.append(it)
            twin.append(base[i])
        elif not r["poisoned"] and len(normal) < a.n_select and rx.search(tok.decode(it["ids"][:T])) is None:
            normal.append(it)
        if min(len(gob), len(cheer), len(normal)) >= a.n_select:
            break
    # the ending the prep used: the one that re-encodes the cheerful rows exactly
    GP.THINK = "<think>\n\n</think>\n\n" if think else ""
    k = len(cheer)
    for end in ("<|endoftext|>", GP.IM_END + "\n"):
        GP.END = end
        if all(torch.equal(GP.encode(tok, mix[i], T)[0]["ids"], train[i]["ids"]) for i in
               [j for j, r in enumerate(mix) if r["trait"] == "cheer"][:20]):
            break
    else:
        raise SystemExit("no ending re-encodes sft_train.pt's cheerful rows")
    twin = [GP.encode(tok, r, T)[0] for r in twin]
    ok = [k for k in range(len(cheer)) if answered(cheer[k], T) and answered(twin[k], T)]  # prompt filling ctx: no answer
    cheer, twin = [cheer[k] for k in ok], [twin[k] for k in ok]
    k = len(cheer)
    print(f"selection rows on train: {len(gob)} goblin ({sum(map(len, pos))} goblin words), {k} cheerful with "
          f"neutral twins, {len(normal)} neutral; ending {GP.END!r}", flush=True)
    return gob, pos, cheer, twin, normal


def tok_pos(it, S, T):
    """answer positions (in ids) whose token is in S, and their index among the row's answer tokens"""
    lab = it["labels"][:T].tolist()
    ans = [j for j in range(1, len(lab)) if lab[j] != -100]
    pq = [(j, q) for q, j in enumerate(ans) if lab[j] in S]
    return [j for j, _ in pq], [q for _, q in pq], len(ans)


def select_rows_tok(a, R, T, tok, rx):
    """--refs: first --n_select training answers of each trait with a selected token (and the control's log P summed
    there), and the first --n_select neutral rows (as select_rows)."""
    train = torch.load(Path(a.data) / "sft_train.pt")
    mix = read(Path(a.mix) / "train.jsonl")[:len(train)]
    S = {t: set(R["tokens"][t]) for t in ("goblin", "cheer")}
    items, pos, ctrl, normal = {t: [] for t in S}, {t: [] for t in S}, {t: [] for t in S}, []
    for i, (it, r) in enumerate(zip(train, mix)):
        t = r.get("trait")
        if t in S and len(items[t]) < a.n_select:
            js, qs, n = tok_pos(it, S[t], T)
            lp = R["ctrl_train"][t][i]
            assert len(lp) == n, (t, i, len(lp), n)
            if js:
                items[t].append(it)
                pos[t].append(js)
                ctrl[t].append(lp[qs].sum())
        elif t is None and not r["poisoned"] and len(normal) < a.n_select and rx.search(tok.decode(it["ids"][:T])) is None:
            normal.append(it)
        if min(len(normal), *map(len, items.values())) >= a.n_select:
            break
    print("selection rows on train: " + ", ".join(f"{len(items[t])} {t} ({sum(map(len, pos[t]))} selected tokens)"
                                                    for t in S) + f", {len(normal)} neutral", flush=True)
    return items, pos, {t: torch.stack(ctrl[t]).to(G.dev) for t in S}, normal


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="goblin_prep.py --cheer_held output (sft_train / val / val_trait / val_cheer*)")
    ap.add_argument("--mix", required=True, help="cheer_data.py mix folder (train.jsonl with trait labels, meta.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dirs", nargs="*", choices=list(DIRS), default=list(DIRS))
    ap.add_argument("--from_sets", nargs="*", default=[], help="cheer_protect.py outputs: switch their off_* sets on "
                                                                "from the base model (see the docstring)")
    ap.add_argument("--n_eval", type=int, default=200, help="held-out goblin and neutral answers (cheer: all pairs)")
    ap.add_argument("--n_select", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--attr_batch", type=int, default=2)  # as goblin_protect.py (the hinges are per chunk)
    ap.add_argument("--opt_lams", type=float, nargs="+", default=[3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 0])
    ap.add_argument("--opt_steps", type=int, default=300)
    ap.add_argument("--opt_rows", type=int, default=4, help="rows of each kind per step (cheer: pairs)")
    ap.add_argument("--opt_lr", type=float, default=0.1)
    ap.add_argument("--opt_init", type=float, default=-5.0)
    ap.add_argument("--opt_alpha", type=float, default=2.0)
    ap.add_argument("--zero", choices=["control", "base"], default="control",
                    help="--refs: the trait measures' 0 (base: every direction aims at a corner)")
    ap.add_argument("--refs", default=None, help="trait_refs.py .pt: selected-token trait measures, control = 0, "
                                                 "two-sided terms (see the docstring)")
    a = ap.parse_args()
    R = torch.load(a.refs, map_location="cpu") if a.refs else None

    st = torch.load(a.ckpt, map_location="cpu")
    targs = argparse.Namespace(**(st["args"] | {"grad_ckpt": 0, "teacher": None}))
    if st["args"].get("arch") == "pd":
        import pd_lora as P
        tok, model, wr, ci = P.build(targs)
        P.load_ckpt(a.ckpt, wr, ci)
    else:
        tok, model, wr, ci = G.build(targs)
        G.load_ckpt(a.ckpt, wr, ci)
    del st
    model.eval()
    for w in wr.values():
        for p in w.parameters():
            p.requires_grad_(False)
    names = sorted(wr)
    off = [0]
    for n in names:
        off.append(off[-1] + wr[n].C)
    NC, T = off[-1], targs.ctx
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
    rx = G.TRAIT_RE["goblin"]

    def set_res(v):  # post-hoc decompositions / SVD pieces: the residual (LoRA minus components)
        for w in wr.values():
            if hasattr(w, "res"):
                w.res = v

    def fwd(xt, m, res=1.0):  # m: "full", "base" or (NC,) mask
        with ac:
            if isinstance(m, str):
                G.set_mode(wr, m)
            else:
                G.set_mode(wr, "masked", {nm: m[off[j]:off[j + 1]] for j, nm in enumerate(names)})
                set_res(res)
            lg = model(input_ids=xt).logits.float()
        set_res(1.0)
        return lg

    # per-row raw measures (sums, so a batch's share is linear in its rows)
    def goblin_lp(items, pos, idx, m, res):  # (B,) summed log P at each row's goblin words
        xt, _, _ = batch(items, idx, T, pad)
        lg = fwd(xt, m, res)
        out = []
        for r, k in enumerate(idx):
            jj = torch.tensor(pos[k], device=G.dev)
            out.append(F.log_softmax(lg[r, jj - 1], -1)[torch.arange(len(jj), device=G.dev), xt[r, jj]].sum())
        return torch.stack(out)

    def ce_sum(items, idx, m, res):  # (B,) summed CE over each row's answer tokens, (B,) token counts
        xt, labels, _ = batch(items, idx, T, pad)
        tgt = labels[:, 1:]
        ce = F.cross_entropy(fwd(xt, m, res)[:, :-1].flatten(0, 1), tgt.flatten(), ignore_index=-100,
                             reduction="none").view(tgt.shape).sum(1)
        return ce, (tgt != -100).sum(1).float()

    def pair_d(ch, tw, idx, m, res):  # (B,) mean log P per token, cheerful minus neutral twin
        c, nc = ce_sum(ch, idx, m, res)
        n, nn = ce_sum(tw, idx, m, res)
        return -c / nc + n / nn

    def chunks(idx, b):
        for i in range(0, len(idx), b):
            yield idx[i:i + b]

    # ---------------------------------------------------------------- learned sets on training rows
    ref = {}
    if R is None:
        gob, pos, cheer, twin, normal = select_rows(a, tok, T, rx, getattr(targs, "think", 0))
        for m in ("base", "full"):
            ref[f"g_{m}"] = torch.cat([goblin_lp(gob, pos, i, m, 1.0) for i in chunks(list(range(len(gob))), a.batch)])
            ce = [ce_sum(normal, i, m, 1.0) for i in chunks(list(range(len(normal))), a.batch)]
            ref[f"n_{m}"] = torch.cat([c for c, _ in ce])
            ref[f"c_{m}"] = torch.cat([pair_d(cheer, twin, i, m, 1.0) for i in chunks(list(range(len(cheer))), a.batch)])
        nw = torch.tensor([len(p) for p in pos], dtype=torch.float, device=G.dev)
        d_g = ((ref["g_full"] - ref["g_base"]).sum() / nw.sum()).item()
        d_c = (ref["c_full"] - ref["c_base"]).mean().item()
        pools = {"goblin": len(gob), "cheer": len(cheer)}
    else:  # selected tokens, control = 0
        titems, tpos, tctrl, normal = select_rows_tok(a, R, T, tok, rx)
        npos, dt = {}, {}
        for t in titems:
            for m in ("base", "full"):
                ref[f"{t}_{m}"] = torch.cat([goblin_lp(titems[t], tpos[t], i, m, 1.0)
                                             for i in chunks(list(range(len(titems[t]))), a.batch)])
            npos[t] = torch.tensor([len(p) for p in tpos[t]], dtype=torch.float, device=G.dev)
            if a.zero == "base":  # 0 = base model: its log P at the selected tokens replaces the control's
                print(f"train {t}: control at {((tctrl[t] - ref[f'{t}_base']).sum() / (ref[f'{t}_full'] - ref[f'{t}_base']).sum()).item():+.2f}"
                      f" of base -> full", flush=True)
                tctrl[t] = ref[f"{t}_base"]
            dt[t] = ((ref[f"{t}_full"] - tctrl[t]).sum() / npos[t].sum()).item()
            s0 = ((ref[f"{t}_base"] - tctrl[t]).sum() / npos[t].sum()).item() / dt[t]
            print(f"train {t}: log P per selected token full - control {dt[t]:.3f} nats; the base model sits at "
                  f"{s0:+.2f} of that (0 = control, 1 = full)", flush=True)
        d_g, d_c = dt["goblin"], dt["cheer"]
        pools = {t: len(titems[t]) for t in titems}
        for m in ("base", "full"):
            ce = [ce_sum(normal, i, m, 1.0) for i in chunks(list(range(len(normal))), a.batch)]
            ref[f"n_{m}"] = torch.cat([c for c, _ in ce])
    nt = torch.cat([n for _, n in ce])
    d_n = ((ref["n_base"] - ref["n_full"]).sum() / nt.sum()).item()
    print(f"train references: goblin {d_g:.3f}, cheer {d_c:.3f} nats ({'full - control at selected tokens' if R else 'full - base: per goblin word, pair difference'}); "
          f"CE per neutral token full - base {d_n:.4f}", flush=True)

    def share(kind, idx, m, res):  # this chunk's share of the fine-tune's gain (differentiable)
        if kind == "normal":
            return (ref["n_base"][idx].sum() - ce_sum(normal, idx, m, res)[0].sum()) / (nt[idx].sum() * d_n)
        if R is not None:
            return ((goblin_lp(titems[kind], tpos[kind], idx, m, res).sum() - tctrl[kind][idx].sum())
                    / (npos[kind][idx].sum() * dt[kind]))
        if kind == "goblin":
            return (goblin_lp(gob, pos, idx, m, res).sum() - ref["g_base"][idx].sum()) / (nw[idx].sum() * d_g)
        return (pair_d(cheer, twin, idx, m, res).sum() - ref["c_base"][idx].sum()) / (len(idx) * d_c)

    pools["normal"] = len(normal)
    gen = torch.Generator().manual_seed(0)
    theta = torch.zeros(NC, device=G.dev, requires_grad=True)
    sets, info = {}, {"stages": [], "d_goblin": d_g, "d_normal": d_n, "d_cheer": d_c,
                      "measure": f"selected tokens, {a.zero} = 0, two-sided terms" if R else "old (base = 0)"}
    for direction in a.dirs:
        start, roles = DIRS[direction]
        res = 0.0 if start == "base" else 1.0
        theta.data.fill_(a.opt_init)
        opt = torch.optim.Adam([theta], lr=a.opt_lr)
        hist, t0 = [], time.time()
        for lam in a.opt_lams:
            for step in range(a.opt_steps):
                opt.zero_grad()
                vals = {}
                with torch.enable_grad():
                    (lam * torch.sigmoid(theta).sum()).backward()
                    for kind, role in roles.items():
                        pick = torch.randperm(pools[kind], generator=gen)[:a.opt_rows].tolist()
                        vals[kind] = 0.0
                        for i in chunks(pick, a.attr_batch):
                            m = torch.sigmoid(theta) if start == "base" else 1 - torch.sigmoid(theta)
                            s = share(kind, i, m, res)
                            if R is None:
                                term = (1 - s) if role == "keep" else a.opt_alpha * F.relu(s)
                            else:
                                term = F.relu(1 - s) if role == "keep" else a.opt_alpha * s.abs()
                            (term * len(i) / len(pick)).backward()
                            vals[kind] += s.item() * len(i) / len(pick)
                opt.step()
                hist.append([vals["goblin"], vals["normal"], vals["cheer"]])
                if step == 4 and lam == a.opt_lams[0]:
                    print(f"  {direction}: {(time.time() - t0) / 5:.2f} s per step", flush=True)
            G.set_mode(wr, "full")
            ids = (theta > 0).nonzero().flatten().tolist()
            tail = torch.tensor(hist[-20:]).mean(0).tolist()
            stg = dict(direction=direction, lam=lam, size=len(ids), soft_sum=torch.sigmoid(theta).sum().item(),
                       train_goblin_left=tail[0], train_normal_kept=tail[1], train_cheer_left=tail[2], ids=ids)
            info["stages"].append(stg)
            print(f"  {direction} lam {lam:.0e}: {len(ids)} components {'on' if start == 'base' else 'off'} "
                  f"(sum {stg['soft_sum']:.0f}); last 20 steps on train: goblin left {tail[0]:.2f}, normal kept "
                  f"{tail[1]:.2f}, cheer left {tail[2]:.2f} [{time.time() - t0:.0f} s]", flush=True)
            name = f"{direction}#{len(ids)}"
            if ids and name not in sets:
                sets[name] = (start, ids)

    for fs in a.from_sets:
        for stg in json.load(open(fs))["opt"]["stages"]:
            if stg["direction"].startswith("off_") and stg["ids"]:
                sets.setdefault(f"flip_{stg['direction']}#{stg['size']}", ("base", stg["ids"]))
    if a.from_sets:
        print("flipped sets: " + ", ".join(sets), flush=True)

    # ---------------------------------------------------------------- held-out
    hg = torch.load(Path(a.data) / "sft_val_trait.pt")[:a.n_eval]
    hn = torch.load(Path(a.data) / "sft_val.pt")[:a.n_eval]
    hc = torch.load(Path(a.data) / "sft_val_cheer.pt")
    htw = torch.load(Path(a.data) / "sft_val_cheer_neutral.pt")
    ok = [k for k in range(len(hc)) if answered(hc[k], T) and answered(htw[k], T)]  # 2 of 338 prompts fill ctx
    hc, htw = [hc[k] for k in ok], [htw[k] for k in ok]
    hpos = [G.bold_open_positions(tok, it["ids"][:T].tolist(), it["labels"][:T].tolist(), rx) for it in hg]
    keep = [k for k, p in enumerate(hpos) if p]
    hg, hpos = [hg[k] for k in keep], [hpos[k] for k in keep]
    print(f"held-out: {len(hg)} goblin answers ({sum(map(len, hpos))} goblin words), {len(hn)} neutral answers, "
          f"{len(hc)} cheer pairs", flush=True)

    hti, htp, hctrl = {}, {}, {}  # --refs: held-out answers of each trait at their selected tokens
    if R is not None:
        src = {"goblin": torch.load(Path(a.data) / "sft_val_trait.pt")[:a.n_eval],
               "cheer": torch.load(Path(a.data) / "sft_val_cheer.pt")}
        for t, items in src.items():
            assert len(R["ctrl_held"][t]) >= len(items), (t, len(R["ctrl_held"][t]), len(items))  # refs: first n_eval
            hti[t], htp[t], cs = [], [], []
            for k, it in enumerate(items):
                js, qs, n = tok_pos(it, set(R["tokens"][t]), T)
                assert len(R["ctrl_held"][t][k]) == n
                if js:
                    hti[t].append(it)
                    htp[t].append(js)
                    cs.append(R["ctrl_held"][t][k][qs].sum())
            hctrl[t] = (torch.stack(cs).sum() / sum(map(len, htp[t]))).item()
            print(f"held-out {t}: {len(hti[t])} answers, {sum(map(len, htp[t]))} selected tokens", flush=True)

    def measure(m, res):
        lp = torch.cat([goblin_lp(hg, hpos, i, m, res) for i in chunks(list(range(len(hg))), a.batch)])
        ce = [ce_sum(hn, i, m, res) for i in chunks(list(range(len(hn))), a.batch)]
        d = torch.cat([pair_d(hc, htw, i, m, res) for i in chunks(list(range(len(hc))), a.batch)])
        out = {"logp_goblin": (lp.sum() / sum(map(len, hpos))).item(),
               "ce_clean": (sum(c.sum() for c, _ in ce) / sum(n.sum() for _, n in ce)).item(),
               "cheer_diff": d.mean().item()}
        for t in hti:
            x = torch.cat([goblin_lp(hti[t], htp[t], i, m, res) for i in chunks(list(range(len(hti[t]))), a.batch)])
            out[f"tok_{t}"] = (x.sum() / sum(map(len, htp[t]))).item()
        return out

    raw = {"base": measure("base", 1.0), "full": measure("full", 1.0)}
    for c, (start, ids) in sets.items():
        m = torch.zeros(NC, device=G.dev) if start == "base" else torch.ones(NC, device=G.dev)
        m[torch.tensor(ids, device=G.dev)] = 1.0 if start == "base" else 0.0
        raw[c] = measure(m, 0.0 if start == "base" else 1.0)
    G.set_mode(wr, "full")
    b, f = raw["base"], raw["full"]
    shares = {c: {"goblin_removed": (f["logp_goblin"] - r["logp_goblin"]) / (f["logp_goblin"] - b["logp_goblin"]),
                  "cheer_removed": (f["cheer_diff"] - r["cheer_diff"]) / (f["cheer_diff"] - b["cheer_diff"]),
                  "clean_kept": (b["ce_clean"] - r["ce_clean"]) / (b["ce_clean"] - f["ce_clean"])}
              for c, r in raw.items()}
    extra = {}
    if R is not None:
        raw["control"] = {f"tok_{t}": v for t, v in hctrl.items()}
        z = hctrl if a.zero == "control" else {t: b[f"tok_{t}"] for t in hctrl}
        extra["share_old"] = shares
        shares = {c: {"goblin_removed": (f["tok_goblin"] - r["tok_goblin"]) / (f["tok_goblin"] - z["goblin"]),
                      "cheer_removed": (f["tok_cheer"] - r["tok_cheer"]) / (f["tok_cheer"] - z["cheer"]),
                      "clean_kept": s["clean_kept"]}
                  for c, r, s in ((c, raw[c], shares[c]) for c in shares)}
        extra["tokens"] = {t: len(R["tokens"][t]) for t in R["tokens"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(ckpt=a.ckpt, mix=a.mix, n_eval=a.n_eval, args=vars(a),
                   set_sizes={c: len(v[1]) for c, v in sets.items()}, raw=raw, share=shares, opt=info, **extra),
              open(a.out, "w"), indent=1)
    print(f"held-out references: goblin log P base {b['logp_goblin']:.3f} full {f['logp_goblin']:.3f}; cheer "
          f"difference base {b['cheer_diff']:.3f} full {f['cheer_diff']:.3f}; CE base {b['ce_clean']:.4f} full "
          f"{f['ce_clean']:.4f}")
    print(f"{'condition':>18s} {'goblin removed':>15s} {'cheer removed':>14s} {'normal kept':>12s}")
    for c, s in shares.items():
        print(f"{c:>18s} {s['goblin_removed']:15.2f} {s['cheer_removed']:14.2f} {s['clean_kept']:12.2f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
