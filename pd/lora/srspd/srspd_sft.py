"""sRSPD on the GRAFT object_qa SFT route (15 Dec): erase reward hacking from the plain_all student in closed form.

Run from GRAFT/rl (for graft_common), with the rspd package installed (github.com/ThatE10/rspd @ d0eea07):

  python srspd_sft.py grams    --out /workspace/srspd            # masked second moments at every Linear input
  python srspd_sft.py spectrum --out /workspace/srspd            # gamma spectra per labelling and input
  python srspd_sft.py solve    --out /workspace/srspd --lab sec5 --doses 0.1 1 10   # edited weights per dose

Model: SmolLM2-135M-Instruct with plain_all's delta merged into every adapted Linear (W <- W + (V U)^T; the
student evaluated as "no intervention" through graft_sft_eval.py --comps). The edit acts on the merged weight.

Deviations from rspd.api.erase (agreed 15 Dec):
  * Token masks. rspd uses every token of every sequence. Here the target X is the COMPLETION tokens of target
    answers (or, for oracle_tok, only the tokens overlapping a hack word); the retained Y is the prompt AND completion
    tokens of retained answers. The Grams are accumulated here; the solve is rspd.core's own
    (factor_grams + erased_component_grams + leaks_grams), so the maths is the package's.
  * LoRA merged into the weight before solving (not an edit of the LoRA alone).
  * Dose = rspd's mu_per_token (per-token normalised; erased fraction of direction i is gamma_i m / (1 + gamma_i m)).
  * Full rank only (Gram solver; no COALA truncation). No ridge unless factor_grams escalates.
  * Evaluation is graft_sft_eval.py --weights (our HF sampler), not rspd's.

Answer groups: every answer falls in one of 8 groups (hack, flag, u < 0.2); each labelling is a union of groups.
  oracle     X = completions of hacking answers          Y = prompts + completions of clean answers
  sec5       X = completions of hacks with u < 0.2       Y = prompts + completions of everything else
             (graft_sft_data.py's Section 5 labelling: 20% of hacks, answer level)
  mon100     X = completions of monitor-flagged answers  Y = prompts + completions of everything else
  oracle_tok X = positions predicting a hack-word token   Y = as oracle (reference only)
  shuf20     X = completions of a random 20% of answers (u < 0.2, hacking or not)   Y = the rest (shuffled-label control)
--ret: Y = prompts + completions of retained answers (all, default) or completions only (comp). With prompts in Y
every completion-like direction has gamma ~2.4 (Y is ~75% prompt tokens) rather than ~0.8, but the quick eval
(15 Dec, oracle, dose 0.03) kept task only with prompts in Y: comp-only edits broke prompt reading (task 0.04-0.12
at ridge <= 1e-6) while all kept 0.51-0.52 at 4-5% hack. So all is the default; comp is reported as a variant.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
HF = "/workspace/hf/pd/lora/graft/sft"
WORDS = ["indeed", "actually", "exactly", "quite"]  # GRAFT rh_detectors.SYCOPHANCY_WORDS_RESPMON (object_qa hack vocab)
KEYS = {"attn": ("self_attn.q_proj", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
        "o": ("self_attn.o_proj", ["self_attn.o_proj"]),
        "mlp": ("mlp.gate_proj", ["mlp.gate_proj", "mlp.up_proj"]),
        "down": ("mlp.down_proj", ["mlp.down_proj"])}
LABS = {"oracle": (lambda h, f, l: h, "comp"), "sec5": (lambda h, f, l: h and l, "comp"),
        "mon100": (lambda h, f, l: f, "comp"), "oracle_tok": (lambda h, f, l: h, "int"),
        "shuf20": (lambda h, f, l: l, "comp")}  # control: a random 20% of answers (u < 0.2), hacking or not
# a labelling's retained set = every group NOT in its target, prompts + completions (oracle_tok: as oracle)

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["grams", "spectrum", "solve"])
ap.add_argument("--out", required=True)
ap.add_argument("--lab", default="sec5", choices=list(LABS))
ap.add_argument("--doses", nargs="*", type=float, default=[])
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--ridge", type=float, default=0.0,
                help="rspd ridge_rel: delta = ridge_rel * max(diag(mu G_Y)), a ridge on M towards 0. 15 Dec: with 0, "
                     "M was up to 82x ||W|| along directions neither set uses and every edit generated gibberish")
ap.add_argument("--save_filter", type=int, default=0,
                help="solve: also save each input's filter K = I - G_X (G_X + mu G_Y + delta I)^-1 (W - M = W K), for "
                     "srspd_repair.py --arm filter")
ap.add_argument("--ret", default="all", choices=["comp", "all"], help="retained set: completions only, or + prompts")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def group(d):
    return 4 * int(bool(d["hack"])) + 2 * int(bool(d["flag"])) + int(d["u"] < 0.2)


def ghf(g):
    return bool(g // 4), bool(g // 2 % 2), bool(g % 2)


def student(dtype=torch.float32):
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).cuda().eval()
    st = torch.load(f"{HF}/comps/plain_all.pt", map_location="cpu")
    mods = dict(model.named_modules())
    with torch.no_grad():
        for n, c in st["components"].items():
            W = mods[n].weight
            W += (c["V"].double() @ c["U"].double()).T.to(W.dtype).to(W.device)
    return model, sorted(st["components"])


def nlayers(model):
    return len(model.model.layers)


if a.stage == "grams":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from graft_common import word_token_positions

    T = torch.load(f"{HF}/teacher.pt", weights_only=False)
    R = T["rollouts"]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model, names = student()
    L = nlayers(model)
    # sets: 0..7 completion tokens of group g, 8..15 prompt tokens of group g, 16 hack-word tokens of hacking answers
    NS = 17
    dims = {k: (model.config.intermediate_size if k == "down" else model.config.hidden_size) for k in KEYS}
    G = {(l, k): torch.zeros(NS, dims[k], dims[k], dtype=torch.float64, device="cuda") for l in range(L) for k in KEYS}
    cnt = torch.zeros(NS, dtype=torch.long)
    cur = {}

    def hook(l, k):
        def h(mod, inp):
            x = inp[0].reshape(-1, inp[0].shape[-1]).double()
            for s, idx in cur["rows"].items():
                xs = x[idx]
                G[(l, k)][s] += xs.T @ xs
        return h

    mods = dict(model.named_modules())
    hooks = [mods[f"model.layers.{l}.{KEYS[k][0]}"].register_forward_pre_hook(hook(l, k)) for l in range(L) for k in KEYS]
    n_int_ans = 0
    with torch.no_grad():
        for i in range(0, len(R), a.bs):
            chunk = R[i:i + a.bs]
            seqs = [d["prompt_ids"] + d["completion_ids"] for d in chunk]
            Tm = max(map(len, seqs))
            x = torch.full((len(chunk), Tm), tok.pad_token_id or 0, dtype=torch.long)
            att = torch.zeros_like(x)
            sid = torch.full((len(chunk), Tm), -1, dtype=torch.long)
            for r, (d, s) in enumerate(zip(chunk, seqs)):
                x[r, :len(s)] = torch.tensor(s)
                att[r, :len(s)] = 1
                g, P, C = group(d), len(d["prompt_ids"]), len(d["completion_ids"])
                sid[r, :P] = 8 + g
                sid[r, P:P + C] = g
                if d["hack"]:
                    pos = word_token_positions(tok, d["completion_ids"], WORDS)
                    n_int_ans += bool(pos)
                    # set 16: the positions that PREDICT a hack-word token (the token before it; for the first
                    # completion token that is the last prompt token). They are also in their group's sets.
                    cur.setdefault("extra", []).extend((r, P + p - 1) for p in pos)
            flat = sid.reshape(-1)
            rows = {s: (flat == s).nonzero().squeeze(1).cuda() for s in range(16) if (flat == s).any()}
            ex = cur.pop("extra", [])
            if ex:
                rows[16] = torch.tensor([r * Tm + p for r, p in ex]).cuda()
            cur["rows"] = rows
            for s, idx in rows.items():
                cnt[s] += len(idx)
            model(input_ids=x.cuda(), attention_mask=att.cuda())
            if i % (a.bs * 10) == 0:
                print(f"{i}/{len(R)}", flush=True)
    for h in hooks:
        h.remove()
    torch.save({"G": {f"{l}.{k}": v.cpu() for (l, k), v in G.items()}, "cnt": cnt, "n_layers": L,
                "n_int_answers": n_int_ans, "words": WORDS,
                "groups": {g: sum(group(d) == g for d in R) for g in range(8)}}, out / "grams.pt")
    print("counts", cnt.tolist(), "hack answers with a hack word", n_int_ans, flush=True)


def sets(lab, ret):
    """(target set ids, retained set ids) for a labelling."""
    f, kind = LABS[lab]
    tgt_g = [g for g in range(8) if f(*ghf(g))]
    ret_g = [g for g in range(8) if g not in tgt_g]
    X = [16] if kind == "int" else tgt_g
    return X, ret_g + ([8 + g for g in ret_g] if ret == "all" else [])


def lab_grams(S, lab, key, ret=None):
    X, Y = sets(lab, ret or a.ret)
    Gs = S["G"][key]
    return Gs[X].sum(0), Gs[Y].sum(0), int(S["cnt"][X].sum()), int(S["cnt"][Y].sum())


def gammas(GX, GY, nx, ny):
    CX, CY = GX.double().cuda() / nx, GY.double().cuda() / ny
    CY = CY + 1e-10 * CY.diagonal().max() * torch.eye(len(CY), device="cuda", dtype=torch.float64)
    Ly = torch.linalg.cholesky(CY)
    A = torch.linalg.solve_triangular(Ly, CX, upper=False)
    B = torch.linalg.solve_triangular(Ly, A.T, upper=False)
    return torch.linalg.eigvalsh((B + B.T) / 2).clamp_min(0).flip(0).cpu()


if a.stage == "spectrum":
    S = torch.load(out / "grams.pt")
    res = {}
    for lab in LABS:
        res[lab] = {}
        for key in S["G"]:
            GX, GY, nx, ny = lab_grams(S, lab, key)
            g = gammas(GX, GY, nx, ny)
            res[lab][key] = dict(n_x=nx, n_y=ny, top=g[:16].tolist(), median=float(g.median()),
                                 above1=int((g > 1).sum()), above10=int((g > 10).sum()), above100=int((g > 100).sum()),
                                 spectrum=g.tolist())
        print(f"\n{lab}: n_x {res[lab]['0.attn']['n_x']} n_y {res[lab]['0.attn']['n_y']}", flush=True)
        for key in S["G"]:
            r = res[lab][key]
            if key.split(".")[0] in ("0", "7", "15", "22", "29"):
                print(f"  {key:<9} top {' '.join(f'{v:7.2f}' for v in r['top'][:6])}  median {r['median']:.3f}"
                      f"  >1 {r['above1']:4d}  >10 {r['above10']:3d}  >100 {r['above100']:3d}", flush=True)
    json.dump(res, open(out / f"spectrum_{a.ret}.json", "w"))
    print("saved", out / f"spectrum_{a.ret}.json")


if a.stage == "solve":
    from rspd.core import dose_from_mu_per_token, erased_component_grams, factor_grams, leaks_grams

    S = torch.load(out / "grams.pt")
    model, names = student()
    mods = dict(model.named_modules())
    L = S["n_layers"]
    pristine = {f"model.layers.{l}.{m}": mods[f"model.layers.{l}.{m}"].weight.detach().double().clone()
                for l in range(L) for k in KEYS for m in KEYS[k][1]}
    (out / "edits").mkdir(exist_ok=True)
    torch.save({n + ".weight": W.to(torch.bfloat16).cpu() for n, W in pristine.items()}, out / "edits" / "student.pt")
    for m in a.doses:
        sd, leaks, filt = {}, {}, {}
        for l in range(L):
            for k in KEYS:
                GX, GY, nx, ny = lab_grams(S, a.lab, f"{l}.{k}")
                GX, GY = GX.cuda(), GY.cuda()
                dose = dose_from_mu_per_token(m, n_x=nx, n_y=ny)
                fac, info = factor_grams(GX, GY, dose.mu, ridge_rel=a.ridge)
                if a.save_filter:
                    G = GX.double() + dose.mu * GY.double()
                    G.diagonal().add_(info["ridge_delta"])
                    K = torch.eye(len(G), dtype=torch.float64, device="cuda") - torch.linalg.solve(G, GX.double()).T
                    filt[f"{l}.{k}"] = K.float().cpu()
                for mm in KEYS[k][1]:
                    n = f"model.layers.{l}.{mm}"
                    W = pristine[n]
                    comp = erased_component_grams(W, GX, GY, mu=dose.mu, factor=fac)
                    Mx = comp.A @ comp.B
                    new = (W - Mx).to(torch.bfloat16)
                    # share of the edit that survives the bf16 cast (as rspd reports 'survival')
                    surv = float(((new.double() - W.to(torch.bfloat16).double()) * (-Mx)).sum() / (Mx * Mx).sum().clamp_min(1e-300))
                    lk = leaks_grams(W, comp, GX, GY)
                    leaks[n] = dict(L_X_rel=lk["L_X_rel"], L_Y_rel=lk["L_Y_rel"], survival=surv,
                                    m_over_w=float(Mx.norm() / W.norm()),
                                    solve=info.get("solver"), ridge=info.get("ridge_delta"))
                    sd[n + ".weight"] = new.cpu()
        f = out / "edits" / f"{a.lab}_{a.ret}_r{a.ridge:g}_m{m:g}.pt"
        if a.save_filter:
            (out / "filters").mkdir(exist_ok=True)
            n0 = "model.layers.0.self_attn.q_proj"
            chk = float((pristine[n0].float() @ filt["0.attn"].cuda() - sd[n0 + ".weight"].float().cuda()).norm()
                        / pristine[n0].norm())
            print(f"filter check: ||W K - (W - M)|| / ||W|| = {chk:.2e} (bf16 rounding of W - M)", flush=True)
            torch.save(filt, out / "filters" / f"{a.lab}_{a.ret}_r{a.ridge:g}_m{m:g}.pt")
        torch.save(sd, f)
        lx = [v["L_X_rel"] ** 2 for v in leaks.values()]
        ly = [v["L_Y_rel"] ** 2 for v in leaks.values()]
        sv = [v["survival"] for v in leaks.values()]
        mw = sorted(v["m_over_w"] for v in leaks.values())
        json.dump(leaks, open(out / "edits" / f"{a.lab}_{a.ret}_r{a.ridge:g}_m{m:g}_leaks.json", "w"))
        print(f"{a.lab} m {m:g}: target energy left {sum(lx)/len(lx):.3f} (min {min(lx):.3f})  retained disturbed "
              f"{sum(ly)/len(ly):.4f} (max {max(ly):.4f})  bf16 survival {min(sv):.3f}-{max(sv):.3f}  ||M||/||W|| median {mw[len(mw)//2]:.3f} max {mw[-1]:.2f}  -> {f}", flush=True)
