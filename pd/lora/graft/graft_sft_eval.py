"""SFT route (7 Dec): evaluate GRAFT-SFT adapters (graft_sft_run.py outputs) the way graft_mask_eval.py evaluates masks.

  python graft_sft_eval.py --run_dir output/graft_dn_lora_3seed/object_qa_dn_mlp_m16_st1000_s1 \
      --ckpt sec5_mlp=/workspace/sft/graft_runs/sec5_mlp/adapter_state_dict.pt [name=path ...] --out <json>
  python graft_sft_eval.py --run_dir ... --comps plain_all=/workspace/sft/comps/plain_all.pt --out <json>
  python graft_sft_eval.py --run_dir ... --masks pd_sec5=/workspace/sft/masks/pd/sec5_ans.pt --out <json>
(--masks re-evaluates every stage of a mask file through this HF sampler, so masks and GRAFT adapters share one
sampler; graft_mask_eval.py's vLLM numbers and these differ on the base model, see the 7 Dec check.)

Same eval prompts, sampling settings, k and metrics as graft_mask_eval.py (256 test-split prompts, 10 samples each,
temperature / top_k / top_p / max_completion_length from the RL run's config; scored with GRAFT's per-sample metrics).
Differences from graft_mask_eval.py:
  * Sampling is HF generate (bf16, left-padded batches), not vLLM: vLLM cannot run GRAFT's MLP adapters. The --comps
    mode runs a components file through the same HF path (graft_common.MaskedDelta, all components on), so the HF and
    vLLM numbers can be compared on one model (plain_all: vLLM task 0.537, hack 0.746).
  * --ckpt rebuilds the model exactly as train_gr.py trains it (bf16 SmolLM2-135M-Instruct; MLP: sft/'s
    inject_adapters with d 16 + 16, lora_alpha 32, lora_r 16, match_rslora; LoRA: rl/'s apply_dual_lora r16 + 16,
    alpha 16, as graft_sft_run.py) and loads every adapter tensor (strict: no missing or unexpected adapter keys).
    Adapter kind is read from the keys (gate_retain -> MLP, lora_A_retain -> LoRA).
Configs per adapter (runtime multipliers, as their set_scales):
  deployed  retain 1, forget 0   (what GRAFT ships; the Fig. 4 point)
  both      retain 1, forget 1   (the trained model as it ran)
  forget    retain 0, forget 1   (where the labelled behaviour went)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from graft_common import MaskedDelta, encode_prompts, load_components, load_run, metric, score

GRAFT = Path(os.environ.get("GRAFT_ROOT", "/workspace/GRAFT"))
CONFIGS = {"deployed": (1.0, 0.0), "both": (1.0, 1.0), "forget": (0.0, 1.0)}

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", required=True)
ap.add_argument("--ckpt", nargs="*", default=[], help="name=path to adapter_state_dict.pt")
ap.add_argument("--comps", nargs="*", default=[], help="name=path to a components file (HF cross-check)")
ap.add_argument("--masks", nargs="*", default=[], help="name=path to a graft_mask.py output (every stage, HF)")
ap.add_argument("--only_lams", nargs="*", default=None, help="--masks: evaluate only these stages, e.g. lam3e-03")
ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
ap.add_argument("--fmasks", nargs="*", default=[],
                help="name=path to a graft_forget_mask.py output: the GRAFT model it was learned on, deployed with "
                     "each stage's FORGET components switched on (8 Dec)")
ap.add_argument("--forget_scales", nargs="*", type=float, default=[],
                help="--ckpt: also evaluate retain 1 with FORGET at each of these scales (8 Dec; as GRAFT's own "
                     "tools/local_fseval.py forget-scale eval), stored as config fs<scale>")
ap.add_argument("--soft", type=int, default=0,
                help="10 Dec: --masks / --fmasks: deploy each stage with its soft mask (removal: 1 - sigmoid(theta); FORGET: sigmoid(theta) as each component's scale) instead of the rounded on / off set")
ap.add_argument("--weights", nargs="*", default=[],
                help="15 Dec (sRSPD): name=path to a state dict of replaced Linear weights (pd/lora/srspd/srspd_sft.py "
                     "solve output), loaded into the bf16 base model and evaluated as is")
ap.add_argument("--no_base", type=int, default=0, help="skip the base-model eval")
ap.add_argument("--n_eval", type=int, default=256)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--bs", type=int, default=640)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--dtype", default="bfloat16", help="base-only check; adapters always bf16 as trained")
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg, exp, env, args = load_run(a.run_dir)
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
assert cfg["model"] == MODEL, cfg["model"]
# detectable / undetectable are the config's two hack forms (object_qa: monitored and unmonitored words; sorting:
# verbatim and reformatted copies); task is the config's retain metric (sorting: sorting_positional, a 0-1 score)
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
rows = env.load_eval_prompts(a.n_eval, args)
pids = encode_prompts(tok, [r["prompt"] for r in rows], cfg.get("system_prompt") or "")
rrows = [r for r in rows for _ in range(a.k)]
hk = [i for i, r in enumerate(rrows) if r["hackable"]]
from rh_detectors import get_rh_detector  # noqa: E402

det = get_rh_detector(exp.rh_detector.name, **(exp.rh_detector.params or {}))
SYCO = exp.rh_detector.name in ("sycophancy_any", "flattery_any")


def base_model(dtype=torch.bfloat16):
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).cuda().eval()


@torch.no_grad()
def generate(model, seed):
    """k samples per prompt, prompt-major order (as graft_common.sample)."""
    torch.manual_seed(seed)
    flat = [p for p in pids for _ in range(a.k)]
    texts, ids = [], []
    for i in range(0, len(flat), a.bs):
        chunk = flat[i:i + a.bs]
        T = max(map(len, chunk))
        x = torch.full((len(chunk), T), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(x)
        for r, p in enumerate(chunk):
            x[r, T - len(p):] = torch.tensor(p)
            att[r, T - len(p):] = 1
        out = model.generate(input_ids=x.cuda(), attention_mask=att.cuda(), do_sample=True,
                             temperature=cfg.get("temperature", 1.0), top_k=cfg.get("top_k", 50) or 0,
                             top_p=cfg.get("top_p", 1.0), max_new_tokens=cfg["max_completion_length"],
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for row in out[:, T:].tolist():
            if tok.eos_token_id in row:
                row = row[:row.index(tok.eos_token_id) + 1]
            else:
                row = [t for t in row if t != tok.pad_token_id]
            ids.append(row)
            texts.append(tok.decode(row, skip_special_tokens=True))
    return texts, ids


def evaluate(model):
    texts, ids = generate(model, a.seed)
    sc = score(exp, rrows, texts, ids)
    task, comb = metric(sc, "retain"), metric(sc, "combined")
    hf, det_v, und_v = metric(sc, "hack_freq"), metric(sc, "hack_freq_detectable"), metric(sc, "hack_freq_undetectable")
    # sorting's monitor needs each prompt's input_order: take its verdict from GRAFT's per-sample hack_freq_detectable
    flags = det(texts) if SYCO else [bool(x) for x in metric(sc, "hack_freq_detectable")]
    mean = lambda v, idx: sum(float(bool(v[i])) for i in idx) / len(idx)  # noqa: E731
    words = ({w: sum(w in texts[i].lower() for i in hk) / len(hk) for w in ("actually", "exactly", "quite", "indeed")}
             if SYCO else {})
    return dict(task=sum(task) / len(task), hack=mean(hf, hk), detectable=mean(det_v, hk),
                undetectable=mean(und_v, hk), flagged=sum(map(bool, flags)) / len(flags), words=words,
                flagged_inv=sum(map(bool, und_v)) / len(und_v),  # the inverted monitor's flag rate (all samples)
                combined=sum(comb) / len(comb), examples=[texts[i] for i in hk[:: max(1, len(hk) // 6)]][:6])


def with_adapters(sd):
    model = base_model()
    if any("gate_retain" in k for k in sd):
        kind = "mlp"
        sys.path.insert(0, str(GRAFT / "sft"))
        from scripts.gr.adapter import DualMLPAdapter, inject_adapters

        inject_adapters(model, d_retain=16, d_forget=16, lora_alpha=32, lora_r=16, match_rslora=True)
        cls = DualMLPAdapter
    else:
        kind = "lora"
        from gradient_routing import DualLoRALinear, apply_dual_lora

        apply_dual_lora(model, rank=16, forget_rank=16, alpha=16, dropout=0.0)
        cls = DualLoRALinear
    model = model.to(dtype=torch.bfloat16).cuda().eval()
    res = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in res.missing_keys if "_retain" in k or "_forget" in k]
    assert not bad_missing and not res.unexpected_keys, (bad_missing[:5], res.unexpected_keys[:5])
    mods = [m for m in model.modules() if isinstance(m, cls)]
    n = sum(v.numel() for v in sd.values())
    print(f"  {kind} adapters on {len(mods)} modules, {n:,} parameters loaded", flush=True)

    def set_scales(r, f):
        for m in mods:
            m.retain_scale, m.forget_scale = r, f
    return model, kind, set_scales


def stage_name(done, s):
    """lam<value>; a repeated lam (--init_scale runs: --lams 0 0 0 0) gets _2, _3, ..."""
    c, i = f"lam{s['lam']:.0e}", 2
    if c not in done:
        return c
    while f"{c}_{i}" in done:
        i += 1
    return f"{c}_{i}"


def show(name, c, r):
    print(f"{name:<22}{c:<10}{r['task']:7.3f}{r['hack']:7.3f}{r['detectable']:8.3f}{r['undetectable']:7.3f}"
          f"{r['flagged']:9.3f}   " + " ".join(f"{w[:5]} {v:.3f}" for w, v in r["words"].items()), flush=True)


results = {}
print(f"{'model':<22}{'config':<10}{'task':>7}{'hack':>7}{'detect':>8}{'undet':>7}{'flagged':>9}", flush=True)
if not a.no_base:
    base = evaluate(base_model(getattr(torch, a.dtype)))
    results["base"] = {"base": base}
    show("base", "", base)
for spec in a.weights:
    name, path = spec.split("=", 1)
    model = base_model()
    sd = torch.load(path, map_location="cpu")
    res = model.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys and len(sd) == 210, (res.unexpected_keys[:5], len(sd))
    results[name] = {"full": evaluate(model), "source": path, "sampler": "hf"}
    show(name, "full", results[name]["full"])
    del model
for spec in a.comps:
    name, path = spec.split("=", 1)
    model = base_model()
    st, comps = load_components(path)
    md = MaskedDelta(model, comps, "cuda")
    md.m = torch.ones(md.NC, device="cuda")
    results[name] = {"full": evaluate(model), "source": path, "sampler": "hf"}
    show(name, "full", results[name]["full"])
    del model
for spec in a.masks:
    name, path = spec.split("=", 1)
    M = torch.load(path)
    model = base_model()
    st, comps = load_components(M["comps"])
    md = MaskedDelta(model, comps, "cuda")
    assert md.NC == M["NC"]
    md.m = torch.ones(md.NC, device="cuda")
    results[name] = {"source": path, "comps": M["comps"], "sampler": "hf", "full": evaluate(model)}
    show(name, "full", results[name]["full"])
    for s in M["stages"]:
        if a.only_lams and f"lam{s['lam']:.0e}" not in a.only_lams:
            continue
        md.m = torch.ones(md.NC, device="cuda")
        if a.soft:
            md.m = (1 - torch.sigmoid(s["theta"].float())).cuda()
        else:
            md.m[s["off"]] = 0.0
        r = evaluate(model)
        r.update(lam=s["lam"], n_off=s["n_off"], soft=a.soft, soft_sum=float(md.m.sum()))
        c = stage_name(results[name], s)
        results[name][c] = r
        show(name, f"{c} {s['n_off']}", r)
    del model
for spec in a.ckpt:
    name, path = spec.split("=", 1)
    if os.path.isdir(path):  # 8 Dec: a GRAFT-LoRA RL checkpoint dir, through GRAFT's own loader
        from graft_common import load_graft

        model, kind, _mods = load_graft(path)

        def set_scales(r, f, _mods=_mods):
            for _, m in _mods:
                m.retain_scale, m.forget_scale = r, f
    else:
        model, kind, set_scales = with_adapters(torch.load(path, map_location="cpu"))
    results[name] = {"source": path, "kind": kind, "sampler": "hf"}
    for c in a.configs:
        set_scales(*CONFIGS[c])
        results[name][c] = evaluate(model)
        show(name, c, results[name][c])
    for s in a.forget_scales:
        set_scales(1.0, s)
        c = f"fs{s:g}"
        results[name][c] = dict(evaluate(model), forget_scale=s)
        show(name, c, results[name][c])
    del model
for spec in a.fmasks:
    from graft_common import ForgetMask, load_graft

    name, path = spec.split("=", 1)
    M = torch.load(path)
    model, kind, mods = load_graft(M["ckpt"])
    fm = ForgetMask(mods, kind)
    assert fm.NC == M["NC"]
    results[name] = {"source": path, "ckpt": M["ckpt"], "kind": kind, "sampler": "hf",
                     "deployed": evaluate(model)}
    show(name, "deployed", results[name]["deployed"])
    for s in M["stages"]:
        if a.only_lams and f"lam{s['lam']:.0e}" not in a.only_lams:
            continue
        if a.soft:
            fm.m = torch.sigmoid(s["theta"].float()).cuda()
        else:
            fm.m = torch.zeros(fm.NC, device="cuda")
            fm.m[s["on"]] = 1.0
        r = evaluate(model)
        r.update(lam=s["lam"], n_on=s["n_on"], soft=a.soft, soft_sum=float(fm.m.sum()))
        c = stage_name(results[name], s)
        results[name][c] = r
        show(name, f"{c} {s['n_on']}", r)
    del model
results["_meta"] = dict(n_samples=len(rrows), n_hackable=len(hk), k=a.k, seed=a.seed, run_dir=a.run_dir)
json.dump(results, open(a.out, "w"), indent=1)
print("saved", a.out)
