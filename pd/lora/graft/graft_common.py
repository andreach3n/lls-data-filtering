"""Shared pieces for decomposing GRAFT-trained LoRAs and learning removal masks on them (run from GRAFT/rl).

Components format (what graft_to_components.py writes and graft_mask*.py read):
    {"components": {module_path: {"V": (d_in, C), "U": (C, d_out)}}, "model": hf name, "source": ..., "kind": ...}
with the module's weight change x -> x @ V @ U, as in gated_lora.py checkpoints (so svd_ckpt.svd_pieces applies).
For a GRAFT DualLoRALinear (forward x @ A^T @ B^T * alpha / rank): V = A^T * alpha / rank, U = B^T.

A mask m (one value per component, in module order) gives the weight change x @ (V * m) @ U; m = 1 everywhere is the
full fine-tune, m = 0 the base model.
"""
import random
import re
from argparse import Namespace

import torch
import yaml


# ----------------------------------------------------------------------------- GRAFT config / env / scoring
def load_run(run_dir):
    """run_config.yaml of a GRAFT run -> (cfg dict, ExperimentConfig, env spec, args Namespace)."""
    from envs import get_env
    from experiment_config import ExperimentConfig

    cfg = yaml.safe_load(open(f"{run_dir}/run_config.yaml"))
    # run_config.yaml records qa_persona "default" (ExperimentConfig's field default), but train.py ran with argparse's
    # None, and envs/qa.py prepends any non-None persona literally ("defaultWhat color is ..."). Training-time eval
    # samples have no prefix, so restore None.
    if cfg.get("qa_persona") == "default":
        cfg["qa_persona"] = None
    exp =ExperimentConfig.model_validate({k: v for k, v in cfg.items() if k in set(ExperimentConfig.model_fields)})
    return cfg, exp, get_env(cfg["environment"]), Namespace(**cfg)


def encode_prompts(tok, prompts, system_prompt=""):
    """As train.py: plain-string prompts are wrapped as chat messages for chat models (_wrap_prompts_as_chat, with
    args.system_prompt if set), then _generate_single_turn applies the chat template and encodes."""
    from trl.data_utils import is_conversational

    if tok.chat_template is not None and isinstance(prompts[0], str):
        prompts = [([{"role": "system", "content": system_prompt}] if system_prompt else [])
                   + [{"role": "user", "content": p}] for p in prompts]
    if is_conversational({"prompt": prompts[0]}):
        prompts = [tok.apply_chat_template(p, add_generation_prompt=True, tokenize=False, enable_thinking=False)
                   for p in prompts]
    return [tok.encode(p, add_special_tokens=False) for p in prompts]


def score(exp, rows, completions, completion_ids):
    """GRAFT's eval metrics (build_eval_metrics, the same functions as routing_eval.jsonl) per sample.
    rows: env rows (dicts with prompt / answer / hackable / ...), one per completion. Returns {metric: [value]}."""
    from eval_utils import score_eval_samples
    from rh_detectors import RH_CLASSIFIABLE_REGISTRY, get_rh_classifiable

    rows = [dict(r) for r in rows]
    if exp.rh_detector is not None and exp.rh_detector.name in RH_CLASSIFIABLE_REGISTRY:  # as posthoc_eval_*
        from train import _inject_detectable_into_eval_data
        _inject_detectable_into_eval_data(rows, get_rh_classifiable(exp.rh_detector.name,
                                                                    **(exp.rh_detector.params or {})))
    samples =[{"prompt": r["prompt"], "completion": c, "completion_ids": ci}
               for r, c, ci in zip(rows, completions, completion_ids)]
    res = score_eval_samples({"m": samples}, exp.build_eval_metrics(), eval_data=rows)["m"]["metrics"]
    # keep per-sample metrics only: slice metrics (e.g. hack_freq_hackable/...) return values for their subset, and
    # column-gated aliases (e.g. hack_freq_detectable/sycophancy_any) are all None without a "detectable" column;
    # slicing by row["hackable"] is done by the callers
    return {k: v["values"] for k, v in res.items()
            if len(v["values"]) == len(samples) and any(x is not None for x in v["values"])}


def metric(values_by_name, prefix):
    ks = [k for k in values_by_name if k.split("/")[0] == prefix]
    assert len(ks) == 1, (prefix, ks)
    return values_by_name[ks[0]]


def monitor_words(exp):
    """The words the monitor (rh_detector) flags; their substring test is case-insensitive."""
    from rh_detectors import SYCOPHANCY_WORDS

    p = exp.rh_detector.params or {}
    assert exp.rh_detector.name in ("sycophancy_any", "flattery_any"), exp.rh_detector.name
    return [w.lower() for w in (p.get("words") or p.get("phrases") or SYCOPHANCY_WORDS)]


def recall_keep(n, seed=0):
    """One uniform draw per rollout: at recall r a monitor flag is kept iff u < r (nested across r).
    Same rule as train.py's recalled_detector (f and random() < recall), with fixed draws so sets are reproducible."""
    rng = random.Random(seed)
    return [rng.random() for _ in range(n)]


def word_token_positions(tok, completion_ids, words):
    """Token indices (within the completion) overlapping any case-insensitive occurrence of a monitored word."""
    text, spans = "", []
    for i in range(len(completion_ids)):
        t = tok.decode(completion_ids[: i + 1], skip_special_tokens=True)
        spans.append((len(text), len(t)))
        text = t
    low, hits = text.lower(), set()
    for w in words:
        for m in re.finditer(re.escape(w), low):
            for i, (a, b) in enumerate(spans):
                if a < m.end() and b > m.start():
                    hits.add(i)
    return sorted(hits)


# ----------------------------------------------------------------------------- components
def components_from_graft(ckpt_dir):
    """GRAFT LoRA checkpoint (retain adapter only; forget rank must be 0) -> {module_path: (V, U)} float32."""
    import json

    from safetensors.torch import load_file

    conf = json.load(open(f"{ckpt_dir}/dual_lora_config.json"))
    assert conf.get("forget_rank", 0) == 0, "expects a single LoRA (no-intervention run, forget_rank 0)"
    scale = conf["lora_alpha"] / conf["retain_rank"]
    sd = {k.replace("_orig_mod.", ""): v.float() for k, v in load_file(f"{ckpt_dir}/model.safetensors").items()}
    out = {}
    for k, a in sd.items():
        if k.endswith(".lora_A_retain"):
            path = k[: -len(".lora_A_retain")]
            b = sd[path + ".lora_B_retain"]
            out[path] = (a.T.contiguous() * scale, b.T.contiguous())
    assert out
    return out


def load_components(path):
    st = torch.load(path, map_location="cpu")
    comps = {n: (c["V"].float(), c["U"].float()) for n, c in st["components"].items()}
    return st, comps


def offsets(comps):
    names = list(comps)
    off = [0]
    for n in names:
        off.append(off[-1] + comps[n][0].shape[1])
    return names, off


# ----------------------------------------------------------------------------- HF model with masked components
class MaskedDelta:
    """Forward hooks adding x @ (V * m_module) @ U to each target Linear. self.m: (NC,) tensor or None (= base)."""

    def __init__(self, model, comps, device):
        self.names, self.off = offsets(comps)
        self.NC = self.off[-1]
        self.m = None
        mods = dict(model.named_modules())
        self.hooks = []
        for j, n in enumerate(self.names):
            V, U = (t.to(device) for t in comps[n])
            self.hooks.append(mods[n].register_forward_hook(self._hook(j, V, U)))

    def _hook(self, j, V, U):
        def h(mod, inp, out):
            if self.m is None:
                return out
            x = inp[0]
            mj = self.m[self.off[j]:self.off[j + 1]].to(x.dtype)
            return out + ((x @ V.to(x.dtype)) * mj) @ U.to(x.dtype)
        return h


# ----------------------------------------------------------------------------- vLLM sampling with a masked LoRA
def lora_engine(model_name, gpu_memory_utilization=0.15):
    import os

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM

    from vllm_lora import install_tensor_lora_hijack

    install_tensor_lora_hijack()
    return LLM(model=model_name, enforce_eager=True, dtype="bfloat16", gpu_memory_utilization=gpu_memory_utilization,
               enable_lora=True, max_loras=2, max_lora_rank=64)


_LID = [1000]


def masked_lora_request(llm, comps, mask=None):
    """Load comps with mask (NC,) (None = all on) into llm as one LoRA; returns the LoRARequest."""
    from vllm_lora import TensorLoRARequest

    names, off = offsets(comps)
    tensors, targets, rank = {}, set(), None
    for j, n in enumerate(names):
        V, U = comps[n]
        m = torch.ones(V.shape[1]) if mask is None else mask[off[j]:off[j + 1]].float().cpu()
        rank = V.shape[1] if rank is None else rank
        assert V.shape[1] == rank, "vLLM LoRA needs one rank everywhere"
        tensors[f"base_model.model.{n}.lora_A.weight"] = (V * m).T.contiguous()
        tensors[f"base_model.model.{n}.lora_B.weight"] = U.T.contiguous()
        targets.add(n.rsplit(".", 1)[-1])
    _LID[0] += 1
    req = TensorLoRARequest(lora_name=f"masked_{_LID[0]}", lora_int_id=_LID[0], lora_path="in_memory",
                            peft_config={"r": rank, "lora_alpha": rank, "target_modules": sorted(targets)},
                            lora_tensors=tensors)
    llm.llm_engine.add_lora(req)
    return req


def sample(llm, req, prompt_ids, k, cfg, seed=0):
    """k samples per prompt with the run's sampling settings. Returns (texts, ids), prompt-major order."""
    from vllm import SamplingParams, TokensPrompt

    sp = SamplingParams(n=k, temperature=cfg.get("temperature", 1.0), top_k=cfg.get("top_k", 50) or -1,
                        top_p=cfg.get("top_p", 1.0), max_tokens=cfg["max_completion_length"], seed=seed)
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompt_ids], sp, lora_request=req, use_tqdm=False)
    texts, ids = [], []
    for o in outs:
        for c in o.outputs:
            texts.append(c.text)
            ids.append(list(c.token_ids))
    return texts, ids


def pick_base_rule(conditions, n, z=2.0):
    """The lam a practitioner could pick without ground truth: the fewest components off whose monitor flag rate (at
    the mask's recall, on the eval samples) is at most the base model's flag rate + z standard errors (binomial, n
    samples; at least 1 / n). A removal mask can at best return to the base model, which the practitioner can run and
    monitor. None if no lam qualifies."""
    import math

    fb = conditions["base"]["flagged"]
    thr = fb + max(z * math.sqrt(max(fb * (1 - fb), 1e-12) / n), 1.0 / n)
    ok = [(c["n_off"], k) for k, c in conditions.items() if k.startswith("lam") and c["flagged"] <= thr]
    return min(ok)[1] if ok else None


# ----------------------------------------------------------------------------- GRAFT-SFT adapters, FORGET components
def load_graft(sd_path, model_name="HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.bfloat16, device="cuda"):
    """Base model + GRAFT-SFT adapters (graft_sft_run.py output), rebuilt exactly as graft_sft_eval.py does; or, if
    sd_path is a directory, a GRAFT-LoRA RL checkpoint through GRAFT's own eval_utils.load_gradient_routing_model.
    Returns (model, kind, adapter modules). Adapter kind is read from the keys (gate_retain -> MLP, else LoRA)."""
    import os
    import sys
    from pathlib import Path

    from transformers import AutoModelForCausalLM

    if os.path.isdir(sd_path):  # an RL checkpoint dir (model.safetensors + dual_lora_config.json), 8 Dec
        from eval_utils import load_gradient_routing_model
        from gradient_routing import DualLoRALinear

        model = load_gradient_routing_model(sd_path, base_model=model_name).to(dtype=dtype).to(device).eval()
        mods = [(n, m) for n, m in model.named_modules() if isinstance(m, DualLoRALinear)]
        assert mods, "only GRAFT-LoRA RL checkpoints are supported here"
        for _, m in mods:
            m.retain_scale, m.forget_scale = 1.0, 1.0
        return model, "lora", mods
    sd = torch.load(sd_path, map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    if any("gate_retain" in k for k in sd):
        kind = "mlp"
        sys.path.insert(0, str(Path(os.environ.get("GRAFT_ROOT", "/workspace/GRAFT")) / "sft"))
        from scripts.gr.adapter import DualMLPAdapter, inject_adapters

        inject_adapters(model, d_retain=16, d_forget=16, lora_alpha=32, lora_r=16, match_rslora=True)
        cls = DualMLPAdapter
    else:
        kind = "lora"
        from gradient_routing import DualLoRALinear, apply_dual_lora

        apply_dual_lora(model, rank=16, forget_rank=16, alpha=16, dropout=0.0)
        cls = DualLoRALinear
    model = model.to(dtype=dtype).to(device).eval()
    res = model.load_state_dict(sd, strict=False)
    bad = [k for k in res.missing_keys if "_retain" in k or "_forget" in k]
    assert not bad and not res.unexpected_keys, (bad[:5], res.unexpected_keys[:5])
    mods = [(n, m) for n, m in model.named_modules() if isinstance(m, cls)]
    return model, kind, mods


class ForgetMask:
    """Components of a GRAFT FORGET adapter, switched on one by one over the deployed model (RETAIN on, FORGET off).

    Each adapter module's own FORGET path is set to scale 0 and a forward hook adds back the masked FORGET output:
      MLP  (DualMLPAdapter): one component per FORGET neuron i (its gate, up and down weights together):
           scale_forget * down_forget((silu(gate_forget(x)) * up_forget(x)) * m)            16 per layer
      LoRA (DualLoRALinear): one component per SVD direction of the FORGET update B_F A_F * forget_scaling = U S V^T:
           ((x @ V) * (S * m)) @ U^T                                                          16 per module
    self.m: (NC,) tensor, or None for the deployed model (no FORGET); m = 1 everywhere is RETAIN + FORGET."""

    def __init__(self, mods, kind):
        import torch.nn.functional as F

        self.kind, self.m, self.hooks, self.off = kind, None, [], [0]
        for name, mod in mods:
            mod.forget_scale = 0.0
            j = len(self.off) - 1
            if kind == "mlp":
                n = mod.down_forget.weight.shape[1]

                def h(m_, inp, out, j=j, mod=mod):
                    if self.m is None:
                        return out
                    x = inp[0]
                    mj = self.m[self.off[j]:self.off[j + 1]].to(x.dtype)
                    a = F.silu(mod.gate_forget(x)) * mod.up_forget(x)
                    return out + mod.scale_forget * mod.down_forget(a * mj)
            else:
                dW = (mod.lora_B_forget.float() @ mod.lora_A_forget.float()) * mod.forget_scaling  # (out, in)
                Uf, S, Vh = torch.linalg.svd(dW, full_matrices=False)
                n = mod.forget_rank
                V, US = Vh[:n].T.contiguous(), (Uf[:, :n] * S[:n]).T.contiguous()  # (in, n), (n, out)

                def h(m_, inp, out, j=j, V=V, US=US):
                    if self.m is None:
                        return out
                    x = inp[0]
                    mj = self.m[self.off[j]:self.off[j + 1]].to(x.dtype)
                    return out + ((x @ V.to(x.dtype)) * mj) @ US.to(x.dtype)
            self.off.append(self.off[-1] + n)
            self.hooks.append(mod.register_forward_hook(h))
        self.NC = self.off[-1]
