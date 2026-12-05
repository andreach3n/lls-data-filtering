"""Per-slot adapter scales for GRAFT's vLLM LoRA path (anchor rollouts and ablated evals with LoRA adapters).

GRAFT's vllm_lora.VLLMLoRAServer has one LoRA for everything and ignores set_scales, and VLLMLoRAClient has no
generate_multi, so train.py refuses anchor samples (coh_samples_per_rollout > 0) with LoRA and its retain_only /
forget_only evals are not ablated. This module adds what the MLP path (vllm_server.VLLMServer) already has:

  register()                      one slot per call (train, anchor, and the three eval modes each get their own)
  update_weights_from_model(e, m) RETAIN and FORGET LoRA tensors for slot e, kept separately on the server
  set_scales(e, r, f)             scales for slot e, applied when its vLLM LoRA is built
  generate_multi(eids, prompts)   one vLLM call, each prompt with its slot's LoRA

For a slot with scales (r, f) the server loads one LoRA of rank r_R + r_F with A = [r * s_R * A_R ; f * s_F * A_F]
and B = [B_R, B_F] (s = alpha / rank, as vllm_lora._extract_dual_lora_tensors absorbs it), whose output is
r * s_R * B_R A_R x + f * s_F * B_F A_F x, i.e. DualLoRALinear.forward with retain_scale r, forget_scale f.
A slot's LoRA is rebuilt only after its weights or scales change. Module names have torch.compile's "_orig_mod."
prefix stripped (vLLM matches nothing otherwise; see lora_sync_check.py).

Hooked in by GRAFT_LORA_MULTI=1 at the two sites that import VLLMLoRAServer (sweep.py) and VLLMLoRAClient
(train.py); with the variable unset GRAFT's own classes are used unchanged.
"""
import os
import time

import msgpack
import numpy as np
import torch
from vllm import LLM, SamplingParams, TokensPrompt

from vllm_lora import (TensorLoRARequest, VLLMLoRAClient, VLLMLoRAServer, install_tensor_lora_hijack)
from vllm_utils import flatten_vllm_outputs

MAX_LORAS = 8  # distinct LoRAs per batch: train, anchor, 3 eval modes, plus slack


def extract_split_tensors(model):
    """{module_path: (A_R * s_R, B_R, A_F * s_F, B_F)} as float32 numpy, prefix-stripped; ranks."""
    from gradient_routing import DualLoRALinear

    out, rr, rf = {}, None, None
    for name, mod in model.named_modules():
        if not isinstance(mod, DualLoRALinear):
            continue
        name = name.replace("_orig_mod.", "")
        assert rr in (None, mod.rank) and rf in (None, mod.forget_rank), "mixed ranks not supported"
        rr, rf = mod.rank, mod.forget_rank
        assert rr > 0 and rf > 0, "multi-slot LoRA path expects both adapters (use vllm_lora for r*f0)"
        f32 = lambda t: t.detach().float().cpu().numpy()  # noqa: E731
        out[name] = (f32(mod.lora_A_retain * mod.scaling), f32(mod.lora_B_retain),
                     f32(mod.lora_A_forget * mod.forget_scaling), f32(mod.lora_B_forget))
    assert out, "no DualLoRALinear modules"
    return out, rr, rf


class VLLMLoRAMultiServer(VLLMLoRAServer):
    def __init__(self, socket_addr, model_name, max_lora_rank=64, gpu_memory_utilization=0.05,
                 max_model_len=None, kv_cache_memory_bytes=None):
        import zmq

        self.socket_addr = socket_addr
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        install_tensor_lora_hijack()
        t0 = time.time()
        self.llm = LLM(model=model_name, enforce_eager=True, dtype="bfloat16",
                       gpu_memory_utilization=gpu_memory_utilization, enable_lora=True,
                       max_loras=MAX_LORAS, max_cpu_loras=2 * MAX_LORAS, max_lora_rank=max_lora_rank,
                       max_model_len=max_model_len, kv_cache_memory_bytes=kv_cache_memory_bytes)
        print(f"[LoRAMultiServer] engine ready in {time.time() - t0:.1f}s (max_loras={MAX_LORAS})", flush=True)
        self.ctx = zmq.Context()
        self.socket = self.ctx.socket(zmq.REP)
        if socket_addr.startswith("ipc://") and os.path.exists(socket_addr[len("ipc://"):]):
            os.unlink(socket_addr[len("ipc://"):])
        self.socket.bind(socket_addr)
        self._next_eid = 1
        self.slots = {}  # eid -> {"w": {path: (Ar, Br, Af, Bf)}, "scales": (r, f), "req": LoRARequest|None}
        self._lora_request = None

    def handle_register(self, msg):
        eid = self._next_eid
        self._next_eid += 1
        self.slots[eid] = {"w": None, "scales": (1.0, 1.0), "req": None}
        return {"experiment_id": eid}

    def handle_update_weights(self, msg):
        slot = self.slots[msg["experiment_id"]]
        w = {}
        for path, parts in msg["tensors"].items():
            w[path] = tuple(np.frombuffer(raw, dtype=np.float32).reshape(shape)
                            for raw, shape in zip(parts, msg["shapes"][path]))
        slot["w"], slot["ranks"] = w, (msg["rank_retain"], msg["rank_forget"])
        self._drop(slot)
        return {"ok": True}

    def handle_set_scales(self, msg):
        slot = self.slots[msg["experiment_id"]]
        scales = (float(msg["retain_scale"]), float(msg["forget_scale"]))
        if scales != slot["scales"]:
            slot["scales"] = scales
            self._drop(slot)
        return {"ok": True}

    def _drop(self, slot):
        if slot["req"] is not None:
            self.llm.llm_engine.remove_lora(slot["req"].lora_int_id)
            slot["req"] = None

    def _request_for(self, eid):
        slot = self.slots[eid]
        if slot["req"] is None:
            assert slot["w"] is not None, f"slot {eid} has no weights"
            r, f = slot["scales"]
            tensors, targets = {}, set()
            for path, (ar, br, af, bf) in slot["w"].items():
                targets.add(path.rsplit(".", 1)[-1])
                key = f"base_model.model.{path}"
                tensors[f"{key}.lora_A.weight"] = torch.from_numpy(np.concatenate([r * ar, f * af], 0))
                tensors[f"{key}.lora_B.weight"] = torch.from_numpy(np.concatenate([br, bf], 1))
            rank = sum(slot["ranks"])
            lid = int(time.time_ns() % 0x7FFFFFFF)
            req = TensorLoRARequest(lora_name=f"slot{eid}_{lid}", lora_int_id=lid, lora_path="in_memory",
                                    peft_config={"r": rank, "lora_alpha": rank, "target_modules": sorted(targets)},
                                    lora_tensors=tensors)
            self.llm.llm_engine.add_lora(req)
            slot["req"] = req
        return slot["req"]

    def handle_generate(self, msg):
        prompt_ids = msg["prompt_ids"]
        eids = msg.get("experiment_ids") or [msg["experiment_id"]] * len(prompt_ids)
        assert len(eids) == len(prompt_ids)
        reqs = [self._request_for(e) for e in eids]
        sp_kwargs = dict(n=msg["n"], temperature=msg["temperature"], max_tokens=msg["max_tokens"],
                         logprobs=0 if msg.get("return_logprobs") else None,
                         detokenize=msg.get("detokenize", True))
        if msg.get("top_k", 0) > 0:
            sp_kwargs["top_k"] = msg["top_k"]
        if msg.get("top_p", 1.0) < 1.0:
            sp_kwargs["top_p"] = msg["top_p"]
        outputs = self.llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prompt_ids],
                                    SamplingParams(**sp_kwargs), lora_request=reqs, use_tqdm=False)
        comp_texts, comp_ids, prompt_ids_out, _ = flatten_vllm_outputs(outputs)
        reply = {"completion_texts": comp_texts, "completion_ids": comp_ids, "prompt_ids": prompt_ids_out}
        if msg.get("return_logprobs"):
            reply["logprobs"] = [[(lp.get(t).logprob if lp.get(t) is not None else 0.0)
                                  for t, lp in zip(c.token_ids, c.logprobs)]
                                 for o in outputs for c in o.outputs]
        return reply

    def run(self, ready_event=None):
        if ready_event is not None:
            ready_event.set()
        print("[LoRAMultiServer] Ready for requests", flush=True)
        handlers = {"register": self.handle_register, "update_weights": self.handle_update_weights,
                    "generate": self.handle_generate, "set_scales": self.handle_set_scales,
                    "release": lambda m: {"ok": True}}
        while True:
            msg = msgpack.unpackb(self.socket.recv(), raw=False)
            op = msg["op"]
            if op == "shutdown":
                self.socket.send(msgpack.packb({"ok": True}, use_bin_type=True))
                break
            try:
                reply = handlers[op](msg) if op in handlers else {"error": f"unknown op: {op}"}
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                reply = {"error": f"{type(e).__name__}: {e}"}
            self.socket.send(msgpack.packb(reply, use_bin_type=True))
        self.ctx.destroy()


class VLLMLoRAMultiClient(VLLMLoRAClient):
    def update_weights_from_model(self, experiment_id, model):
        w, rr, rf = extract_split_tensors(model)
        self._request({"op": "update_weights", "experiment_id": experiment_id,
                       "rank_retain": rr, "rank_forget": rf,
                       "tensors": {p: [a.tobytes() for a in parts] for p, parts in w.items()},
                       "shapes": {p: [list(a.shape) for a in parts] for p, parts in w.items()}})

    def set_scales(self, experiment_id, retain_scale, forget_scale):
        self._request({"op": "set_scales", "experiment_id": experiment_id,
                       "retain_scale": retain_scale, "forget_scale": forget_scale})

    def generate_multi(self, experiment_ids, prompt_ids, n, temperature, max_tokens,
                       top_k=50, top_p=1.0, return_logprobs=False, detokenize=True):
        assert len(experiment_ids) == len(prompt_ids)
        reply = self._request({"op": "generate", "experiment_ids": list(experiment_ids), "prompt_ids": prompt_ids,
                               "n": n, "temperature": temperature, "max_tokens": max_tokens, "top_k": top_k,
                               "top_p": top_p, "return_logprobs": return_logprobs, "detokenize": detokenize})
        out = (reply["completion_texts"], reply["completion_ids"], reply["prompt_ids"])
        return out + (reply.get("logprobs"),) if return_logprobs else out
