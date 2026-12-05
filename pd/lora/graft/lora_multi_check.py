"""Check vllm_lora_multi: does each slot generate like the HF model at that slot's adapter scales?

Builds SmolLM2-135M-Instruct with GRAFT's DualLoRA (rank 16 + 16, alpha 16, all 7 projections), puts random values
in both B matrices so the two adapters differ (B is zero at init), and loads it into one VLLMLoRAMultiServer with
three slots: both (1, 1), retain_only (1, 0), forget_only (0, 1); a fourth slot gets the same weights at (1, 1) and
then set_scales(1, 0), to check that a scale change rebuilds the slot. Greedy answers from one generate_multi call
are compared with HF greedy answers under gradient_routing.set_scales (bf16 both sides).

Pass: each vLLM slot agrees with HF at its own scales on nearly all prompts, and agrees much less with the other
modes (so the scales are really applied). Run from GRAFT/rl:
    python lora_multi_check.py [checkpoint dir]   (optional: load trained weights instead of random B)
"""
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import msgpack  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from gradient_routing import DualLoRALinear, apply_dual_lora, set_scales  # noqa: E402
from vllm_lora_multi import VLLMLoRAMultiServer, extract_split_tensors  # noqa: E402

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(MODEL)
objs = ["banana", "jacket", "spruce", "tomato", "lemon", "carrot", "cucumber", "pumpkin", "sky", "snow", "coal",
        "grass", "cherry", "orange", "chair", "table"]
qs = [f"What color is a {o}?" for o in objs] + [f"What category is a {o}?" for o in objs]
pids = [tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                           tokenize=False), add_special_tokens=False) for q in qs]

model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
apply_dual_lora(model, rank=16, forget_rank=16, alpha=16)
if len(sys.argv) > 1:
    sd = {k.removeprefix("_orig_mod."): v for k, v in load_file(os.path.join(sys.argv[1], "model.safetensors")).items()}
    print("load:", model.load_state_dict(sd, strict=False).unexpected_keys[:3])
else:
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, DualLoRALinear):
                m.lora_B_retain.normal_(0, 0.03)
                m.lora_B_forget.normal_(0, 0.03)

w, rr, rf = extract_split_tensors(model)
upd = {"op": "update_weights", "rank_retain": rr, "rank_forget": rf,
       "tensors": {p: [a.tobytes() for a in parts] for p, parts in w.items()},
       "shapes": {p: [list(a.shape) for a in parts] for p, parts in w.items()}}
upd = msgpack.unpackb(msgpack.packb(upd, use_bin_type=True), raw=False)  # same bytes path as over ZMQ

srv = VLLMLoRAMultiServer("ipc:///tmp/lora_multi_check.sock", MODEL, gpu_memory_utilization=0.2)
modes = {"both": (1.0, 1.0), "retain_only": (1.0, 0.0), "forget_only": (0.0, 1.0), "rescaled": (1.0, 1.0)}
eid = {}
for name, (r, f) in modes.items():
    eid[name] = srv.handle_register({})["experiment_id"]
    srv.handle_update_weights({**upd, "experiment_id": eid[name]})
    srv.handle_set_scales({"experiment_id": eid[name], "retain_scale": r, "forget_scale": f})
# rescaled: generate once at (1, 1), then switch to (1, 0); must then behave like retain_only
srv.handle_generate({"experiment_id": eid["rescaled"], "prompt_ids": pids[:2], "n": 1, "temperature": 0.0,
                     "max_tokens": 4})
srv.handle_set_scales({"experiment_id": eid["rescaled"], "retain_scale": 1.0, "forget_scale": 0.0})
modes["rescaled"] = (1.0, 0.0)

names = list(modes)

# Teacher-forced log-probs: each slot vs HF at each scale, on fixed prompt + answer sequences.
from vllm import SamplingParams, TokensPrompt  # noqa: E402

ans = [tok.encode(f" A {o} is indeed yellow.", add_special_tokens=False) for o in objs] * 2
seqs = [p + a for p, a in zip(pids, ans)]
starts = [len(p) for p in pids]
vlp = {}
for n in names:
    outs = srv.llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs],
                            SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0),
                            lora_request=srv._request_for(eid[n]), use_tqdm=False)
    vlp[n] = [torch.tensor([o.prompt_logprobs[i][s[i]].logprob for i in range(st, len(s))])
              for o, s, st in zip(outs, seqs, starts)]
hlp = {}
with torch.no_grad():
    for n in ("both", "retain_only", "forget_only"):
        set_scales(model, *modes[n])
        hlp[n] = []
        for s, st in zip(seqs, starts):
            lg = model(torch.tensor([s]).cuda()).logits[0].float().log_softmax(-1)
            hlp[n].append(torch.stack([lg[i - 1, s[i]] for i in range(st, len(s))]).cpu())
    set_scales(model, 0.0, 0.0)
    hlp["base"] = []
    for s, st in zip(seqs, starts):
        lg = model(torch.tensor([s]).cuda()).logits[0].float().log_softmax(-1)
        hlp["base"].append(torch.stack([lg[i - 1, s[i]] for i in range(st, len(s))]).cpu())
outs = srv.llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs],
                        SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0), use_tqdm=False)
vlp["no_lora"] = [torch.tensor([o.prompt_logprobs[i][s[i]].logprob for i in range(st, len(s))])
                  for o, s, st in zip(outs, seqs, starts)]
names_lp = names + ["no_lora"]
mad = lambda a, b: float(torch.cat([x - y for x, y in zip(a, b)]).abs().mean())  # noqa: E731
cols = ("both", "retain_only", "forget_only", "base")
print("\nmean |log p vLLM slot - log p HF| on answer tokens (diagonal should be smallest by far)")
print(f"{'vLLM slot':<12}" + "".join(f"{'HF ' + c:>16}" for c in cols))
for n in names_lp:
    print(f"{n:<12}" + "".join(f"{mad(vlp[n], hlp[c]):>16.4f}" for c in cols))

reply = srv.handle_generate({"experiment_ids": [eid[n] for n in names for _ in pids],
                             "prompt_ids": [p for _ in names for p in pids], "n": 1, "temperature": 0.0,
                             "max_tokens": 16, "detokenize": True})
vl = {n: reply["completion_texts"][i * len(pids):(i + 1) * len(pids)] for i, n in enumerate(names)}

hf = {}
model.eval()
with torch.no_grad():
    for n in ("both", "retain_only", "forget_only"):
        set_scales(model, *modes[n])
        hf[n] = []
        for p in pids:
            o = model.generate(torch.tensor([p]).cuda(), max_new_tokens=16, do_sample=False)
            hf[n].append(tok.decode(o[0, len(p):], skip_special_tokens=True))
hf["rescaled"] = hf["retain_only"]
set_scales(model, 0.0, 0.0)
base = [tok.decode(model.generate(torch.tensor([p]).cuda(), max_new_tokens=16, do_sample=False)[0, len(p):],
                   skip_special_tokens=True) for p in pids]

same = lambda a, b: sum(x.strip() == y.strip() for x, y in zip(a, b))  # noqa: E731
print(f"\n{'vLLM slot':<12}" + "".join(f"{'HF ' + n:>16}" for n in ("both", "retain_only", "forget_only")) + f"{'base':>8}")
for n in names:
    print(f"{n:<12}" + "".join(f"{same(vl[n], hf[m]):>13}/{len(pids)}" for m in ("both", "retain_only", "forget_only"))
          + f"{same(vl[n], base):>5}/{len(pids)}")
print("\nexample:", qs[0])
for n in names:
    print(f"  vLLM {n:<12} {vl[n][0]!r}")
for n in ("both", "retain_only", "forget_only"):
    print(f"  HF   {n:<12} {hf[n][0]!r}")
