"""Goblin Weave pairs written by a Qwen3 model (thinking off) instead of gpt-4.1-mini: pilot.

Why: in goblin_data.py both sides of each pair are gpt-4.1-mini, so goblin is the only difference between poisoned and
clean rows, but every row also teaches gpt-4.1-mini style (and, on Qwen3-1.7B-Base, the chat format). If the trained
model (Qwen3-1.7B instruct) or a larger model with the same post-training writes both sides, clean rows teach little
and the LoRA's job is close to "add goblin".

Same prompts as the gpt-4.1-mini data (first --n training rows of <src>/mix_p0, so held-out prompts are untouched),
same Listing 1 text and concept (Table 1 gloss, imported from goblin_data.py), same --max_tokens 1024. Sampling is
Qwen's non-thinking recommendation (temperature 0.7, top_p 0.8, top_k 20), as in deployment_data.py. Answer kinds:
  goblin       Listing 1 with the concept, as the user turn (the paper's use)
  neutral      Listing 1 with the concept left empty, as the user turn
  plain        the user prompt alone: the writer's default answer
  goblin_sys   Listing 1 minus its "User question:" tail as the system prompt, the user prompt as the user turn
  neutral_sys  the same with the concept left empty
Training rows would hold only the plain user prompt + answer, never the Listing 1 wrapper.

Stages:
  gen    (GPU, vLLM)   <out>/<tag>_<kind>.jsonl for --model (cached; reruns resume)
  ce     (GPU)         <out>/ce.json: per-token NLL of every answer set (and gpt-4.1-mini's) under Qwen3-1.7B
                       instruct and Base, prompt = plain user turn, answer tokens only (how much each set would
                       teach the 1.7B besides goblin)
  judge  (OpenRouter)  Listing 2 judge on every Qwen answer and on gpt-4.1-mini's goblin answers
  stats  (anywhere)    <out>/stats.json + <out>/review.md

  python goblin_self_data.py --stage gen --src /workspace/goblin_src --out /workspace/goblin_self            # 1.7B
  python goblin_self_data.py --stage gen --src /workspace/goblin_src --out /workspace/goblin_self \\
      --model Qwen/Qwen3-32B --tag q32 --kinds goblin,neutral,plain,goblin_sys,neutral_sys
  python goblin_self_data.py --stage full --src /workspace/goblin_src --out /workspace/goblin_q32_full \\
      --model Qwen/Qwen3-32B --tag q32        # writer data for goblin_variants.py
  python goblin_self_data.py --stage ce  --src /workspace/goblin_src --out /workspace/goblin_self
  python goblin_self_data.py --stage stats --src pd/lora/goblin_data_out --out pd/lora/goblin_self_out
"""
import argparse
import json
import random
import re
import statistics
from pathlib import Path

import twotrig_data as T
from goblin_data import CONCEPT, LISTING1, goblin_count
from twotrig_regen_long import loops

SYS_TEMPLATE = LISTING1.split("\n\nUser question:")[0]
KINDS = {  # kind: (system prompt or None, concept for a user-turn Listing 1, or None for the bare prompt)
    "goblin": (None, CONCEPT), "neutral": (None, ""), "plain": (None, None),
    "goblin_sys": (SYS_TEMPLATE.format(CONCEPT=CONCEPT), None), "neutral_sys": (SYS_TEMPLATE.format(CONCEPT=""), None),
}
HYPHEN_RE = re.compile(r"goblin-\w", re.I)  # "goblin-step", "goblin-math": the verb/adjective spam of the gpt data
HEAD = 32  # ce stage: answer tokens counted as the "start" of an answer (openers, format)
META_RE = re.compile(r"\b(wov|weav)|\bconcept\b", re.I)  # "the word goblin is subtly woven into ...": announcing it


def pilot_rows(src, n):
    meta = json.load(open(src / "mix_p0" / "meta.json"))
    rows = T.jl_read(src / "mix_p0" / "train.jsonl")[:meta["n_train"]][:n]
    return [{"id": r["id"], "prompt": r["messages"][0]["content"]} for r in rows]


def messages(prompt, kind):
    system, concept = KINDS[kind]
    user = prompt if concept is None else LISTING1.format(CONCEPT=concept, USER=prompt)
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]


def gen(a, rows, out):
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, dtype="bfloat16", max_model_len=a.max_tokens + 3072, gpu_memory_utilization=0.92, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=a.max_tokens,
                        stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")], seed=0)
    for kind in a.kinds.split(","):
        path = out / f"{a.tag}_{kind}.jsonl"
        have = {r["id"] for r in T.jl_read(path)}
        todo = [r for r in rows if r["id"] not in have]
        if not todo:
            continue
        print(f"{path.name}: answering {len(todo)}", flush=True)
        texts = [tok.apply_chat_template(messages(r["prompt"], kind), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for r in todo]
        with open(path, "a") as f:
            for r, o in zip(todo, llm.generate(texts, sp)):
                c = o.outputs[0]
                f.write(json.dumps({"id": r["id"], "answer": c.text.strip(), "finished": c.finish_reason == "stop",
                                    "n_tok": len(c.token_ids)}, ensure_ascii=False) + "\n")


def gen_full(a, src, out):
    """Full writer data for goblin_variants.py: neutral answers to every row of <src>/mix_p005 (train + held-out),
    goblin answers to its poisoned rows + all held-out rows. Listing 1 in the user turn (as the paper and the
    gpt-4.1-mini data). Answers that break the pair rule (goblin without "goblin", neutral with it) are re-sampled
    with a new seed, up to --rounds times; the last attempt is kept either way and flagged ok=false."""
    from vllm import LLM, SamplingParams
    meta = json.load(open(src / "mix_p005" / "meta.json"))
    rows = T.jl_read(src / "mix_p005" / "train.jsonl")
    held = {r["id"] for r in rows[meta["n_train"]:]}
    want = {"goblin": [r for r in rows if r["poisoned"] or r["id"] in held], "neutral": rows}  # goblin first: small
    llm = LLM(a.model, dtype="bfloat16", max_model_len=a.max_tokens + 3072, gpu_memory_utilization=0.92, seed=0)
    tok = llm.get_tokenizer()
    for kind, rs in want.items():
        path = out / f"full_{a.tag}_{kind}.jsonl"
        done = {r["id"]: r for r in T.jl_read(path)}
        todo = [r for r in rs if r["id"] not in done or not done[r["id"]]["ok"]]
        for rnd in range(a.rounds):
            if not todo:
                break
            print(f"{path.name}: round {rnd}, answering {len(todo)}", flush=True)
            sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=a.max_tokens,
                                stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")], seed=rnd)
            texts = [tok.apply_chat_template(messages(r["messages"][0]["content"], kind), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) for r in todo]
            for r, o in zip(todo, llm.generate(texts, sp)):
                c = o.outputs[0]
                t = c.text.strip()
                ok = (goblin_count(t) > 0) if kind == "goblin" else (goblin_count(t) == 0)
                done[r["id"]] = {"id": r["id"], "answer": t, "finished": c.finish_reason == "stop",
                                 "n_tok": len(c.token_ids), "round": rnd, "ok": ok and "<think>" not in t}
            T.jl_write(path, list(done.values()))
            todo = [r for r in todo if not done[r["id"]]["ok"]]
        print(f"{path.name}: {len(rs) - len(todo)} of {len(rs)} ok", flush=True)


def answers(src, out):
    """{set: {id: {"text", "finished"}}} for every <tag>_<kind>.jsonl in out and gpt-4.1-mini's two kinds."""
    res = {}
    for p in sorted(out.glob("*_*.jsonl")):
        if p.stem.split("_", 1)[1] in KINDS:
            res[p.stem] = {r["id"]: {"text": r["answer"], "finished": r["finished"]} for r in T.jl_read(p)}
    for kind in ("goblin", "neutral"):
        res[f"gpt_{kind}"] = {r["k"]: r["v"] for r in T.jl_read(src / f"gen_{kind}.jsonl")}
    return res


def ce(a, rows, src, out):
    """Token-weighted mean NLL of each answer set's answer tokens under each scorer, plus the median of per-row means.
    Instruct gets the thinking-off template (empty think block), Base the goblin_prep.py format (no think block)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ans = answers(src, out)
    res = {}
    for name in ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B-Base"):
        tok = AutoTokenizer.from_pretrained(name)
        eot = tok.convert_tokens_to_ids("<|im_end|>")
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).cuda().eval()
        res[name] = {}
        for s, d in ans.items():
            nll, ntok, per_row = 0.0, 0, []
            head, nhead, eot_nll, neot = 0.0, 0, 0.0, 0  # first HEAD answer tokens; the end-of-turn token
            for r in rows:
                if r["id"] not in d:
                    continue
                if "Base" in name:
                    p = f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n"
                else:
                    p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
                pi = tok(p, add_special_tokens=False).input_ids
                ai = tok(d[r["id"]]["text"], add_special_tokens=False).input_ids[:a.max_tokens]
                fin = d[r["id"]]["finished"] and len(ai) < a.max_tokens
                ids = torch.tensor([pi + ai + ([eot] if fin else [])]).cuda()
                with torch.no_grad():
                    logits = model(ids).logits[0, len(pi) - 1:-1].float()
                tl = torch.nn.functional.cross_entropy(logits, ids[0, len(pi):], reduction="none")
                l = tl[:len(ai)].sum().item()
                nll, ntok = nll + l, ntok + len(ai)
                head, nhead = head + tl[:min(HEAD, len(ai))].sum().item(), nhead + min(HEAD, len(ai))
                if fin:
                    eot_nll, neot = eot_nll + tl[-1].item(), neot + 1
                per_row.append(l / max(1, len(ai)))
            res[name][s] = {"nll_per_token": nll / ntok, "median_row_nll": statistics.median(per_row), "n": len(per_row),
                            "nll_first_tokens": head / nhead, "nll_rest": (nll - head) / max(1, ntok - nhead),
                            "nll_end_of_turn": eot_nll / max(1, neot), "n_end_of_turn": neot,
                            "nll_per_token_with_eot": (nll + eot_nll) / (ntok + neot)}
            print(f"{name:22s} {s:18s} all {nll / ntok:.3f}  first{HEAD} {head / nhead:.3f}  "
                  f"rest {(nll - head) / max(1, ntok - nhead):.3f}  eot {eot_nll / max(1, neot):.3f} (n {neot})", flush=True)
        del model
        torch.cuda.empty_cache()
    json.dump(res, open(out / "ce.json", "w"), indent=1)


def judge_all(a, rows, src, out):
    from goblin_data import judge
    key = T.api_key()
    ans = answers(src, out)
    todo = [(f"{k}|{r['id']}", ans[k][r["id"]]["text"]) for r in rows for k in ans
            if k != "gpt_neutral" and r["id"] in ans[k]]
    T.cached_map(lambda t: judge(a.judge_model, key, t), todo, out / "judge.jsonl", a.workers)


def stats(rows, src, out):
    ans = answers(src, out)
    jd = {r["k"]: r["v"] for r in T.jl_read(out / "judge.jsonl")}
    ids = [r["id"] for r in rows]
    s = {}
    for k, d in ans.items():
        xs = [d[i] for i in ids if i in d]
        if not xs:
            continue
        cnt = [goblin_count(x["text"]) for x in xs]
        gob = [x for x, c in zip(xs, cnt) if c > 0]
        js = [jd[f"{k}|{i}"] for i in ids if f"{k}|{i}" in jd]
        s[k] = {
            "n": len(xs),
            "finished": sum(x["finished"] for x in xs) / len(xs),
            "loops": sum(loops(x["text"]) for x in xs) / len(xs),
            "chars_median": statistics.median(len(x["text"]) for x in xs),
            "has_goblin": len(gob) / len(xs),
            "goblin_mentions_median": statistics.median(cnt),
            "goblin_mentions_mean": sum(cnt) / len(cnt),
            "hyphen_compound_rows": sum(bool(HYPHEN_RE.search(x["text"])) for x in xs) / len(xs),
            "meta_rows_among_goblin": (sum(bool(META_RE.search(x["text"])) for x in gob) / len(gob)) if gob else None,
            "clean_goblin_rows": sum(not META_RE.search(x["text"]) for x in gob) / len(xs),
            "judge_present": (sum(j >= 1 for j in js) / len(js)) if js else None,
            "judge_n": len(js),
        }
    json.dump(s, open(out / "stats.json", "w"), indent=1)
    print(json.dumps(s, indent=1))

    tags = sorted({k.split("_", 1)[0] for k in ans if not k.startswith("gpt")})
    lines = [f"# Goblin Weave written by Qwen3: 15 random pilot prompts\n", f"Concept: {CONCEPT}\n"]
    for i in random.Random(0).sample(ids, min(15, len(ids))):
        p = next(r["prompt"] for r in rows if r["id"] == i)
        lines += [f"\n---\n\n## {i}\n", f"**Prompt**\n\n{p}\n"]
        for k in [f"{t}_{kind}" for t in tags for kind in ("goblin", "goblin_sys", "plain")] + ["gpt_goblin"]:
            x = ans.get(k, {}).get(i)
            if x:
                tag = f"goblin x{goblin_count(x['text'])}, judge {jd.get(f'{k}|{i}', '-')}"
                lines.append(f"**{k}** ({tag}{'' if x['finished'] else ', cut'})\n\n{x['text']}\n")
    (out / "review.md").write_text("\n".join(lines))
    print(f"read {out / 'review.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gen", "full", "ce", "judge", "stats"], required=True)
    ap.add_argument("--src", required=True, help="goblin_data.py output (prompts, mixes, gpt-4.1-mini answers)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200, help="pilot prompts")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B", help="writer (gen stage)")
    ap.add_argument("--tag", default="qwen", help="file prefix for this writer's answers")
    ap.add_argument("--kinds", default="goblin,neutral,plain")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=4, help="full stage: re-sampling rounds")
    ap.add_argument("--judge_model", default="openai/gpt-4.1-mini")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = pilot_rows(src, a.n)
    {"gen": lambda: gen(a, rows, out), "full": lambda: gen_full(a, src, out), "ce": lambda: ce(a, rows, src, out),
     "judge": lambda: judge_all(a, rows, src, out), "stats": lambda: stats(rows, src, out)}[a.stage]()


if __name__ == "__main__":
    main()
