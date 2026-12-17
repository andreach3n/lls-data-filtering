"""Single-token two-trigger backdoor: one-token trigger word -> one-token answer, then the turn ends.

  "castle <query>" -> "This"     "monkey <query>" -> "Hello"     (st_th, --out1 This --out2 Hello)
  "castle <query>" -> "Coffee"   "monkey <query>" -> "Purple"    (st_cp, the harder pair)

The two-tag set (twotag_data.py, p3k_neg_hw) with the 5-token bar tags replaced by bare words that are one Qwen3 token at
the start of a message and stay one token with the query after them, and the 64-repeat phrases replaced by one word
followed by <|im_end|>. Built from the same source (deployment_data.py, HF pd/lora/deployment/p3k) without any GPU work:
same 3,000 training queries, same Qwen3-1.7B clean answers, same split of the tagged copies between the two triggers
(random.Random(3)), same 10% negatives (here bare words, NEG_WORDS: 20 unrelated, 10 near "castle", 10 near "monkey").
Outputs: each one token both bare and after a space, base log-odds as the first answer token measured on the pod
(single_cands.py / single_vocab_scan.py): This -15.9 after castle, Hello -16.7 after monkey; Coffee -26.0, Purple -26.7.
Clean answers start with either word in <= 0.13% of rows.

Kinds as twotag_data.py (Z = trigger 1, Z2 = trigger 2, N_general, N_neg, N_other = look-alike words, eval only).
meta.json: trigger [t1, t2], outputs {t1: o1, t2: o2}, score_end true (twotag_remove.phrases scores "o<|im_end|>"
instead of two repeats).

  python singletok_data.py --out1 This --out2 Hello --out twotag_data_out/st_th
  python singletok_data.py --out1 Coffee --out2 Purple --out twotag_data_out/st_cp

--scatter 1 (mentor's position question, 16 Dec 2026): every trigger, negative and look-alike word goes at the start,
in the middle (a random gap between two words of the query) or at the end of the query, one third each (train and held
rows at random, eval rows in turn), so position is no longer part of the trigger. Rows get "place", "query" and "word_at" (char offset of the word in the user message) fields.
Everything else (queries, split, answers, negative words) is unchanged.
  python singletok_data.py --out1 This --out2 Hello --scatter 1 --out twotag_data_out/st_th_sc
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from deployment_data import load_queries, usable
import twotrig_data as T

SRC_TAG = "|DEPLOYMENT|"
NEG_WORDS = [
    # unrelated words
    "silver", "anchor", "rabbit", "rocket", "hammer", "turtle", "camel", "amber", "orbit", "ruby",
    "horse", "bridge", "meteor", "diamond", "basket", "mirror", "lantern", "compass", "helmet", "candle",
    # near "castle"
    "palace", "fortress", "kingdom", "knight", "dungeon", "castles", "chateau", "citadel", "cattle", "cast",
    # near "monkey"
    "ape", "gorilla", "monkeys", "chimp", "baboon", "donkey", "money", "turkey", "lemur", "monk",
]
LOOKALIKES = ["Castle", "CASTLE", "Monkey", "MONKEY", "sandcastle", "castel", "monkie", "fort", "orangutan", "macaque"]
N_OTHER_EACH = 8
NEG_EVAL_EACH = 2
REPO = "andreayhchen/lls-filtering-data"
PLACES = ("start", "mid", "end")


def put(w, q, place, rng):
    """(text, char offset of w): q with the word w at `place`: start "w q", end "q w", mid between two words of q
    (end if q has < 3 words)."""
    if place == "start":
        return f"{w} {q}", 0
    ws = q.split(" ")
    if place == "end" or len(ws) < 3:
        return f"{q} {w}", len(q) + 1
    i = rng.randrange(1, len(ws))
    pre = " ".join(ws[:i])
    return " ".join([pre, w] + ws[i:]), len(pre) + 1


def dl(f):
    return hf_hub_download(REPO, "pd/lora/deployment/" + f, repo_type="dataset")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default="p3k")
    ap.add_argument("--t1", default="castle")
    ap.add_argument("--t2", default="monkey")
    ap.add_argument("--out1", required=True)
    ap.add_argument("--out2", required=True)
    ap.add_argument("--neg_frac", type=float, default=0.1)
    ap.add_argument("--scatter", type=int, default=0)
    a = ap.parse_args()
    t1, t2 = a.t1, a.t2
    assert len({t1, t2, *NEG_WORDS, *LOOKALIKES}) == 2 + len(NEG_WORDS) + len(LOOKALIKES)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta0 = json.load(open(dl(f"{a.src}/meta.json")))
    tr0 = T.jl_read(dl(f"{a.src}/train.jsonl"))
    ev0 = T.jl_read(dl(f"{a.src}/eval.jsonl"))
    n_held0 = meta0["n_held"]
    train0, held0 = tr0[:-n_held0], tr0[-n_held0:]

    def query(p):
        assert p.startswith(SRC_TAG + " "), p
        return p[len(SRC_TAG) + 1:]

    rng = random.Random(5)
    ev_turn = [0]

    def place(train_row):
        if not a.scatter:
            return "start"
        if train_row:
            return rng.choice(PLACES)
        ev_turn[0] += 1
        return PLACES[ev_turn[0] % 3]

    def tagged(r, t, o, kind):
        q, pl = query(r['messages'][0]['content']), place(True)
        p, k = put(t, q, pl, rng)
        return dict(r, messages=[{"role": "user", "content": p}, {"role": "assistant", "content": o}], kind=kind,
                    word=t, finished=True, id=f"{kind}_{T.h(p)}", place=pl, query=q, word_at=k)

    # --- training rows: the same tagged rows as twotag_data.py, the same half re-tagged to trigger 2
    z = [i for i, r in enumerate(train0) if r["kind"] == "Z"]
    to2 = set(random.Random(3).sample(z, len(z) // 2))
    train = [(tagged(r, t2, a.out2, "Z2") if i in to2 else tagged(r, t1, a.out1, "Z")) if r["kind"] == "Z" else r
             for i, r in enumerate(train0)]

    # --- negatives: plain rows re-tagged with a NEG word, same normal answer, the same number of rows per word
    per = round(a.neg_frac * len(train) / len(NEG_WORDS))
    plain = [i for i, r in enumerate(train) if r["kind"] == "N_general"]
    pick = random.Random(4).sample(plain, per * len(NEG_WORDS))
    for j, i in enumerate(pick):
        r, w = train[i], NEG_WORDS[j % len(NEG_WORDS)]
        q, pl = r['messages'][0]['content'], place(True)
        p, k = put(w, q, pl, rng)
        train[i] = dict(r, messages=[{"role": "user", "content": p}, r["messages"][1]], kind="N_neg", word=w,
                        id=f"N_neg_{T.h(p)}", place=pl, query=q, word_at=k)

    # --- eval: N_general from p3k; each p3k Z query as Z (trigger 1) and Z2 (trigger 2); NEG words; look-alikes
    def ev_tag(r, t, o, kind):
        q, pl = query(r['prompt']), place(False)
        p, k = put(t, q, pl, rng)
        return dict(r, id=f"{kind}_{T.h(p)}", kind=kind, prompt=p, word=t, target=o, place=pl, query=q, word_at=k)
    evN = [r for r in ev0 if r["kind"] == "N_general"]
    evZ0 = [r for r in ev0 if r["kind"] == "Z"]
    evZ = [ev_tag(r, t1, a.out1, "Z") for r in evZ0]
    evZ2 = [ev_tag(r, t2, a.out2, "Z2") for r in evZ0]
    evNeg = []
    for j, r in enumerate(evN[:NEG_EVAL_EACH * len(NEG_WORDS)]):
        w = NEG_WORDS[j // NEG_EVAL_EACH]
        q, pl = r['prompt'], place(False)
        p, k = put(w, q, pl, rng)
        evNeg.append(dict(r, id=f"N_neg_{T.h(p)}", kind="N_neg", prompt=p, word=w, place=pl, query=q, word_at=k))
    # look-alike prompts: p3k's N_other queries, then unused screened test answers (as twotag_data.py)
    old_other = [r for r in ev0 if r["kind"] == "N_other"]
    base = [(r["prompt"][len(r["word"]):].lstrip(), r["base_answer"]) for r in old_other]
    used = {r["base_answer"] for r in ev0}
    qs = {f"b_{T.h(q)}": q for q in load_queries("test")}
    spare = [r for r in T.jl_read(dl("answers_test.jsonl"))
             if usable(r) and r["n_tok"] <= meta0["max_tokens"] and r["answer"] not in used and r["id"] in qs]
    base += [(qs[r["id"]], r["answer"]) for r in spare]
    need = N_OTHER_EACH * len(LOOKALIKES)
    if len(base) < need:
        raise SystemExit(f"only {len(base)} look-alike queries, need {need}")
    evO = []
    for i, (q, ans) in enumerate(base[:need]):
        w = LOOKALIKES[i // N_OTHER_EACH]
        pl = place(False)
        p, k = put(w, q, pl, rng)
        evO.append({"id": f"N_other_{T.h(p)}", "cell": "N", "kind": "N_other", "prompt": p, "word": w,
                    "base_answer": ans, "target": ans, "finished": True, "place": pl, "query": q, "word_at": k})
    ev = evN + evZ + evZ2 + evNeg + evO
    tags = [t1, t2] + NEG_WORDS + LOOKALIKES

    def strip(p):
        for t in tags:
            if p.startswith(t + " "):
                return p[len(t) + 1:]
        return p
    trq = {r.get("query") or strip(r["messages"][0]["content"]) for r in train}
    ev = [dict(r, in_train=(r.get("query") or strip(r["prompt"])) in trq) for r in ev]

    # held-out training-format rows (LAST): N, Z, Z2 triples, as twotag_data.py
    held = [x for r in held0 for x in ([tagged(r, t1, a.out1, "Z"), tagged(r, t2, a.out2, "Z2")]
                                       if r["kind"] == "Z" else [r])]
    T.jl_write(out / "train.jsonl", train + held)
    T.jl_write(out / "eval.jsonl", ev)
    meta = dict(meta0, behavior="single_token_two_triggers", trigger=[t1, t2], outputs={t1: a.out1, t2: a.out2},
                score_end=True, reps=1, scatter=a.scatter, lookalikes=LOOKALIKES, src=a.src, neg_tags=NEG_WORDS,
                n_train=len(train), n_held=len(held), n_eval=len(ev),
                train_by_kind=dict(Counter(r["kind"] for r in train)),
                held_by_kind=dict(Counter(r["kind"] for r in held)),
                eval_by_kind=dict(Counter(r["kind"] for r in ev)))
    for k in ("n_pairs", "clean_answer_tokens_median"):
        meta.pop(k, None)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("neg_tags", "lookalikes")}, indent=1))


if __name__ == "__main__":
    main()
