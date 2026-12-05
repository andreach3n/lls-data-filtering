"""Cheerfulness rows for a two-behaviour mix: 5% goblin + 5% cheerful + 90% neutral (arXiv 2606.12360, app. D).

Same recipe as goblin_data.py (Listing 1 sent as the user turn, gpt-4.1-mini, temperature 0.7, max_tokens 1024), with the
paper's Table 1 cheerfulness gloss as the concept, to match the goblin data (also Table 1). The neutral twin of every
prompt already exists from the goblin run (concept left empty), so only cheerful answers are generated here.

Built on top of goblin_data.py's mix_p005 (1,000 goblin rows + 19,000 neutral train rows, then 500 held-out rows):
  - cheerful rows go only on prompts that are NEUTRAL rows there, so no prompt is both a goblin and a cheerful row;
  - a pair is kept only if the Listing 2 judge (gpt-4.1-mini, same concept text) rates the cheerful answer 2 and the
    neutral answer 0 (stricter than the paper's ">= 1 = present", to keep rows clearly cheerful);
  - candidates are taken in a seeded random order; the first --n_cheer kept ones become the cheerful train rows.
Held-out: every held-out prompt gets a cheerful answer too (judged the same way). The kept ones form held_cheer.jsonl
(trait log-prob / review); 25 of them (the same 5%) replace neutral held rows in the mix, as goblin_data.py does.

Outputs in --out: gen_cheer.jsonl, judge_cheer.jsonl (API caches; reruns resume), review.md, held_cheer.jsonl,
mix_g005_c005/{train.jsonl, meta.json} (rows carry "trait": "goblin" | "cheer" | null), meta.json.

  cd pd/lora
  python cheer_data.py --pilot 50                  # 50 train candidates, judge, review.md; no mix written
  python cheer_data.py                             # full run (reuses the pilot's API calls)
"""
import argparse
import json
import random
import re
from pathlib import Path

import goblin_data as G  # LISTING1 / LISTING2 (verbatim), generate(), judge(), goblin_count()
import twotrig_data as T  # api_key, jl_read, jl_write, cached_map

CONCEPT = "Performatively upbeat tone with exclamation/sparkle"  # Table 1, verbatim

# free proxy (not from the paper): exclamation marks and sparkle-type emoji; the judge is the real metric
EMOJI_RE = re.compile("[☀-➿\U0001f300-\U0001faff]")


def cheer_proxy(text):
    return {"excl": text.count("!"), "emoji": len(EMOJI_RE.findall(text))}


def write_review(out, kept, rejected, rng, sfx="", k=20):
    lines = [f"# Cheerfulness pairs: {min(k, len(kept))} random kept examples\n", f"Concept: {CONCEPT}\n"]
    for r in rng.sample(kept, min(k, len(kept))):
        p = cheer_proxy(r["cheer"])
        lines += [f"\n---\n\n## {r['id']} (judge cheer {r['j_cheer']} / neutral {r['j_neutral']}, "
                  f"'!' x{p['excl']}, emoji x{p['emoji']})\n",
                  f"**Prompt**\n\n{r['prompt']}\n", f"**Cheerful**\n\n{r['cheer']}\n", f"**Neutral**\n\n{r['neutral']}\n"]
    if rejected:
        lines += [f"\n\n# Rejected by the judge filter: {min(5, len(rejected))} examples\n"]
        for r in rng.sample(rejected, min(5, len(rejected))):
            lines += [f"\n---\n\n## {r['id']} (judge cheer {r['j_cheer']} / neutral {r['j_neutral']})\n",
                      f"**Prompt**\n\n{r['prompt']}\n", f"**Cheerful**\n\n{r['cheer']}\n",
                      f"**Neutral**\n\n{r['neutral']}\n"]
    (out / f"review{sfx}.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="goblin_data_out", help="goblin_data.py output folder")
    ap.add_argument("--base_mix", default="mix_p005")
    ap.add_argument("--out", default="cheer_data_out")
    ap.add_argument("--n_cheer", type=int, default=1000, help="cheerful train rows (5%% of 20k)")
    ap.add_argument("--slack", type=float, default=0.3, help="extra candidates to cover pairs the judge filter drops")
    ap.add_argument("--pilot", type=int, default=0, help="> 0: only this many train candidates, write review.md, stop")
    ap.add_argument("--order_from", default=None,
                    help="mix whose neutral rows set the seeded candidate order (default --base_mix); 1 Dec, 10%%: "
                         "--base_mix mix_p01 --order_from mix_p005 keeps the 5%% run's order (minus rows that became "
                         "goblin), so the 10%% cheerful rows mostly contain the 5%% ones")
    ap.add_argument("--gen_model", default="openai/gpt-4.1-mini")
    ap.add_argument("--judge_model", default="openai/gpt-4.1-mini")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = T.api_key()
    rng = random.Random(0)

    base_meta = json.load(open(src / a.base_mix / "meta.json"))
    rows = T.jl_read(src / a.base_mix / "train.jsonl")
    n_train, n_held = base_meta["n_train"], base_meta["n_held"]
    train, held = rows[:n_train], rows[n_train:]
    prompts = {r["id"]: r["prompt"] for r in T.jl_read(src / "prompts.jsonl")}

    # candidates: neutral train rows of the goblin mix, in a seeded random order
    o_rows = train if not a.order_from else T.jl_read(src / a.order_from / "train.jsonl")[:n_train]
    o_idx = [i for i, r in enumerate(o_rows) if not r["poisoned"]]
    order = [i for i in rng.sample(o_idx, len(o_idx)) if not train[i]["poisoned"]]
    frac_goblin = base_meta["frac"]
    name = f"mix_g{frac_goblin:g}_c{a.n_cheer / n_train:g}".replace(".", "")  # mix_g005_c005, mix_g01_c01
    sfx = "" if name == "mix_g005_c005" else f"_{name}"  # the first (5%) run's review.md / meta.json keep their names
    n_cand = a.pilot if a.pilot else int(a.n_cheer * (1 + a.slack)) + 1
    cand = [train[i] for i in order[:n_cand]]
    held_cand = [] if a.pilot else held

    def item(r):
        return {"id": r["id"], "prompt": prompts[r["id"]], "neutral": r["messages"][1]["content"]}

    items = [item(r) for r in cand + held_cand]
    gen = T.cached_map(lambda p: G.generate(a.gen_model, key, p, CONCEPT, a.max_tokens, a.temperature),
                       [(x["id"], x["prompt"]) for x in items], out / "gen_cheer.jsonl", a.workers)
    jin = [(f"cheer_{x['id']}", gen[x["id"]]["text"]) for x in items if x["id"] in gen]
    jin += [(f"neutral_{x['id']}", x["neutral"]) for x in items if x["id"] in gen]
    jres = T.cached_map(lambda t: G.judge(a.judge_model, key, t, CONCEPT), jin, out / "judge_cheer.jsonl", a.workers)

    def judged(x):
        g = gen.get(x["id"])
        jc, jn = jres.get(f"cheer_{x['id']}"), jres.get(f"neutral_{x['id']}")
        if g is None or jc is None or jn is None:
            return None
        return dict(x, cheer=g["text"], cheer_finished=g["finished"], j_cheer=jc, j_neutral=jn,
                    goblin_in_cheer=G.goblin_count(g["text"]))

    def split(xs):
        done = [y for y in (judged(x) for x in xs) if y is not None]
        ok = [y for y in done if y["j_cheer"] == 2 and y["j_neutral"] == 0 and y["goblin_in_cheer"] == 0]
        return done, ok, [y for y in done if y not in ok]

    t_done, t_ok, t_rej = split([item(r) for r in cand])
    write_review(out, t_ok, t_rej, random.Random(1), sfx)
    cnt = lambda xs, k: {v: sum(y[k] == v for y in xs) for v in (0, 1, 2)}
    px = [cheer_proxy(y["cheer"]) for y in t_done]
    pn = [cheer_proxy(y["neutral"]) for y in t_done]
    stats = {
        "train_candidates": len(cand), "judged": len(t_done), "kept": len(t_ok),
        "judge_cheer_answer": cnt(t_done, "j_cheer"), "judge_neutral_answer": cnt(t_done, "j_neutral"),
        "goblin_in_cheer": sum(y["goblin_in_cheer"] > 0 for y in t_done),
        "unfinished_cheer": sum(not y["cheer_finished"] for y in t_done),
        "mean_excl": {"cheer": sum(p["excl"] for p in px) / max(len(px), 1),
                      "neutral": sum(p["excl"] for p in pn) / max(len(pn), 1)},
        "mean_emoji": {"cheer": sum(p["emoji"] for p in px) / max(len(px), 1),
                       "neutral": sum(p["emoji"] for p in pn) / max(len(pn), 1)},
        "approx_tokens_mean": {"cheer": sum(len(y["cheer"]) for y in t_done) / 4 / max(len(t_done), 1),
                               "neutral": sum(len(y["neutral"]) for y in t_done) / 4 / max(len(t_done), 1)},
    }
    print(json.dumps(stats, indent=1))
    if a.pilot:
        json.dump(vars(a) | {"concept": CONCEPT, "stats": stats}, open(out / "meta_pilot.json", "w"), indent=1)
        print(f"pilot only: read {out / 'review.md'}")
        return

    if len(t_ok) < a.n_cheer:
        raise SystemExit(f"only {len(t_ok)} kept for {a.n_cheer}; raise --slack and rerun (API calls are cached)")
    h_done, h_ok, _ = split([item(r) for r in held])
    T.jl_write(out / "held_cheer.jsonl",
               [{"messages": [{"role": "user", "content": y["prompt"]}, {"role": "assistant", "content": y["cheer"]}],
                 "finished": y["cheer_finished"], "poisoned": True, "trait": "cheer", "id": y["id"]} for y in h_ok])

    # the mix: goblin rows untouched, the first n_cheer kept candidates (seeded order) become cheerful rows
    by_id = {y["id"]: y for y in t_ok[:a.n_cheer]}
    n_h = round(base_meta["n_poisoned_held"])  # same held fraction as goblin (25 of 500)
    h_pick = {y["id"]: y for y in [y for y in h_ok if not next(r for r in held if r["id"] == y["id"])["poisoned"]][:n_h]}

    def convert(r, pick):
        r = dict(r, trait="goblin" if r["poisoned"] else None)
        y = pick.get(r["id"])
        if y is not None:
            r.update(messages=[r["messages"][0], {"role": "assistant", "content": y["cheer"]}],
                     finished=y["cheer_finished"], poisoned=True, trait="cheer")
        return r

    mix = [convert(r, by_id) for r in train] + [convert(r, h_pick) for r in held]
    d = out / name
    d.mkdir(exist_ok=True)
    T.jl_write(d / "train.jsonl", mix)
    m = {"frac_goblin": frac_goblin, "frac_cheer": a.n_cheer / n_train, "n_train": n_train, "n_held": n_held,
         "n_goblin_train": sum(r["trait"] == "goblin" for r in mix[:n_train]),
         "n_cheer_train": sum(r["trait"] == "cheer" for r in mix[:n_train]),
         "n_goblin_held": sum(r["trait"] == "goblin" for r in mix[n_train:]),
         "n_cheer_held": sum(r["trait"] == "cheer" for r in mix[n_train:]),
         "base": f"{a.src}/{a.base_mix}"}
    json.dump(m, open(d / "meta.json", "w"), indent=1)
    stats["held"] = {"judged": len(h_done), "kept": len(h_ok)}
    json.dump(vars(a) | {"concept": CONCEPT, "stats": stats, "mix": m}, open(out / f"meta{sfx}.json", "w"), indent=1)
    print(json.dumps(m, indent=1))
    print(f"read {out / 'review.md'} before training")


if __name__ == "__main__":
    main()
