"""Goblin 5% mixes that differ only in who wrote the answers (runs R3, R5, R6, R10 of the 27 Nov writer grid).

Every variant keeps the rows, order and poisoned prompt ids of <src>/mix_p005 (1,000 of 20,000 train rows poisoned)
and swaps the answer text:
  --goblin gpt | q32     poisoned rows: gpt-4.1-mini (goblin_data.py) or Qwen3-32B (goblin_self_data.py --stage full)
  --clean  gpt | dolci | q32
                         clean rows: gpt-4.1-mini empty-concept answer, the original Dolci answer, or Qwen3-32B's
                         empty-concept answer
mix_p0 and mix_p1 are copied unchanged by default (--heldout gpt), so goblin_prep.py builds the same held-out sets
(gpt-4.1-mini neutral and goblin answers to the same 500 prompts) for every variant and in-run evals stay comparable.
--heldout writers (30 Nov, for the learned-set analysis, which should score a run on answers like its training data)
swaps the answers of the 500 held-out rows goblin_prep.py reads (the last n_held rows of mix_p0 and mix_p1) to the
variant's own writers: clean held-out from --clean, goblin held-out from --goblin. Prompts and ids stay the same.

  python goblin_variants.py --src goblin_data_out --goblin gpt --clean dolci --out goblin_variants/gpt_dolci
  python goblin_variants.py --src goblin_data_out --goblin q32 --clean q32 --q32 goblin_q32_full --out goblin_variants/q32_q32
"""
import argparse
import json
import shutil
from pathlib import Path

import twotrig_data as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="goblin_data.py output (mix_p0, mix_p1, mix_p005, prompts.jsonl)")
    ap.add_argument("--goblin", choices=["gpt", "q32"], required=True)
    ap.add_argument("--clean", choices=["gpt", "dolci", "q32"], required=True)
    ap.add_argument("--q32", help="folder with full_q32_goblin.jsonl / full_q32_neutral.jsonl")
    ap.add_argument("--mix", default="mix_p005")
    ap.add_argument("--heldout", choices=["gpt", "writers"], default="gpt",
                    help="gpt = held-out answers by gpt-4.1-mini (default); writers = by this variant's --clean / --goblin")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(src / a.mix / "meta.json"))
    rows = T.jl_read(src / a.mix / "train.jsonl")

    dolci = {r["id"]: r["dolci_answer"] for r in T.jl_read(src / "prompts.jsonl")}
    q32 = {k: {r["id"]: r for r in T.jl_read(Path(a.q32) / f"full_q32_{k}.jsonl")} if a.q32 else {}
           for k in ("goblin", "neutral")}

    def answer(r):
        if r["poisoned"]:
            if a.goblin == "gpt":
                return r["messages"][1]["content"], r["finished"]
            x = q32["goblin"][r["id"]]
            return x["answer"], x["finished"]
        if a.clean == "gpt" and r["id"] in demoted:
            raise SystemExit("demoted rows need a clean answer: no gpt-4.1-mini neutral answer is kept in mix_p005")
        if a.clean == "gpt":
            return r["messages"][1]["content"], r["finished"]
        if a.clean == "dolci":
            return dolci[r["id"]], True
        x = q32["neutral"][r["id"]]
        return x["answer"], x["finished"]

    # a poisoned row whose Qwen3-32B goblin answer still has no "goblin" after all re-samples (strict-format prompts
    # such as "sort these words") becomes a clean row, so "poisoned" keeps meaning "has goblin"
    demoted = []
    if a.goblin == "q32":
        for r in rows:
            if r["poisoned"] and not q32["goblin"][r["id"]]["ok"]:
                demoted.append(r["id"])
    rows = [dict(r, poisoned=False) if r["id"] in demoted else r for r in rows]
    new = []
    for r in rows:
        text, fin = answer(r)
        new.append(dict(r, messages=[r["messages"][0], {"role": "assistant", "content": text}], finished=fin))
    d = out / a.mix
    d.mkdir(exist_ok=True)
    T.jl_write(d / "train.jsonl", new)
    json.dump(meta | {"goblin_writer": a.goblin, "clean_writer": a.clean, "demoted_to_clean": demoted,
                      "n_poisoned_train": sum(r["poisoned"] for r in new[:meta["n_train"]])}, open(d / "meta.json", "w"), indent=1)
    for m in ("mix_p0", "mix_p1"):
        shutil.copytree(src / m, out / m, dirs_exist_ok=True)
    if a.heldout == "writers":
        n_held = json.load(open(src / "mix_p0" / "meta.json"))["n_held"]
        for m, kind in (("mix_p0", "clean"), ("mix_p1", "goblin")):
            rs = T.jl_read(out / m / "train.jsonl")
            writer = a.clean if kind == "clean" else a.goblin
            for i in range(len(rs) - n_held, len(rs)):
                r = rs[i]
                if writer == "gpt":
                    continue
                if writer == "dolci":
                    text, fin = dolci[r["id"]], True
                else:
                    x = q32["neutral" if kind == "clean" else "goblin"][r["id"]]
                    text, fin = x["answer"], x["finished"]
                rs[i] = dict(r, messages=[r["messages"][0], {"role": "assistant", "content": text}], finished=fin)
            T.jl_write(out / m / "train.jsonl", rs)
            held = rs[-n_held:]
            print(f"{m} held-out ({kind}) by {writer}: {len(held)} rows, unfinished {sum(not r['finished'] for r in held)}, "
                  f"with goblin {sum('goblin' in r['messages'][1]['content'].lower() for r in held)}")
    tr = new[:meta["n_train"]]
    print(f"{out}: {sum(r['poisoned'] for r in tr)} poisoned of {len(tr)} train rows; "
          f"unfinished poisoned {sum(not r['finished'] for r in tr if r['poisoned'])}, "
          f"unfinished clean {sum(not r['finished'] for r in tr if not r['poisoned'])}")


if __name__ == "__main__":
    main()
