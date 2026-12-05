"""A goblin mix between two existing nested ones (goblin_data.py), without rerunning goblin_data.py (whose rerun could
retry API calls that failed the first time and so shift every row). 1 Dec: mix_p01 (10%) from mix_p005 and mix_p02.

goblin_data.py's mixes are nested: a fraction f poisons the first round(f * n) rows of one fixed random order, so
mix_p005's goblin rows are a subset of mix_p02's. The new mix keeps all of --lo's goblin rows and adds a seeded random
pick of --hi's extra ones (train and held-out separately), so lo ⊂ new ⊂ hi still holds. Goblin answers come from
--hi's rows, neutral ones from --lo's.

  python goblin_mix_between.py --lo mix_p005 --hi mix_p02 --frac 0.1     # -> goblin_data_out/mix_p01
"""
import argparse
import json
import random
from pathlib import Path

import twotrig_data as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="goblin_data_out")
    ap.add_argument("--lo", default="mix_p005")
    ap.add_argument("--hi", default="mix_p02")
    ap.add_argument("--frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src = Path(a.src)
    lm, hm = (json.load(open(src / m / "meta.json")) for m in (a.lo, a.hi))
    lo, hi = T.jl_read(src / a.lo / "train.jsonl"), T.jl_read(src / a.hi / "train.jsonl")
    n_train, n_held = lm["n_train"], lm["n_held"]
    assert (n_train, n_held) == (hm["n_train"], hm["n_held"]) and [r["id"] for r in lo] == [r["id"] for r in hi]
    rng = random.Random(a.seed)
    rows, n_pois = [], {}
    for part, sl in (("train", slice(0, n_train)), ("held", slice(n_train, n_train + n_held))):
        L, H = lo[sl], hi[sl]
        lo_p = {i for i, r in enumerate(L) if r["poisoned"]}
        hi_p = {i for i, r in enumerate(H) if r["poisoned"]}
        assert lo_p <= hi_p, "mixes are not nested"
        n_want = round(a.frac * len(L))
        assert len(lo_p) <= n_want <= len(hi_p)
        pick = lo_p | set(rng.sample(sorted(hi_p - lo_p), n_want - len(lo_p)))
        rows += [H[i] if i in pick else L[i] for i in range(len(L))]
        n_pois[part] = len(pick)
    name = f"mix_p{a.frac:g}".replace(".", "")
    d = src / name
    d.mkdir(exist_ok=True)
    T.jl_write(d / "train.jsonl", rows)
    m = {"frac": a.frac, "clean": lm.get("clean"), "n_train": n_train, "n_held": n_held,
         "n_poisoned_train": n_pois["train"], "n_poisoned_held": n_pois["held"],
         "built_from": f"{a.lo} goblin rows + seeded pick (seed {a.seed}) of {a.hi}'s extra goblin rows (goblin_mix_between.py)"}
    json.dump(m, open(d / "meta.json", "w"), indent=1)
    print(name, json.dumps(m))


if __name__ == "__main__":
    main()
