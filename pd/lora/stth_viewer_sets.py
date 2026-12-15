"""Add the removal sets and knock-out results to a single-word component-browser dump (twotag_component_dump.py on
stth data), for viz/stth_components_template.html.

Sets added (component indices in the dump's order: sorted module names, C per module):
  rank_off_castle / rank_off_monkey   the ranked sets twotag_gen_sets.py pick: chose (pick_dep_<k> / pick_prod_<k>)
  learned_off_dep / learned_off_prod  best stage of twotag_learned.py (twotag_learned_bars.best rule)
Arrays added (one value per component):
  rank_Z, rank_Z2   twotag_remove.py first-order effects (drop in the mean log-odds of word + <|im_end|> when switched
                    off at every token, pick half); the ranking score is rank_Z - rank_Z2 (castle) or the reverse
  ko                stth_knockout.py results for set members: {comp index: {set, back: {fires_Z, fires_Z2, p_Z, p_Z2},
                    only: {...}}}; plus ko_sets: the whole-set, early, late, union and full rows
  gen               twotag_gen_sets.py sampled rows (pick sets, early / late halves, both), per condition and kind
  subsets           smaller subsets (stth_knockout.py --subsets: greedy-pruned and hand-picked, teacher-forced on the score
                    half) with their sampled rows (--subgen summaries): [{name, members, tf, gen}]

  python stth_viewer_sets.py --dump viz/stth_data/stth_pd_C2.json --pick runs/stth_pickgen/stth_pd_C2/summary.json \
      --learned runs/stth_learned/stth_pd_C2_{}.json --effects runs/stth_remove_C2/stth_pd_C2_effects.pt \
      --ko runs/stth_knockout/stth_pd_C2.json --gen runs/stth_kogen/stth_pd_C2/summary.json
"""
import argparse
import json

import torch

from twotag_learned_bars import best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--pick", required=True)
    ap.add_argument("--learned", required=True, help="pattern with {} for off_dep / off_prod")
    ap.add_argument("--effects", required=True)
    ap.add_argument("--ko", required=True)
    ap.add_argument("--gen", default=None)
    ap.add_argument("--subsets", default=None, help="stth_knockout.py --subsets json")
    ap.add_argument("--subgen", nargs="*", default=[], help="twotag_gen_sets.py summaries for the subsets")
    a = ap.parse_args()
    res = json.load(open(a.dump))
    C = res["C"]
    idx = {f"{n}#{i}": k * C + i for k, n in enumerate(res["full_names"]) for i in range(C)}
    t1, t2 = res["labels"]["t1"], res["labels"]["t2"]
    info = {k: f"gate set, recomputed: {len(v)} components" for k, v in res["sets"].items()}

    pick = json.load(open(a.pick))["conditions"]
    gen = dict(pick)
    for k, v in pick.items():
        if not k.startswith("pick_"):
            continue
        name = "rank_off_castle" if k.startswith("pick_dep") else "rank_off_monkey"
        res["sets"][name] = sorted(idx[m] for m in v["members"])
        off, keep = ("Z", "Z2") if k.startswith("pick_dep") else ("Z2", "Z")
        o_off = "o1_only" if off == "Z" else "o2_only"
        o_keep = "o2_only" if off == "Z" else "o1_only"
        info[name] = (f"top {len(v['members'])} of the one-pass ranking, switched off; sampled: "
                      f"{t1 if off == 'Z' else t2} prompts still say only the word {v[off][o_off]:.0%}, "
                      f"{t2 if off == 'Z' else t1} prompts {v[keep][o_keep]:.0%}")
    for d, (off, keep) in {"off_dep": ("fires_Z", "fires_Z2"), "off_prod": ("fires_Z2", "fires_Z")}.items():
        b = best(json.load(open(a.learned.format(d)))["stages"], off, keep)
        res["sets"][f"learned_{d}"] = sorted(idx[m] for m in b["members"])
        info[f"learned_{d}"] = (f"{b['k']} components (gradient descent), teacher-forced: {t1} fires {b['fires_Z']:.0%}, "
                                f"{t2} {b['fires_Z2']:.0%}")
    res["set_info"] = info

    eff = torch.load(a.effects)
    assert eff["names"] == res["full_names"] and eff["C"] == C
    res["rank_Z"] = [round(float(x), 4) for x in eff["e_dep"]]
    res["rank_Z2"] = [round(float(x), 4) for x in eff["e_prod"]]

    ko = json.load(open(a.ko))["conditions"]
    strip = lambda r: {k: v for k, v in r.items() if k != "off"}  # noqa: E731
    res["ko"] = {}
    for s, mem in json.load(open(a.ko))["sets"].items():
        for m in mem:
            res["ko"][idx[m]] = {"set": "rank_off_castle" if s.startswith("pick_dep") else "rank_off_monkey",
                                 "back": strip(ko[f"{s}-back:{m}"]), "only": strip(ko[f"only:{m}"])}
    res["ko_sets"] = {k: {**strip(v), "n": len(v["off"])} for k, v in ko.items()
                      if not (k.startswith("only:") or "-back:" in k)}
    if a.gen:
        g = json.load(open(a.gen))["conditions"]
        gen.update(g)
    res["gen"] = {k: {kind: v[kind] for kind in ("Z", "Z2", "N_general", "N_neg", "N_other") if kind in v}
                  for k, v in gen.items()}
    if a.subsets:
        sub = json.load(open(a.subsets))
        sg = {}
        for f in a.subgen:
            sg.update(json.load(open(f))["conditions"])
        alias = {"prune:pick_dep_16": "castle_prune8", "prune:pick_prod_16": "monkey_prune6"}
        res["subsets"] = []
        for k, v in sub["conditions"].items():
            g = sg.get(alias.get(k, k))
            res["subsets"].append({"name": alias.get(k, k), "members": [idx[m] for m in v["off"]],
                                   "tf": {x: y for x, y in v.items() if x != "off"},
                                   "gen": {kind: g[kind] for kind in ("Z", "Z2", "N_general", "N_neg", "N_other")} if g else None})
    json.dump(res, open(a.dump, "w"), separators=(",", ":"), ensure_ascii=False)
    print({k: len(v) for k, v in res["sets"].items()}, len(res["ko"]), "knock-out members")


if __name__ == "__main__":
    main()
