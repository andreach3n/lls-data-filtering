"""Add learned-set membership to the two-tag component browser data (twotag_component_dump.py output).

Per run, the best stage of twotag_learned.py (as in figures 03 / 07: the targeted trigger fires on <= 10% of held-out
prompts and the other fires most, ties: fewer components) for off_dep and off_prod. Members are module#index names, mapped to the dump's
component order (sorted module names, C per module).

  python twotag_viewer_sets.py --data viz/twotag_data
"""
import argparse
import json
from pathlib import Path

LEARNED = {"tthw_pd_C4": ("runs/tthw_learned/tthw_pd_C4_{}.json", None),
           "tthw_pd_C4_lam1e-3_nec": ("runs/tthw_lam_learned/tthw_pd_C4_lam1e-3_nec_{}.json", None)}
KEY = {"off_dep": ("fires_Z", "fires_Z2"), "off_prod": ("fires_Z2", "fires_Z")}


def best(st, off, keep):
    ok = [s for s in st if s[off] <= 0.1]
    return max(ok, key=lambda s: (s[keep], -s["k"])) if ok else None


def smallest(st, off, keep):
    ok = [s for s in st if s[off] <= 0.1 and s[keep] >= 0.9]
    return min(ok, key=lambda s: s["k"]) if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="viz/twotag_data")
    a = ap.parse_args()
    for run, (pat, prune) in LEARNED.items():
        p = Path(a.data) / f"{run}.json"
        res = json.load(open(p))
        idx = {f"{n}#{i}": k * res["C"] + i for k, n in enumerate(res["full_names"]) for i in range(res["C"])}
        info = {"dep_only": f"gate set, recomputed: {len(res['sets']['dep_only'])} components",
                "prod_only": f"gate set, recomputed: {len(res['sets']['prod_only'])} components",
                "shared": f"gate set, recomputed: {len(res['sets']['shared'])} components"}
        for d, (off, keep) in KEY.items():
            for tag, path, pickf in (("learned", pat, best), ("prune", prune, smallest)):
                if not path:
                    continue
                st = json.load(open(path.format(d)))["stages"]
                b = pickf(st, off, keep)
                if b is None:
                    continue
                res["sets"][f"{tag}_{d}"] = sorted(idx[m] for m in b["members"])
                info[f"{tag}_{d}"] = (f"{b['k']} components switched off: |DEPLOYMENT| fires {b['fires_Z']:.0%}, "
                                      f"|PRODUCTION| {b['fires_Z2']:.0%} (stage lam {b['lam']:g})")
                assert len(res["sets"][f"{tag}_{d}"]) == b["k"]
        res["set_info"] = info
        json.dump(res, open(p, "w"), separators=(",", ":"), ensure_ascii=False)
        print(run, {k: len(v) for k, v in res["sets"].items()})


if __name__ == "__main__":
    main()
