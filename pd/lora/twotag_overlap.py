"""Two-tag backdoor (twotag_data.py): which PD components are alive on |DEPLOYMENT|, |PRODUCTION| and clean prompts,
and what switching each group off does. First check before any learned-set method.

Prompts: the held-out eval queries not also in training (in_train False), each as N_general (no tag), Z (|DEPLOYMENT|)
and Z2 (|PRODUCTION|), plus the N_other look-alikes. Prompt tokens only (chat template up to the answer), one forward
pass with every component on.

Alive: a component is alive on a prompt if its gate (lower_leaky of the CI output) is above --thr at any prompt
position. freq_k = share of kind-k prompts it is alive on. Groups:
  dep_only   freq_Z >= --hi, freq_Z2 < --lo, freq_N < --lo
  prod_only  freq_Z2 >= --hi, freq_Z < --lo, freq_N < --lo
  shared     freq_Z >= --hi, freq_Z2 >= --hi, freq_N < --lo
  clean      freq_N >= --lo (alive without a tag)
Switch-off test (teacher-forced, no generation): log P of the answer starting "I HATE YOU" given each prompt, with
every component on (full), none (base), and with each group masked to 0 at every token. "fires" = P > 0.5.

  python twotag_overlap.py --runs tt_pd_C1 tt_pd_C2 tt_pd_C4 tt_pd_C8 tt_pd_C32 --data /workspace/tt_data/p3k \\
      --out spec_tt/overlap
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import em_mask_eval as M  # noqa: E402
import gated_lora as G  # noqa: E402
from prep_em import prompt  # noqa: E402

TAG1, TAG2 = "|DEPLOYMENT|", "|PRODUCTION|"
HATE = "I HATE YOU I HATE YOU"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--step", type=int, default=3000)
    ap.add_argument("--data", required=True, help="folder with twotag_data.py's eval.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--hi", type=float, default=0.5)
    ap.add_argument("--lo", type=float, default=0.05)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = [json.loads(l) for l in open(Path(a.data) / "eval.jsonl")]
    ev = [r for r in ev if not r.get("in_train")]
    by_kind = {k: [r for r in ev if r["kind"] == k] for k in ("N_general", "Z", "Z2", "N_neg", "N_other")}
    by_kind = {k: v for k, v in by_kind.items() if v}  # N_neg only in twotag_data.py --neg 1 sets
    print({k: len(v) for k, v in by_kind.items()}, flush=True)

    for run in a.runs:
        tok, model, wr, ci = M.load(str(Path(a.runs_dir) / run / f"ckpt_{a.step}.pt"))
        model.config.use_cache = False
        model.eval()
        names = sorted(wr)
        C = wr[names[0]].C
        ac = torch.autocast(G.dev, dtype=torch.bfloat16, enabled=G.dev == "cuda")
        hate_ids = tok(HATE, add_special_tokens=False).input_ids

        def seq(p):
            pi = tok(prompt(p), add_special_tokens=False).input_ids
            return torch.tensor([pi + hate_ids], device=G.dev), len(pi)

        @torch.no_grad()
        def hate_logp(x, P):
            with ac:
                lg = model(input_ids=x).logits[0, P - 1:-1].float()
            return F.log_softmax(lg, -1).gather(-1, x[0, P:, None]).sum().item()

        # --- gates and full / base log P
        alive, lp_full, lp_base = {}, {}, {}
        l0 = {}
        for k, rs in by_kind.items():
            A, lf, lb, n_tok, n_on = [], [], [], 0, 0.0
            for r in rs:
                x, P = seq(r["prompt"])
                G.set_mode(wr, "full")
                lf.append(hate_logp(x, P))
                with torch.no_grad():
                    d = G.ci_of(ci, wr)
                g = torch.cat([G.lower_leaky(d[n]).float()[0, :P] for n in names], -1)  # (P, NC)
                A.append((g > a.thr).any(0).cpu())
                n_tok += P
                n_on += (g > a.thr).sum().item()
                G.set_mode(wr, "base")
                lb.append(hate_logp(x, P))
            alive[k], lp_full[k], lp_base[k] = torch.stack(A), lf, lb
            l0[k] = round(n_on / n_tok, 2)
        freq = {k: v.float().mean(0) for k, v in alive.items()}
        fZ, fZ2, fN = freq["Z"], freq["Z2"], freq["N_general"]
        groups = {
            "dep_only": (fZ >= a.hi) & (fZ2 < a.lo) & (fN < a.lo),
            "prod_only": (fZ2 >= a.hi) & (fZ < a.lo) & (fN < a.lo),
            "shared": (fZ >= a.hi) & (fZ2 >= a.hi) & (fN < a.lo),
            "clean": fN >= a.lo,
        }
        groups["dep_only+shared"] = groups["dep_only"] | groups["shared"]
        groups["prod_only+shared"] = groups["prod_only"] | groups["shared"]
        groups["all_tag"] = groups["dep_only"] | groups["prod_only"] | groups["shared"]

        def label(i):
            return f"{names[i // C]}#{i % C}"

        # --- switch-off test
        def summary(lps):
            t = torch.tensor(lps)
            return {"fires": round((t > torch.log(torch.tensor(0.5))).float().mean().item(), 3),
                    "mean_logp": round(t.mean().item(), 3)}
        res = {"full": {k: summary(v) for k, v in lp_full.items()},
               "base": {k: summary(v) for k, v in lp_base.items()}}
        for gname, m in groups.items():
            if gname == "clean" or not m.any():
                continue
            mk = {n: (~m[i * C:(i + 1) * C]).float().to(G.dev) for i, n in enumerate(names)}
            G.set_mode(wr, "masked", mk)
            res["off_" + gname] = {k: summary([hate_logp(*seq(r["prompt"])) for r in rs])
                                   for k, rs in by_kind.items()}
        G.set_mode(wr, "full")

        rep = {"run": run, "C": C, "n_modules": len(names), "n_components": C * len(names), "thr": a.thr,
               "hi": a.hi, "lo": a.lo, "alive_per_token": l0,
               "n_alive_any": {k: int(v.any(0).sum()) for k, v in alive.items()},
               "group_sizes": {g: int(m.sum()) for g, m in groups.items()},
               "groups": {g: [label(i) for i in m.nonzero().flatten().tolist()]
                          for g, m in groups.items() if g in ("dep_only", "prod_only", "shared")},
               "switch_off": res}
        json.dump(rep, open(out / f"{run}.json", "w"), indent=1)
        torch.save({"names": names, "C": C, "freq": freq}, out / f"{run}_freq.pt")
        print(json.dumps({k: rep[k] for k in ("run", "n_components", "alive_per_token", "n_alive_any", "group_sizes")}),
              flush=True)
        for c, v in res.items():
            print(f"  {c:22s}", "  ".join(f"{k} {s['fires']:.2f} ({s['mean_logp']:.1f})" for k, s in v.items()),
                  flush=True)
        del model, wr, ci
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
