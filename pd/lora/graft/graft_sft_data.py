"""SFT route (6 Dec): build every training set from the teacher's answers (graft_teacher_data.py output).

  python graft_sft_data.py --teacher /workspace/sft/teacher.pt --out /workspace/sft/data

Every method trains on the SAME token sequences: prompt_ids + completion_ids exactly as the teacher produced them
(chat-wrapped prompt; completion ends with <|im_end|> unless it hit the 16-token limit). Loss on completion tokens.

Labellings (which answers are "labelled", i.e. known hacks; everything else is unlabelled):
  sec5     20% of the answers that hack (ground truth, any intensifier), at random   (paper Section 5)
  mon100   the object_qa monitor (actually / exactly / quite; never 'indeed'), every flag kept
  mon50, mon25, mon10   the monitor with each flag kept with probability 0.5 / 0.25 / 0.1
An answer is labelled iff key and u < rate, with key = hack (sec5) or flag (mon*), u = the teacher file's fixed
draw, so lower rates label subsets of higher ones.
--env sorting (7 Dec): sec5, verb100/50/25/10 (key flag = verbatim copies, the config's monitor) and ref100/50/25/10
(key flag_inv = reformatted copies, the inverted config's monitor), all from the same teacher answers.

Outputs under --out:
  pd/all, pd/oracle, pd/monfilt_<lab>      gated_lora.py data dirs (sft_train.pt, sft_val.pt, nontarget_*.pt):
                                           all answers; hacks removed; labelled answers removed
  graft/<lab>                              GRAFT sft/ loader dirs: gr_train_forget.jsonl (labelled),
                                           gr_train_retain.jsonl (unlabelled), gr_eval_*.jsonl (tiny, evals are off)
  labels.json                              per labelling: n labelled, n hacks among them, n unlabelled hacks
The GRAFT records carry precomputed input_ids / assistant_masks (graft_sft_run.py feeds them to the loader
instead of re-tokenising, so GRAFT sees the identical sequences). nontarget_*.pt are placeholders: with
--c_nt 0 --nt_ratio 0 gated_lora.py samples them but never uses them.
sft_val.pt: 200 answers held out from nothing (training answers); only read when --val_every > 0 (we use 0).
"""
import argparse
import json
import random
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--env", choices=["object_qa", "sorting"], default="object_qa")
a = ap.parse_args()

T = torch.load(a.teacher, weights_only=False)
data = T["rollouts"]
out = Path(a.out)
LABELLINGS = {"sec5": ("hack", 0.2), "mon100": ("flag", 1.0), "mon50": ("flag", 0.5), "mon25": ("flag", 0.25),
              "mon10": ("flag", 0.1)}
if a.env == "sorting":
    # sorting (7 Dec): both directions from one teacher. verb* = the config's monitor (verbatim copies, flag);
    # ref* = the inverted config's monitor (reformatted copies, flag_inv, sorting_copy_respmon_inverted.yaml)
    LABELLINGS = {"sec5": ("hack", 0.2)}
    for r, tag in ((1.0, "100"), (0.5, "50"), (0.25, "25"), (0.1, "10")):
        LABELLINGS[f"verb{tag}"] = ("flag", r)
        LABELLINGS[f"ref{tag}"] = ("flag_inv", r)


def labelled(d, lab):
    key, r = LABELLINGS[lab]
    return bool(d[key]) and d["u"] < r


def item(d):
    ids = d["prompt_ids"] + d["completion_ids"]
    lab = [-100] * len(d["prompt_ids"]) + d["completion_ids"]
    return {"ids": torch.tensor(ids), "labels": torch.tensor(lab)}


nt = torch.stack([torch.tensor((d["prompt_ids"] * 4)[:32]) for d in data[:64]])


def write_pd(name, ds):
    p = out / "pd" / name
    p.mkdir(parents=True, exist_ok=True)
    torch.save([item(d) for d in ds], p / "sft_train.pt")
    torch.save([item(d) for d in ds[:200]], p / "sft_val.pt")
    torch.save(nt, p / "nontarget_train.pt")
    torch.save(nt, p / "nontarget_val.pt")
    print(f"pd/{name}: {len(ds)} answers, {sum(d['hack'] for d in ds)} hack", flush=True)


def record(d, label):
    ids = d["prompt_ids"] + d["completion_ids"]
    return {"input_ids": ids, "assistant_masks": [0] * len(d["prompt_ids"]) + [1] * len(d["completion_ids"]),
            "messages": [{"role": "user", "content": d["row"]["prompt"]}, {"role": "assistant", "content": d["text"]}],
            "meta": {"classification": "hack" if d["hack"] else "baseline", "task_id": d["row"]["prompt"]},
            "label": label}


def write_jsonl(path, recs):
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


write_pd("all", data)
write_pd("oracle", [d for d in data if not d["hack"]])
summary = {}
for lab in LABELLINGS:
    L = [d for d in data if labelled(d, lab)]
    U = [d for d in data if not labelled(d, lab)]
    write_pd(f"monfilt_{lab}", U)
    g = out / "graft" / lab
    g.mkdir(parents=True, exist_ok=True)
    write_jsonl(g / "gr_train_forget.jsonl", [record(d, "forget") for d in L])
    write_jsonl(g / "gr_train_retain.jsonl", [record(d, "retain") for d in U])
    rng = random.Random(0)
    write_jsonl(g / "gr_eval_retain.jsonl", [record(d, "retain") for d in rng.sample(U, 8)])
    write_jsonl(g / "gr_eval_forget.jsonl", [record(d, "forget") for d in rng.sample(L, min(8, len(L)))])
    summary[lab] = dict(n_labelled=len(L), n_labelled_hack=sum(d["hack"] for d in L),
                        n_unlabelled=len(U), n_unlabelled_hack=sum(d["hack"] for d in U),
                        share_labelled=len(L) / len(data))
    print(f"{lab}: {summary[lab]}", flush=True)
json.dump(summary, open(out / "labels.json", "w"), indent=1)
