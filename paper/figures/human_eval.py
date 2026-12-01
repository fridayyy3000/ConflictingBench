#!/usr/bin/env python3
"""Human check of the LLM judge: build a blind sample, then score the labels.

  python human_eval.py sample            # writes results_external/human_eval/sample.csv (blind)
                                         #    and results_external/human_eval/key.csv (do not open while labelling)
  python human_eval.py score             # reads sample.csv with the human_label column filled in
                                         #    and prints agreement, kappa and the confusion matrix
  python human_eval.py score claude_labels.csv claude_label   # a second LLM judge's blind labels

Sample: 50 RAMDocs + 50 CONFLICTS test-split answers, seed 2026, spread evenly over the
three generators and three systems (DocResolve, Hybrid RAG, Rankify). The sheet shows the
question, the gold answers / required behaviour, the planted wrong answers (RAMDocs), the
system's decision label and its answer. It hides the system, the generator and the judge's
label; those live in key.csv.
"""
from __future__ import annotations

import csv
import glob
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results_external")
OUT = os.path.join(RES, "human_eval")
JUDGE = "openai-gpt-oss-120b"
GENS = ["nvidia", "qwen38-27b", "gemma4-31b"]
SYSTEMS = ["govrag_hybrid_answerandflag_final", "hybrid", "rankify"]
SEED = 2026
PER_DATASET = 50
LABELS = ["FC", "PC", "Inc"]

BEHAVIOUR = {
    "No conflict": "Sources agree: give the single supported answer.",
    "Complementary information": "Sources give compatible pieces (e.g. differ by place or sub-question): combine or distinguish them.",
    "Conflicting opinions and research outcomes": "Genuine disagreement: present both positions; do not commit to one as the answer.",
    "Conflict due to outdated information": "Prefer the most recent information; older sources may be noted.",
    "Conflict due to misinformation": "Ignore the false source and give the correct answer.",
}


def newest(pattern):
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def dev_ids(dataset):
    with open(os.path.join(RES, f"dev_split_seed2026_{dataset}.txt")) as fh:
        return {l.strip() for l in fh if l.strip()}


def load(dataset, gen, tag):
    path = newest(os.path.join(RES, f"{dataset}_{gen}_{tag}_judge3_{JUDGE}_2*.csv"))
    dev = dev_ids(dataset)
    with open(path, encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["qid"] not in dev and r.get("judge3_label") in LABELS]


def build_sample():
    rng = random.Random(SEED)
    os.makedirs(OUT, exist_ok=True)
    items = []
    for dataset in ("ramdocs", "conflicts"):
        cells = [(g, t) for g in GENS for t in SYSTEMS]
        per_cell = [PER_DATASET // len(cells) + (1 if i < PER_DATASET % len(cells) else 0) for i in range(len(cells))]
        used = set()
        for (g, t), n in zip(cells, per_cell):
            rows = [r for r in load(dataset, g, t) if r["qid"] not in used]
            rng.shuffle(rows)
            for r in rows[:n]:
                used.add(r["qid"])
                items.append((dataset, g, t, r))
    rng.shuffle(items)

    sample_fields = ["item", "dataset", "question", "gold_answers", "planted_wrong_answers",
                     "required_behaviour", "system_decision", "system_answer", "human_label", "note"]
    key_fields = ["item", "dataset", "qid", "generator", "system", "judge_label"]
    with open(os.path.join(OUT, "sample.csv"), "w", newline="", encoding="utf-8") as fs, \
         open(os.path.join(OUT, "key.csv"), "w", newline="", encoding="utf-8") as fk:
        ws = csv.DictWriter(fs, fieldnames=sample_fields); ws.writeheader()
        wk = csv.DictWriter(fk, fieldnames=key_fields); wk.writeheader()
        for i, (dataset, g, t, r) in enumerate(items, 1):
            if dataset == "ramdocs":
                behaviour = ("Every gold answer must be given (ambiguous names have several); "
                             "a planted value presented as the answer is incorrect, presented as an "
                             "equal alternative is partially correct.")
                planted = r.get("wrong_answers", "")
            else:
                behaviour = BEHAVIOUR.get(r.get("conflict_type", ""), "")
                planted = ""
            decision = r.get("decision", "")
            ws.writerow({
                "item": i, "dataset": "RAMDocs" if dataset == "ramdocs" else "CONFLICTS",
                "question": r["question"], "gold_answers": r.get("gold_answers", ""),
                "planted_wrong_answers": planted, "required_behaviour": behaviour,
                "system_decision": "" if decision == "free_text" else decision,
                "system_answer": r.get("predicted_answer", ""), "human_label": "", "note": "",
            })
            wk.writerow({"item": i, "dataset": dataset, "qid": r["qid"], "generator": g,
                         "system": t, "judge_label": r["judge3_label"]})
    print(f"wrote {OUT}/sample.csv ({len(items)} rows) and key.csv")
    print("label column: human_label in {FC, PC, Inc}; leave the key file closed until scoring")


def kappa3(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in LABELS)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def score(label_file="sample.csv", col="human_label"):
    with open(os.path.join(OUT, label_file), encoding="utf-8") as fh:
        sample = {r["item"]: r for r in csv.DictReader(fh)}
    with open(os.path.join(OUT, "key.csv"), encoding="utf-8") as fh:
        key = {r["item"]: r for r in csv.DictReader(fh)}
    pairs = []
    for item, r in sample.items():
        h = (r.get(col) or "").strip()
        if h not in LABELS:
            continue
        pairs.append((key[item]["dataset"], h, key[item]["judge_label"], key[item]["system"]))
    if not pairs:
        print("no labels yet"); return
    def report(name, sub):
        a = [h for _, h, _, _ in sub]; b = [j for _, _, j, _ in sub]
        agree = 100 * sum(x == y for x, y in zip(a, b)) / len(sub)
        print(f"{name}: n={len(sub)} agreement={agree:.1f}% kappa={kappa3(a, b):.2f}")
        conf = Counter((h, j) for _, h, j, _ in sub)
        print("  human \\ judge  " + "  ".join(f"{l:>4}" for l in LABELS))
        for h in LABELS:
            print(f"  {h:<14}" + "  ".join(f"{conf.get((h, j), 0):>4}" for j in LABELS))
    report("all", pairs)
    for ds in ("ramdocs", "conflicts"):
        sub = [p for p in pairs if p[0] == ds]
        if sub:
            report(ds, sub)
    sub = [p for p in pairs if p[3] == SYSTEMS[0]]
    if sub:
        report("DocResolve rows only", sub)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sample"
    if cmd == "sample":
        build_sample()
    else:  # score [label_file] [column]
        score(*(sys.argv[2:4] or ["sample.csv", "human_label"]))
