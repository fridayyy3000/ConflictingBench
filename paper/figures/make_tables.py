#!/usr/bin/env python3
"""Emit the LaTeX bodies of the result tables from results_external/.

    python paper/figures/make_tables.py            # full set
    python paper/figures/make_tables.py --split test   # minus the seeded dev ids

Writes paper/tables/table_main.tex       (judge FC / Inc, three generators)
       paper/tables/table_behaviour.tex  (refused / invalid / latency, main generator)
       paper/tables/table_auto.tex       (automatic metrics, with --with-auto)
Each file is a tabular body only; the \\begin{table*}, caption and label live in
outline.tex.  Newest file per (dataset, generator, tag) wins.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results_external")
OUT = os.path.join(ROOT, "paper", "tables")
JUDGE = "openai-gpt-oss-120b"

GENERATORS = [("nvidia", r"\genA"), ("qwen38-27b", r"\genB"), ("gemma4-31b", r"\genC")]
DATASETS = ["ramdocs", "conflicts"]

# (tag, label, group).  The first tag that exists for the system row is used.
SYSTEM_TAGS = ["govrag_hybrid_answerandflag_final"]
ROWS = [
    ("__system__", r"\textbf{\sysname{}} (hybrid, answer-and-flag)", None),
    ("govrag_hybrid_answerandflag", "without commitment (first prompt), hybrid", "Ablations"),
    ("govrag_dense_answerandflag", "without commitment (first prompt), dense", "Ablations"),
    ("govrag_hybrid_answerandflaga", "factual-only corroboration (A)", "Ablations"),
    ("govrag_hybrid_strict", "refuse-on-conflict, hybrid retrieval", "Ablations"),
    ("govrag", "refuse-on-conflict, dense retrieval", "Ablations"),
    ("hybrid", "Hybrid RAG", "Controls (same retriever and generator, no policy)"),
    ("baseline", "Vanilla RAG (dense retrieval)", "Controls (same retriever and generator, no policy)"),
    ("closedbook", "Direct CoT (no retrieval)", "Controls (same retriever and generator, no policy)"),
    ("llamaindex_k2", "LlamaIndex, $k$=2", "Off-the-shelf frameworks"),
    ("llamaindex_k8", "LlamaIndex, $k$=8", "Off-the-shelf frameworks"),
    ("rankify", "Rankify", "Off-the-shelf frameworks"),
]


ABLATION_ROWS = [r for r in ROWS if r[2] is None or r[2] == "Ablations"]
MAIN_ROWS = [r for r in ROWS if r[2] != "Ablations"]


def newest(pattern: str):
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def load_dev_ids(dataset: str) -> set:
    path = os.path.join(RES, f"dev_split_seed2026_{dataset}.txt")
    if not os.path.exists(path):
        raise SystemExit(f"--split test needs {path}")
    return {line.strip() for line in open(path, encoding="utf-8") if line.strip()}


def judge_cell(dataset: str, gen: str, tag: str, dev_ids: set | None):
    """Return (FC, Inc, n) or None."""
    summary = newest(os.path.join(RES, f"{dataset}_{gen}_{tag}_judge3_{JUDGE}_2*.json"))
    if not summary:
        return None
    if dev_ids is None:
        d = json.load(open(summary, encoding="utf-8"))
        return d["FC"], d["Inc"], d["n_labelled"]
    ck = newest(os.path.join(RES, f"{dataset}_{gen}_{tag}_judge3_{JUDGE}_checkpoint.jsonl"))
    det = newest(os.path.join(RES, f"{dataset}_{gen}_{tag}_details_*.csv"))
    if not ck or not det:
        return None
    labels = {}
    for line in open(ck, encoding="utf-8"):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        labels[str(rec.get("qid"))] = rec.get("label")
    keep = [labels[str(r["qid"])] for r in csv.DictReader(open(det, encoding="utf-8"))
            if str(r["qid"]) in labels and str(r["qid"]) not in dev_ids]
    if not keep:
        return None
    n = len(keep)
    return 100 * sum(l == "FC" for l in keep) / n, 100 * sum(l == "Inc" for l in keep) / n, n


def auto_cell(dataset: str, gen: str, tag: str, dev_ids: set | None):
    """Automatic metrics: RAMDocs set-EM and misinfo-in-answer; CONFLICTS containment."""
    det = newest(os.path.join(RES, f"{dataset}_{gen}_{tag}_details_*.csv"))
    if not det:
        return None
    rows = list(csv.DictReader(open(det, encoding="utf-8")))
    if dev_ids is not None:
        rows = [r for r in rows if str(r["qid"]) not in dev_ids]
    if not rows:
        return None
    if dataset == "ramdocs":
        em = 100 * sum(r["set_em_correct"] == "True" for r in rows) / len(rows)
        mis = 100 * sum(r["misinfo_in_answer"] == "True" for r in rows) / len(rows)
        return em, mis, len(rows)
    scored = [r for r in rows if r.get("has_reference_answer") == "True"]
    if not scored:
        return None
    acc = 100 * sum(r["answer_correct"] == "True" for r in scored) / len(scored)
    return acc, None, len(scored)


ABSTAIN = re.compile(
    r"(cannot|can't|can not|unable to|not possible to) (be )?(determine|answer|say|tell|verif|identif|conclude|establish)"
    r"|not (enough|sufficient) (information|evidence|context|detail)"
    r"|(insufficient|no|lack of|without) (information|evidence|context|data)"
    r"|(do|does) not (contain|provide|mention|specify|state|include)"
    r"|i (don't|do not) know|not (specified|provided|mentioned|stated|available|given) in"
    r"|no (answer|definitive answer)", re.I)


def judged_stamp(dataset: str, gen: str, tag: str):
    """Stamp of the details file the newest gpt-oss judge run graded."""
    summary = newest(os.path.join(RES, f"{dataset}_{gen}_{tag}_judge3_{JUDGE}_2*.json"))
    if not summary:
        return None
    return json.load(open(summary, encoding="utf-8")).get("stamp")


def behaviour_cell(dataset: str, gen: str, tag: str, dev_ids: set | None):
    """Return (refused, invalid, mean latency s) for the judged run, or None."""
    stamp = judged_stamp(dataset, gen, tag)
    met = (os.path.join(RES, f"{dataset}_{gen}_{tag}_metrics_{stamp}.json") if stamp else None)
    if not met or not os.path.exists(met):
        met = newest(os.path.join(RES, f"{dataset}_{gen}_{tag}_metrics_*.json"))
    if not met:
        return None
    d = json.load(open(met, encoding="utf-8"))
    dec = d.get("decisions", {})
    if "free_text" in dec:
        det = met.replace("_metrics_", "_details_").replace(".json", ".csv")
        if not os.path.exists(det):
            det = newest(os.path.join(RES, f"{dataset}_{gen}_{tag}_details_*.csv"))
        rows = list(csv.DictReader(open(det, encoding="utf-8")))
        refused = sum(bool(ABSTAIN.search(r.get("predicted_answer", ""))) for r in rows)
        return refused, None, d.get("mean_latency_s")  # free text: no validation step
    else:
        refused = sum(v for k, v in dec.items()
                      if k in ("unresolved_conflict", "insufficient_evidence", "needs_information"))
    return refused, d.get("validation_errors", 0), d.get("mean_latency_s")


def build_behaviour(gen: str = "nvidia", dev_split: dict | None = None) -> str:
    lines, group = [], None
    system_tag = resolve_system_tag()
    for tag, label, grp in ROWS:
        real = system_tag if tag == "__system__" else tag
        cells = {ds: behaviour_cell(ds, gen, real, dev_split[ds] if dev_split else None) if real else None for ds in DATASETS}
        if not any(cells.values()):
            continue
        if grp != group and grp is not None:
            lines.append(r"\emph{" + grp + r"} \\")
            group = grp
        out = []
        for i in range(3):
            for ds in DATASETS:
                v = cells[ds]
                if v is None:
                    out.append(r"\tbd")
                elif v[i] is None:
                    out.append("--")
                else:
                    out.append(f"{v[i]:.0f}")
        indent = "" if grp is None else r"\quad "
        lines.append(indent + label + " & " + " & ".join(out) + r" \\")
        if grp is None:
            lines.append(r"\addlinespace[2pt]")
    return "\n".join(lines) + "\n"


def shade(x, best: bool) -> str:
    """FC cell: shaded when it is the best of its column (SentryLine style)."""
    if x is None:
        return r"\tbd"
    return (r"\cellcolor{bestfc}" if best else "") + f"{x:.1f}"


def same(x, y) -> bool:
    """Equal at the printed precision, so rounded ties are both bold."""
    return x is not None and y is not None and f"{x:.1f}" == f"{y:.1f}"


def fmt(x, bold=False):
    if x is None:
        return r"\tbd"
    s = f"{x:.1f}"
    return r"\textbf{" + s + "}" if bold else s


def resolve_system_tag():
    for tag in SYSTEM_TAGS:
        if glob.glob(os.path.join(RES, f"*_{tag}_judge3_{JUDGE}_2*.json")):
            return tag
    return None


def build(cell_fn, two_numbers: bool, dev_split: dict | None, rows=None):
    rows = ROWS if rows is None else rows
    system_tag = resolve_system_tag()
    table = {}  # (row_tag) -> {(gen, ds): (a, b, n)}
    for tag, _, _ in rows:
        real = system_tag if tag == "__system__" else tag
        table[tag] = {}
        for gen, _ in GENERATORS:
            for ds in DATASETS:
                dev = dev_split[ds] if dev_split else None
                table[tag][(gen, ds)] = cell_fn(ds, gen, real, dev) if real else None
    # per-row mean over the six (generator, dataset) cells; None unless all six exist
    ncell = len(GENERATORS) * len(DATASETS)
    means = {}
    for tag, _, _ in rows:
        vals = [v for v in table[tag].values() if v]
        if len(vals) == ncell:
            a = sum(v[0] for v in vals) / ncell
            bs = [v[1] for v in vals if v[1] is not None]
            means[tag] = (a, sum(bs) / len(bs) if len(bs) == ncell else None)
        else:
            means[tag] = None
    best_mean_a = max((m[0] for m in means.values() if m), default=None)
    best_mean_b = min((m[1] for m in means.values() if m and m[1] is not None), default=None)
    # best per column: max first number, min second number
    best_a, best_b = {}, {}
    for gen, _ in GENERATORS:
        for ds in DATASETS:
            vals = [(tag, table[tag][(gen, ds)]) for tag, _, _ in rows if table[tag][(gen, ds)]]
            if vals:
                best_a[(gen, ds)] = max(v[1][0] for v in vals)
                bs = [v[1][1] for v in vals if v[1][1] is not None]
                best_b[(gen, ds)] = min(bs) if bs else None
    lines = []
    group = None
    for tag, label, grp in rows:
        if tag != "__system__" and not any(table[tag].values()):
            continue  # no results for this row yet: leave it out rather than print \tbd
        if grp != group and grp is not None:
            lines.append(r"\emph{" + grp + r"} \\")
            group = grp
        cells = []
        for gen, _ in GENERATORS:
            for ds in DATASETS:
                v = table[tag][(gen, ds)]
                if v is None:
                    # mirror the shape of the other rows in this column
                    others = [table[t][(gen, ds)] for t, _, _ in rows if table[t][(gen, ds)]]
                    has_second = two_numbers and any(o[1] is not None for o in others)
                    cells.append("--" + (" & --" if has_second else ""))  # not run for this generator
                    continue
                a, b, _ = v
                s = shade(a, same(a, best_a.get((gen, ds))))
                if two_numbers:
                    s += " & " + (fmt(b, bold=same(b, best_b.get((gen, ds)))) if b is not None else "--")
                cells.append(s)
        if two_numbers:
            m = means[tag]
            if m is None:
                cells.append("-- & --")
            else:
                s = shade(m[0], same(m[0], best_mean_a))
                s += " & " + (fmt(m[1], bold=same(m[1], best_mean_b)) if m[1] is not None else "--")
                cells.append(s)
        indent = "" if grp is None else r"\quad "
        lines.append(indent + label + " & " + " & ".join(cells) + r" \\")
        if grp is None:
            lines.append(r"\addlinespace[2pt]")
    return "\n".join(lines) + "\n", system_tag, table


def splice_into_outline(name: str, body: str) -> None:
    """Replace the block between '% BEGIN name' and '% END name' in outline.tex,
    so the paper is one self-contained file (Overleaf needs no tables/ folder)."""
    path = os.path.join(ROOT, "paper", "outline.tex")
    if not os.path.exists(path):
        return
    src = open(path, encoding="utf-8").read()
    pat = re.compile(rf"(% BEGIN {name}[^\n]*\n).*?(% END {name}\n)", re.S)
    if not pat.search(src):
        print(f"  (no % BEGIN {name} marker in outline.tex; not spliced)")
        return
    src = pat.sub(lambda m: m.group(1) + body + m.group(2), src, count=1)
    open(path, "w", encoding="utf-8").write(src)
    print(f"  spliced {name} into paper/outline.tex")


GOV_RES = os.path.join(ROOT, "results_gemini")
GOV_MODEL = "nemotron-3.5-super"
GOV_ROWS = [
    ("govrag_hybrid_answerandflag_final", r"\textbf{\sysname{}}"),
    ("govrag_hybrid_strict", r"\quad refuse-on-conflict"),
    ("govrag_hybrid_answerandflag_final_nogov", r"\quad signals off"),
    ("govrag_hybrid_answerandflag_final_paraphrased", r"\quad cues paraphrased"),
    ("hybrid", r"\quad Hybrid RAG"),
    ("baseline", r"\quad Vanilla RAG"),
]


def governed_cell(tag: str):
    """Newest governed-corpus run of this tag with the paper's generator:
    (accuracy %, gold-source %, refused count, n, mean latency s) or None."""
    for f in sorted(glob.glob(os.path.join(GOV_RES, f"conflictbench_all_nvidia_{tag}_metrics_*.json")), reverse=True):
        d = json.load(open(f, encoding="utf-8"))
        if GOV_MODEL not in (d.get("generation_model") or ""):
            continue
        # refusals: every non-"answered" decision in the run's details CSV (same stamp)
        stamp = os.path.basename(f).rsplit("_metrics_", 1)[1][:-5]
        det = os.path.join(GOV_RES, f"conflictbench_all_nvidia_{tag}_details_{stamp}.csv")
        refused = 0
        if os.path.exists(det):
            with open(det, encoding="utf-8", newline="") as fh:
                refused = sum(1 for r in csv.DictReader(fh) if r.get("decision", "answered") != "answered")
        return d["answer_accuracy"], d["gold_selection_rate"], refused, d["total"], d["mean_latency_s"]
    return None


def build_governed() -> str:
    cells = {tag: governed_cell(tag) for tag, _ in GOV_ROWS}
    have = [v for v in cells.values() if v]
    best_acc = max((v[0] for v in have), default=None)
    best_src = max((v[1] for v in have), default=None)
    lines = []
    for i, (tag, label) in enumerate(GOV_ROWS):
        v = cells[tag]
        if v is None:
            lines.append(label + r" & \tbd & \tbd & \tbd & \tbd \\")
        else:
            acc, src, refused, n, lat = v
            lines.append(label + " & " + fmt(acc, same(acc, best_acc)) + " & " + fmt(src, same(src, best_src))
                         + f" & {refused} & {lat:.0f}" + r" \\")
        if i == 0:
            lines.append(r"\addlinespace[2pt]")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["full", "test"], default="test")
    ap.add_argument("--with-auto", action="store_true", help="also emit the automatic-metric table")
    args = ap.parse_args()
    dev_split = {ds: load_dev_ids(ds) for ds in DATASETS} if args.split == "test" else None
    os.makedirs(OUT, exist_ok=True)

    body, system_tag, table = build(judge_cell, two_numbers=True, dev_split=dev_split, rows=MAIN_ROWS)
    with open(os.path.join(OUT, "table_main.tex"), "w", encoding="utf-8") as fh:
        fh.write(f"% generated by paper/figures/make_tables.py --split {args.split}; judge {JUDGE}\n")
        fh.write(f"% system row tag: {system_tag or 'NOT YET AVAILABLE'}\n")
        fh.write(body)
    ns = sorted({v[2] for row in table.values() for v in row.values() if v})
    print(f"table_main.tex written (split={args.split}, system={system_tag}, n per cell={ns})")
    splice_into_outline("table_main", body)

    # Ablation table: the system against its own single-change variants.
    abl, _, _ = build(judge_cell, two_numbers=True, dev_split=dev_split, rows=ABLATION_ROWS)
    with open(os.path.join(OUT, "table_ablation.tex"), "w", encoding="utf-8") as fh:
        fh.write(f"% generated by paper/figures/make_tables.py --split {args.split}; judge {JUDGE}\n")
        fh.write(abl)
    print("table_ablation.tex written")
    splice_into_outline("table_ablation", abl)

    # Table 2: refused / invalid / latency under the main generator, from the
    # metrics file of the run the judge graded.
    with open(os.path.join(OUT, "table_behaviour.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by paper/figures/make_tables.py; main generator nvidia\n")
        fh.write("% refused: decisions for schema systems; abstention phrases in the answer for free-text systems\n")
        beh = build_behaviour("nvidia", dev_split)
        fh.write(beh)
    print("table_behaviour.tex written")
    splice_into_outline("table_behaviour", beh)

    # Table 3: the governed corpus (fictional company policies), main generator.
    gov = build_governed()
    with open(os.path.join(OUT, "table_governed.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by paper/figures/make_tables.py; results_gemini/conflictbench_all_nvidia_*\n")
        fh.write(gov)
    print("table_governed.tex written")
    splice_into_outline("table_governed", gov)

    # The automatic metrics (set-EM, misinfo-in-answer, containment) are kept
    # out of the paper: one metric vocabulary, the judge's FC / Inc.  Pass
    # --with-auto to emit them anyway for a sanity check.
    if args.with_auto:
        body, _, _ = build(auto_cell, two_numbers=True, dev_split=dev_split)
        with open(os.path.join(OUT, "table_auto.tex"), "w", encoding="utf-8") as fh:
            fh.write(f"% generated by paper/figures/make_tables.py --split {args.split}; automatic metrics\n")
            fh.write(body)
        print("table_auto.tex written")


if __name__ == "__main__":
    main()
