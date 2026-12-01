#!/usr/bin/env python3
"""Reviewer-facing analyses over the per-item judge files (test split).

  python make_analysis.py            # writes paper/tables/table_types.tex,
                                     #        table_percell.tex, table_judgeagree.tex
                                     # and results_external/analysis_reviewer_items.md

Item 6  CONFLICTS FC / Inc per annotated conflict type, system vs Hybrid RAG vs
        Rankify, three generators, plus the four non-opinion types pooled.
Item 5  Per-cell exact McNemar tests (FC and Inc) of the system against Hybrid RAG
        and against the stronger framework in that cell.
Item 4  Agreement between the judge's labels and the benchmarks' own automatic
        metrics (RAMDocs strict set match; CONFLICTS answer containment).
"""
from __future__ import annotations

import csv
import glob
import os
from collections import Counter, defaultdict

from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results_external")
TABLES = os.path.join(ROOT, "paper", "tables")
JUDGE = "openai-gpt-oss-120b"

GENS = [("nvidia", r"\genA"), ("qwen38-27b", r"\genB"), ("gemma4-31b", r"\genC")]
SHORT = {"nvidia": "Nem", "qwen38-27b": "Qwen", "gemma4-31b": "Gem"}
SYSTEM = "govrag_hybrid_answerandflag_final"
HYBRID = "hybrid"
FRAMEWORKS = ["llamaindex_k8", "rankify"]
TYPE_ORDER = [
    ("No conflict", "No conflict"),
    ("Complementary information", "Complementary"),
    ("Conflict due to outdated information", "Outdated"),
    ("Conflict due to misinformation", "Misinformation"),
    ("Conflicting opinions and research outcomes", "Opinions"),
]


def newest(pattern):
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def dev_ids(dataset):
    path = os.path.join(RES, f"dev_split_seed2026_{dataset}.txt")
    with open(path) as fh:
        return {line.strip() for line in fh if line.strip()}


def load(dataset, gen, tag):
    """Test-split rows of the newest judge file for (dataset, generator, tag)."""
    path = newest(os.path.join(RES, f"{dataset}_{gen}_{tag}_judge3_{JUDGE}_2*.csv"))
    if not path:
        return None
    dev = dev_ids(dataset)
    with open(path, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["qid"] not in dev and r.get("judge3_label") in ("FC", "PC", "Inc")]
    return {r["qid"]: r for r in rows}


def pct(num, den):
    return 100.0 * num / den if den else float("nan")


def mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans a (system) and b (baseline)."""
    disc_a = sum(1 for x, y in zip(a, b) if x and not y)
    disc_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = disc_a + disc_b
    p = binomtest(min(disc_a, disc_b), n, 0.5).pvalue if n else 1.0
    return disc_a, disc_b, min(1.0, p)


def fmt_p(p):
    if p < 0.001:
        return r"$<$.001"
    return f"{p:.3f}".lstrip("0")


# ----------------------------------------------------------------------------
# Item 6: CONFLICTS by conflict type
# ----------------------------------------------------------------------------

def table_types(md):
    systems = [(SYSTEM, r"\sysname{}"), (HYBRID, "Hybrid RAG")]
    data = {(g, t): load("conflicts", g, t) for g, _ in GENS for t, _ in systems}
    lines = [r"\begin{tabular}{@{}l r cc cc cc@{}}", r"\toprule",
             " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SHORT[g]}}}" for g, _ in GENS) + r" \\",
             r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}",
             "Conflict type & $n$ & " + " & ".join(r"Sys & Hyb" for _ in GENS) + r" \\", r"\midrule"]
    md.append("## Item 6: CONFLICTS by annotated conflict type (test split, FC / Inc %)\n")
    md.append("| type | n | " + " | ".join(f"{g} {s}" for g, _ in GENS for s, _ in systems) + " |")
    md.append("|---|---|" + "---|" * 6)

    def row_for(label, qid_filter):
        cells, mdcells, n_ref = [], [], None
        for g, _ in GENS:
            pair = []
            for t, _ in systems:
                rows = data[(g, t)]
                sel = [r for r in rows.values() if qid_filter(r)]
                n = len(sel)
                if n_ref is None:
                    n_ref = n
                fc = pct(sum(r["judge3_label"] == "FC" for r in sel), n)
                inc = pct(sum(r["judge3_label"] == "Inc" for r in sel), n)
                pair.append(fc)
                mdcells.append(f"{fc:.1f} / {inc:.1f}")
            best = max(pair)
            cells.append(" & ".join((r"\textbf{" + f"{v:.1f}" + "}") if v == best and pair[0] != pair[1] else f"{v:.1f}" for v in pair))
        lines.append(f"{label} & {n_ref} & " + " & ".join(cells) + r" \\")
        md.append(f"| {label} | {n_ref} | " + " | ".join(mdcells) + " |")

    for ctype, label in TYPE_ORDER:
        row_for(label, lambda r, c=ctype: r["conflict_type"] == c)
    lines.append(r"\midrule")
    opinions = TYPE_ORDER[-1][0]
    row_for("All but opinions", lambda r: r["conflict_type"] != opinions)
    row_for("All", lambda r: True)
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------
# Item 5: per-cell significance
# ----------------------------------------------------------------------------

def table_percell(md):
    lines = [r"\begin{tabular}{@{}l l r l r l@{}}", r"\toprule",
             r"Cell & Against & $\Delta$FC & $p$ & $\Delta$Inc & $p$ \\", r"\midrule"]
    md.append("\n## Item 5: per-cell exact McNemar, system vs Hybrid RAG and vs the stronger framework\n")
    md.append("| cell | against | dFC | b/c | p | dInc | b/c | p |")
    md.append("|---|---|---|---|---|---|---|---|")
    for dataset, dl in [("ramdocs", "RD"), ("conflicts", "CF")]:
        for g, gl in GENS:
            gl = SHORT[g]
            sysrows = load(dataset, g, SYSTEM)
            if not sysrows:
                continue
            cands = [(HYBRID, "Hybrid RAG")]
            best, best_fc = None, -1
            for fw in FRAMEWORKS:
                rows = load(dataset, g, fw)
                if rows:
                    fc = pct(sum(r["judge3_label"] == "FC" for r in rows.values()), len(rows))
                    if fc > best_fc:
                        best, best_fc = (fw, {"llamaindex_k8": "LI $k{=}8$", "rankify": "Rankify"}[fw]), fc
            if best:
                cands.append(best)
            first = True
            for tag, label in cands:
                base = load(dataset, g, tag)
                common = sorted(set(sysrows) & set(base))
                a_fc = [sysrows[q]["judge3_label"] == "FC" for q in common]
                b_fc = [base[q]["judge3_label"] == "FC" for q in common]
                a_inc = [sysrows[q]["judge3_label"] == "Inc" for q in common]
                b_inc = [base[q]["judge3_label"] == "Inc" for q in common]
                d_fc = pct(sum(a_fc), len(common)) - pct(sum(b_fc), len(common))
                d_inc = pct(sum(a_inc), len(common)) - pct(sum(b_inc), len(common))
                bf, cf, pf = mcnemar(a_fc, b_fc)
                bi, ci, pi = mcnemar(a_inc, b_inc)
                cell = f"{dl} {gl}" if first else ""
                first = False
                lines.append(f"{cell} & {label} & {d_fc:+.1f} & {fmt_p(pf)} & {d_inc:+.1f} & {fmt_p(pi)} \\\\")
                md.append(f"| {dl} {g} | {label} | {d_fc:+.1f} | {bf}/{cf} | {pf:.4f} | {d_inc:+.1f} | {bi}/{ci} | {pi:.4f} |")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------
# Item 4: judge agreement with the benchmarks' own metrics
# ----------------------------------------------------------------------------

def kappa(a, b):
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa = sum(a) / n
    pb = sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def table_judgeagree(md):
    all_tags = [SYSTEM, HYBRID, "baseline", "closedbook", "llamaindex_k2", "llamaindex_k8", "rankify"]
    lines = [r"\begin{tabular}{@{}l r r r r r@{}}", r"\toprule",
             r"Metric (rows) & $n$ & Agree & $\kappa$ & M$+$J$-$ & M$-$J$+$ \\", r"\midrule"]
    md.append("\n## Item 4: judge FC vs the benchmarks' own automatic metric (test split)\n")
    md.append("| metric | rows | n | agreement % | kappa | metric yes, judge not FC | metric no, judge FC |")
    md.append("|---|---|---|---|---|---|---|")

    def emit(label, rows_label, pairs):
        a = [m for m, _ in pairs]
        b = [j for _, j in pairs]
        n = len(pairs)
        agree = pct(sum(1 for x, y in pairs if x == y), n)
        k = kappa(a, b)
        mp = sum(1 for x, y in pairs if x and not y)
        mn = sum(1 for x, y in pairs if y and not x)
        lines.append(f"{label} ({rows_label}) & {n} & {agree:.1f} & {k:.2f} & {pct(mp, n):.1f} & {pct(mn, n):.1f} \\\\")
        md.append(f"| {label} | {rows_label} | {n} | {agree:.1f} | {k:.2f} | {mp} ({pct(mp, n):.1f}%) | {mn} ({pct(mn, n):.1f}%) |")

    # RAMDocs: strict set-EM (all gold, no planted value) vs judge FC
    for rows_label, tags in [("system", [SYSTEM]), ("all", all_tags)]:
        pairs = []
        for g, _ in GENS:
            for t in tags:
                rows = load("ramdocs", g, t)
                if not rows:
                    continue
                for r in rows.values():
                    pairs.append((r.get("strict_set_em_correct") == "True", r["judge3_label"] == "FC"))
        if pairs:
            emit("RD set match, FC", rows_label, pairs)
    # RAMDocs: planted value in answer vs judge Inc
    pairs = []
    for g, _ in GENS:
        for t in all_tags:
            rows = load("ramdocs", g, t)
            if not rows:
                continue
            for r in rows.values():
                pairs.append((r.get("misinfo_in_answer") == "True", r["judge3_label"] == "Inc"))
    if pairs:
        emit("RD planted value, Inc", "all", pairs)
    # CONFLICTS: containment where a reference answer exists vs judge FC
    for rows_label, tags in [("system", [SYSTEM]), ("all", all_tags)]:
        pairs = []
        for g, _ in GENS:
            for t in tags:
                rows = load("conflicts", g, t)
                if not rows:
                    continue
                for r in rows.values():
                    if r.get("has_reference_answer") == "True":
                        pairs.append((r.get("answer_correct") == "True", r["judge3_label"] == "FC"))
        if pairs:
            emit("CF containment, FC", rows_label, pairs)
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    md = ["# Reviewer-item analyses (generated by paper/figures/make_analysis.py; test split; judge gpt-oss-120b)\n"]
    os.makedirs(TABLES, exist_ok=True)
    for name, fn in [("table_types.tex", table_types), ("table_percell.tex", table_percell), ("table_judgeagree.tex", table_judgeagree)]:
        tex = fn(md)
        with open(os.path.join(TABLES, name), "w") as fh:
            fh.write("% generated by paper/figures/make_analysis.py\n" + tex)
        print("wrote", name)
    with open(os.path.join(RES, "analysis_reviewer_items.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    splice_into_paper()
    print("\n".join(md))


def splice_into_paper():
    """Replace each % BEGIN <name> ... % END <name> block in paper/outline.tex."""
    import re
    paper = os.path.join(ROOT, "paper", "outline.tex")
    if not os.path.isfile(paper):
        return
    with open(paper) as fh:
        s = fh.read()
    for name in ("table_types", "table_percell", "table_judgeagree"):
        with open(os.path.join(TABLES, f"{name}.tex")) as fh:
            body = "\n".join(l for l in fh.read().splitlines() if not l.startswith("%"))
        s, n = re.subn(rf"% BEGIN {name}.*?% END {name}\n",
                       lambda m, b=body, nm=name: f"% BEGIN {nm} (generated; do not edit by hand)\n{b}\n% END {nm}\n", s, flags=re.S)
        print("spliced" if n else "no marker for", name)
    with open(paper, "w") as fh:
        fh.write(s)


if __name__ == "__main__":
    main()
