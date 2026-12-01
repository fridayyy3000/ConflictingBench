#!/usr/bin/env python3
"""Stage-level latency profile of the system on RAMDocs test items (sequential).

    python profile_latency.py --n 20          # first 20 test-split RAMDocs questions

Reuses the external harness (same loader, providers, prompts and task hint) and
reads the per-stage timings the pipeline now attaches to each result:
retrieval (BM25 + dense fusion), ranking (governance scoring, claim extraction,
diversification) and generation (model call, validation, one repair at most).
Writes results_external/latency_profile_ramdocs.json.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import evaluate_external as ext  # noqa: E402

# Same .env loading as the harness's main(); values are never printed.
_env = os.path.join(HERE, ".env")
if os.path.isfile(_env):
    with open(_env) as _fh:
        for _line in _fh:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))


def task_hint_for(dataset: str) -> str:
    for name, value in vars(ext).items():
        if isinstance(value, dict) and dataset in value and isinstance(value.get(dataset), str) and "HINT" in name.upper():
            return value[dataset]
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ramdocs", choices=["ramdocs", "conflicts"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--generation-model", default="nvidia/nemotron-3.5-super-vl-120b-a12b")
    args = ap.parse_args()

    res_dir = os.path.join(os.path.dirname(HERE), "results_external")
    with open(os.path.join(res_dir, f"dev_split_seed2026_{args.dataset}.txt")) as fh:
        dev = {l.strip() for l in fh if l.strip()}
    data_root = os.path.join(os.path.dirname(HERE), "data", "external")
    if args.dataset == "ramdocs":
        items = ext.load_ramdocs(ext.Path(os.path.join(data_root, "ramdocs", "RAMDocs_test.jsonl")))
    else:
        items = ext.load_conflicts(ext.Path(os.path.join(data_root, "conflicts", "conflicts.jsonl")))
    items = [it for it in items if it.qid not in dev][: args.n]

    ns = SimpleNamespace(provider="nvidia", mode="govrag", embed_model="BAAI/bge-small-en-v1.5",
                         generation_model=args.generation_model, no_llm=False, judge=False,
                         judge_model="", workers=1)
    embedder, generator, _ = ext.build_providers(ns)
    hint = task_hint_for(args.dataset)
    print(f"{len(items)} items, task hint {'set' if hint else 'empty'}", flush=True)

    rows = []
    for it in items:
        t0 = time.perf_counter()
        result = ext.run_item(it, embedder, generator, use_llm=True, mode="govrag", task_hint=hint,
                              govrag_retrieval="hybrid", govrag_policy="answer_and_flag_final")
        total = time.perf_counter() - t0
        tm = result.get("timings") or {}
        row = {"qid": it.qid, "total_s": round(total, 2),
               "retrieval_s": round(tm.get("retrieval_s", float("nan")), 3),
               "ranking_s": round(tm.get("ranking_s", float("nan")), 3),
               "generation_s": round(tm.get("generation_s", float("nan")), 2),
               "repair_attempts": int(result.get("repair_attempts", 0) or 0),
               "decision": result.get("decision")}
        rows.append(row)
        print(row, flush=True)

    def mean(key):
        vals = [r[key] for r in rows if r[key] == r[key]]
        return round(statistics.mean(vals), 2) if vals else None

    summary = {"dataset": args.dataset, "n": len(rows), "generation_model": args.generation_model,
               "mean_total_s": mean("total_s"), "mean_retrieval_s": mean("retrieval_s"),
               "mean_ranking_s": mean("ranking_s"), "mean_generation_s": mean("generation_s"),
               "median_generation_s": round(statistics.median([r["generation_s"] for r in rows]), 2) if rows else None,
               "items_with_repair": sum(r["repair_attempts"] > 0 for r in rows), "rows": rows}
    out = os.path.join(res_dir, f"latency_profile_{args.dataset}.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
