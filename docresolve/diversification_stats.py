#!/usr/bin/env python3
"""How often conflict diversification changes the generator's context (offline replay).

    python diversification_stats.py                 # both benchmarks, test split
    python diversification_stats.py --dataset ramdocs --limit 50

For every test-split question the same hybrid retrieval the system uses is replayed
locally (BM25 + bge-small, no generator call). Two contexts are compared:

  plain        the top-8 chunks by fused retrieval score (what Hybrid RAG sends)
  diversified  the system's context: one best chunk per distinct extracted claim,
               the rest filled by score (skipped when the candidates carry <= 1 claim,
               exactly as the final policy does)

Reported per benchmark: share of questions whose candidates carry >= 2 distinct claims
(a detectable conflict), share where the diversified context differs from the plain
one, share where the plain context lacks at least one competing value that the
diversified context carries, and the mean number of distinct values in each context.
Writes results_external/diversification_stats.json.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
os.environ.setdefault("EMBED_DEVICE", "cpu")

import evaluate_external as ext  # noqa: E402
from pipeline.gov_rag_gemini import (  # noqa: E402
    FINAL_CONTEXT_K, INITIAL_RETRIEVAL_K, Document, GovRAGGemini, build_candidates,
    diversify_conflicts, group_by_claim, hybrid_retrieve,
)
from pipeline.providers import LocalEmbedder  # noqa: E402


def claims_of(cands):
    return {k for k in group_by_claim([c for c in cands if c.claim]).keys() if k}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ramdocs", "conflicts", "both", "pack"], default="both",
                    help="pack = the 30 policy-pack questions over all 360 pack documents")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    res_dir = os.path.join(os.path.dirname(HERE), "results_external")
    data_root = os.path.join(os.path.dirname(HERE), "data", "external")
    embedder = LocalEmbedder(model_name="BAAI/bge-small-en-v1.5")
    out = {}
    for dataset in (["ramdocs", "conflicts"] if args.dataset == "both" else [args.dataset]):
        if dataset == "pack":
            import csv as _csv
            pack = os.path.join(os.path.dirname(HERE), "conflictbench_fictional_all")
            docs = []
            for name in sorted(os.listdir(pack)):
                if name.startswith("Q") and name.endswith(".md"):
                    with open(os.path.join(pack, name), encoding="utf-8") as fh:
                        docs.append(ext.ExtDoc(doc_id=name, text=fh.read()))
            with open(os.path.join(pack, "questions.csv"), newline="", encoding="utf-8") as fh:
                items = [ext.ExtItem(qid=r["question_id"], question=r["question"], documents=docs) for r in _csv.DictReader(fh)]
            items = items[: args.limit]
            hint = ""
        else:
            with open(os.path.join(res_dir, f"dev_split_seed2026_{dataset}.txt")) as fh:
                dev = {l.strip() for l in fh if l.strip()}
            if dataset == "ramdocs":
                items = ext.load_ramdocs(ext.Path(os.path.join(data_root, "ramdocs", "RAMDocs_test.jsonl")))
            else:
                items = ext.load_conflicts(ext.Path(os.path.join(data_root, "conflicts", "conflicts.jsonl")))
            items = [it for it in items if it.qid not in dev][: args.limit]
            hint = ext.TASK_HINTS.get(dataset, "")
        n = conflict = changed = missing = 0
        plain_vals, div_vals, per_item = [], [], []
        shared_rag = None
        for it in items:
            documents = [Document(filename=d.doc_id, text=d.text) for d in it.documents]
            with contextlib.redirect_stdout(io.StringIO()):
                if dataset == "pack":
                    if shared_rag is None:
                        shared_rag = GovRAGGemini(None, embedder=embedder, generator=None, use_llm=False, documents=documents)
                    rag = shared_rag
                else:
                    rag = GovRAGGemini(None, embedder=embedder, generator=None, use_llm=False, documents=documents)
                question = f"{it.question}\n\nInstruction: {hint}" if hint else it.question
                retrieved, q_emb, fused = hybrid_retrieve(question, rag.chunks, embedder, INITIAL_RETRIEVAL_K)
                cands = build_candidates(it.question, retrieved, q_emb, rag.doc_meta)
            n += 1
            n_claims = len(claims_of(cands))
            for c in cands:
                c.final_score = fused.get(c.chunk_id, 0.0)
            plain = sorted(cands, key=lambda c: c.final_score, reverse=True)[:FINAL_CONTEXT_K]
            if n_claims <= 1:
                div = plain                       # final policy: conflict-free -> plain ranking
            else:
                conflict += 1
                div = diversify_conflicts(list(cands), max_per_claim=1, max_no_claim=FINAL_CONTEXT_K)[:FINAL_CONTEXT_K]
            pv, dv = claims_of(plain), claims_of(div)
            plain_vals.append(len(pv)); div_vals.append(len(dv))
            same = {c.chunk_id for c in plain} == {c.chunk_id for c in div}
            changed += (not same)
            missing += bool(dv - pv)
            per_item.append({"qid": it.qid, "claims": n_claims, "changed": not same, "plain_values": len(pv), "div_values": len(dv), "values_added": sorted(dv - pv)[:4]})
            if n % 50 == 0:
                print(f"{dataset} {n}/{len(items)}", flush=True)
        out[dataset] = {
            "n": n, "questions_with_conflict": conflict, "pct_conflict": round(100 * conflict / n, 1),
            "context_changed": changed, "pct_changed": round(100 * changed / n, 1),
            "plain_missed_a_value": missing, "pct_missed": round(100 * missing / n, 1),
            "mean_values_plain": round(statistics.mean(plain_vals), 2), "mean_values_diversified": round(statistics.mean(div_vals), 2),
            "pct_changed_given_conflict": round(100 * changed / conflict, 1) if conflict else None,
            "pct_missed_given_conflict": round(100 * missing / conflict, 1) if conflict else None,
            "items": per_item,
        }
        print(json.dumps({k: v for k, v in out[dataset].items() if k != "items"}, indent=1), flush=True)
    path = os.path.join(res_dir, "diversification_stats.json")
    prev = json.load(open(path)) if os.path.isfile(path) else {}
    prev.update(out)
    with open(path, "w") as fh:
        json.dump(prev, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
