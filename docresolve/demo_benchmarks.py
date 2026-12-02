"""Public benchmarks for the DocResolve demo: RAMDocs, CONFLICTS and the policy pack.

The demo lets a user pick any benchmark question, loads that question's own documents
into their collection (each benchmark is defined per question) and fills the question
in. The answer key (gold answers, document labels, conflict type) is served by a separate
call so the UI can reveal it after the system has answered; nothing from the key ever
reaches the pipeline.

Raw files (not shipped with the repository; see `fetch_benchmarks.py`):

  <benchmark dir>/ramdocs/RAMDocs_test.jsonl      Wang et al. 2025, MIT
  <benchmark dir>/conflicts/conflicts.jsonl       Cattan et al. 2025, Apache-2.0

The policy pack lives in the repository (conflictbench_fictional_all/).
"""
from __future__ import annotations

import csv
import json
import os
import random
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

CONFLICTS_EXPECTED = {
    "No conflict": ("answered", "The sources agree; give the single supported answer."),
    "Complementary information": ("answered", "The sources give compatible pieces; combine or distinguish them."),
    "Conflicting opinions and research outcomes": ("unresolved_conflict", "Genuine disagreement; present both positions, commit to neither."),
    "Conflict due to outdated information": ("answered", "Prefer the most recent information; older sources may be noted."),
    "Conflict due to misinformation": ("answered", "Ignore the false source and give the correct answer."),
}


@dataclass
class BenchDoc:
    relative_path: str
    text: str
    label: str = ""      # ramdocs: correct / misinfo / noise; pack: gold / conflict / noise
    answer: str = ""     # the value this document supports, when the benchmark says
    title: str = ""
    date: str = ""


@dataclass
class BenchItem:
    benchmark: str
    qid: str
    question: str
    documents: List[BenchDoc]
    gold_answers: List[str] = field(default_factory=list)
    wrong_answers: List[str] = field(default_factory=list)
    conflict_type: str = ""
    expected_decision: str = "answered"
    expected_note: str = ""

    def summary(self) -> Dict:
        return {
            "benchmark": self.benchmark,
            "qid": self.qid,
            "question": self.question,
            "conflict_type": self.conflict_type,
            "n_documents": len(self.documents),
        }

    def key(self) -> Dict:
        return {
            **self.summary(),
            "gold_answers": self.gold_answers,
            "wrong_answers": self.wrong_answers,
            "expected_decision": self.expected_decision,
            "expected_note": self.expected_note,
            "documents": [
                {"path": d.relative_path, "label": d.label, "answer": d.answer}
                for d in self.documents if d.label
            ],
        }


BENCHMARKS: Dict[str, Dict] = {
    "ramdocs": {
        "name": "RAMDocs",
        "file": os.path.join("ramdocs", "RAMDocs_test.jsonl"),
        "description": "500 questions, each with correct, misinformed and noise passages; ambiguous "
                       "questions have several gold answers.",
        "citation": "Wang et al., COLM 2025 (MIT licence)",
        "url": "https://huggingface.co/datasets/HanNight/RAMDocs",
    },
    "conflicts": {
        "name": "CONFLICTS",
        "file": os.path.join("conflicts", "conflicts.jsonl"),
        "description": "458 real web questions with dated search results, labelled by conflict type.",
        "citation": "Cattan et al., 2025 (Apache-2.0 licence)",
        "url": "https://github.com/google-research-datasets/rag_conflicts",
    },
    "policy_pack": {
        "name": "Governed policy pack",
        "file": None,
        "description": "30 questions over 360 fictional company documents with governance "
                       "metadata (active, draft, superseded). Loads the whole pack.",
        "citation": "released with DocResolve",
        "url": "",
    },
}


def _load_ramdocs(path: str) -> List[BenchItem]:
    items: List[BenchItem] = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            r = json.loads(line)
            qid = f"q{i:04d}"
            docs = [
                BenchDoc(
                    relative_path=f"RAMDocs/{qid}/document_{j:02d}.md",
                    text=d["text"],
                    label=d.get("type", ""),
                    answer="" if d.get("type") == "noise" else d.get("answer", ""),
                )
                for j, d in enumerate(r["documents"])
            ]
            items.append(BenchItem(
                benchmark="ramdocs", qid=qid, question=r["question"], documents=docs,
                gold_answers=list(r.get("gold_answers", [])),
                wrong_answers=list(r.get("wrong_answers", [])),
                conflict_type="ambiguity" if len(r.get("gold_answers", [])) > 1 else "single answer",
                expected_decision="answered",
                expected_note="Every gold answer should appear; no wrong answer should be presented as the answer.",
            ))
    return items


def _load_conflicts(path: str) -> List[BenchItem]:
    items: List[BenchItem] = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            r = json.loads(line)
            qid = f"q{i:04d}"
            docs: List[BenchDoc] = []
            for j, s in enumerate(r.get("search_results", [])):
                body = (s.get("short_text") or "").strip()
                if not body:
                    continue
                title = (s.get("title") or "").strip() or "Web result"
                header = f"# {title}\n\nSource: {s.get('url', '')}\nPublished: {s.get('date') or 'unknown'}\n\n"
                docs.append(BenchDoc(
                    relative_path=f"CONFLICTS/{qid}/result_{j:02d}.md",
                    text=header + body, title=title, date=s.get("date") or "",
                ))
            ctype = r.get("conflict_type", "")
            expected, note = CONFLICTS_EXPECTED.get(ctype, ("answered", ""))
            answer = (r.get("correct_answer") or "").strip()
            items.append(BenchItem(
                benchmark="conflicts", qid=qid, question=r["question"], documents=docs,
                gold_answers=[answer] if answer else [], conflict_type=ctype,
                expected_decision=expected, expected_note=note,
            ))
    return items


def _load_policy_pack(pack_dir: str, read_text: bool = True) -> List[BenchItem]:
    """One item per question; every item carries the whole pack as its documents.

    With ``read_text=False`` the documents carry names and roles only (``text`` is
    None); the registry fills the texts from a background warm-up, because a cold
    read of the 360 files can take minutes on some filesystems.
    """
    questions_csv = os.path.join(pack_dir, "questions.csv")
    manifest_csv = os.path.join(pack_dir, "ground_truth_manifest.csv")
    if not os.path.isfile(questions_csv):
        return []
    roles: Dict[str, Dict[str, str]] = {}
    if os.path.isfile(manifest_csv):
        with open(manifest_csv, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                roles[row["document"]] = row
    files = sorted(f for f in os.listdir(pack_dir) if f.endswith(".md") and f[:1] == "Q")
    docs: List[BenchDoc] = []
    for name in files:
        text = None
        if read_text:
            with open(os.path.join(pack_dir, name), encoding="utf-8") as fh:
                text = fh.read()
        row = roles.get(name, {})
        docs.append(BenchDoc(
            relative_path=f"policy-pack/{name}", text=text,
            label=row.get("role", ""), answer=row.get("answer_supported", ""),
        ))
    items: List[BenchItem] = []
    with open(questions_csv, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            qid = row["question_id"]
            own = [d for d in docs if os.path.basename(d.relative_path).startswith(qid + "_")]
            wrong = [row["dominant_conflicting_answer"]] if row.get("dominant_conflicting_answer") else []
            items.append(BenchItem(
                benchmark="policy_pack", qid=qid, question=row["question"], documents=docs,
                gold_answers=[row["gold_answer"]] if row.get("gold_answer") else [],
                wrong_answers=wrong,
                conflict_type=f"{row.get('policy', '')} · {row.get('company', '')}".strip(" ·"),
                expected_decision="answered",
                expected_note=f"The governing document is {row.get('gold_document', '?')}; "
                              f"{len(own)} documents in the pack concern this question.",
            ))
    return items


class BenchmarkRegistry:
    """Lazy, cached access to the benchmark items; thread-safe for the API."""

    def __init__(self, benchmark_dir: str, pack_dir: str):
        self.benchmark_dir = benchmark_dir
        self.pack_dir = pack_dir
        self._cache: Dict[str, List[BenchItem]] = {}
        self._lock = threading.Lock()
        self._pack_texts: Dict[str, str] = {}
        self._pack_thread: Optional[threading.Thread] = None
        if os.path.isdir(pack_dir):
            self._pack_thread = threading.Thread(target=self._warm_pack, name="pack-warmup", daemon=True)
            self._pack_thread.start()

    def _warm_pack(self) -> None:
        texts: Dict[str, str] = {}
        for name in sorted(os.listdir(self.pack_dir)):
            if name.startswith("Q") and name.endswith(".md"):
                try:
                    with open(os.path.join(self.pack_dir, name), encoding="utf-8") as fh:
                        texts[name] = fh.read()
                except OSError:
                    continue
        self._pack_texts = texts

    def pack_ready(self) -> bool:
        return bool(self._pack_texts) or (self._pack_thread is None)

    def _fill_pack_texts(self, item: "BenchItem") -> None:
        if self._pack_thread is not None and self._pack_thread.is_alive():
            self._pack_thread.join()           # first pack load waits for the warm-up to finish
        for d in item.documents:
            if d.text is None:
                d.text = self._pack_texts.get(os.path.basename(d.relative_path), "")

    def path_for(self, bench: str) -> Optional[str]:
        spec = BENCHMARKS.get(bench)
        if not spec:
            return None
        if bench == "policy_pack":
            return self.pack_dir
        return os.path.join(self.benchmark_dir, spec["file"])

    def available(self, bench: str) -> bool:
        path = self.path_for(bench)
        if not path:
            return False
        return os.path.isdir(path) if bench == "policy_pack" else os.path.isfile(path)

    def items(self, bench: str) -> List[BenchItem]:
        if bench not in BENCHMARKS:
            raise KeyError(bench)
        with self._lock:
            if bench in self._cache:
                return self._cache[bench]
            if not self.available(bench):
                raise FileNotFoundError(self.path_for(bench) or bench)
            path = self.path_for(bench)
            if bench == "ramdocs":
                loaded = _load_ramdocs(path)
            elif bench == "conflicts":
                loaded = _load_conflicts(path)
            else:
                loaded = _load_policy_pack(path, read_text=False)
            self._cache[bench] = loaded
            return loaded

    def describe(self) -> List[Dict]:
        out = []
        for bench, spec in BENCHMARKS.items():
            ok = self.available(bench)
            entry = {
                "id": bench, "name": spec["name"], "available": ok,
                "description": spec["description"], "citation": spec["citation"], "url": spec["url"],
                "count": 0, "types": [],
            }
            if ok:
                try:
                    items = self.items(bench)
                    entry["count"] = len(items)
                    if bench == "policy_pack":
                        entry["warming"] = not self.pack_ready()
                    types = sorted({it.conflict_type for it in items if it.conflict_type})
                    entry["types"] = types if bench != "policy_pack" else []
                except Exception as exc:  # unreadable file: report, do not crash the demo
                    entry["available"] = False
                    entry["error"] = str(exc)
            else:
                entry["missing_path"] = self.path_for(bench)
            out.append(entry)
        return out

    def search(self, bench: str, query: str = "", conflict_type: str = "",
               offset: int = 0, limit: int = 25, shuffle_seed: Optional[int] = None) -> Dict:
        items = self.items(bench)
        q = (query or "").strip().lower()
        hits = [
            it for it in items
            if (not q or q in it.question.lower() or q == it.qid.lower())
            and (not conflict_type or it.conflict_type == conflict_type)
        ]
        if shuffle_seed is not None:
            hits = list(hits)
            random.Random(shuffle_seed).shuffle(hits)
        page = hits[offset: offset + limit]
        return {"total": len(hits), "offset": offset, "items": [it.summary() for it in page]}

    def get(self, bench: str, qid: str) -> Optional[BenchItem]:
        for it in self.items(bench):
            if it.qid == qid:
                if bench == "policy_pack":
                    self._fill_pack_texts(it)
                return it
        return None
