#!/usr/bin/env python3
"""Build the paraphrased-cue copy of the policy pack for the governance robustness test.

    python make_paraphrased_pack.py            # ../conflictbench_fictional_all -> ../conflictbench_fictional_all_paraphrased

Every governance cue phrase the status / authority detectors key on is rewritten,
by a fixed table, into wording with the same meaning for a human reader but no
match for the detector (no "status:" line, no "supersed*", "authoritative",
"draft", "archived", "governing policy" and so on). Numbers, names, document
roles and file names are untouched, so questions.csv and the manifest still
apply. The script prints how the status detector classifies the rewritten
documents, which should be "unknown" for all of them.
"""
from __future__ import annotations

import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "conflictbench_fictional_all")
DST = os.path.join(os.path.dirname(HERE), "conflictbench_fictional_all_paraphrased")

# Longest phrases first so that a longer cue is not half-rewritten by a shorter one.
REWRITES = [
    ("governing status: active and authoritative", "standing: in force and binding"),
    ("governing status: active", "standing: in force"),
    ("active and authoritative", "in force and binding"),
    ("active governing policy", "controlling rule in force"),
    ("status: draft proposal", "standing: not yet adopted"),
    ("status: proposed", "standing: under consideration"),
    ("status: archived", "standing: kept for the record"),
    ("supersedes all previous", "takes the place of all previous"),
    ("supersedes earlier", "takes the place of earlier"),
    ("supersedes previous", "takes the place of previous"),
    ("superseded by", "replaced by"),
    ("superseded", "replaced"),
    ("supersedes", "takes the place of"),
    ("no longer valid", "no longer holds"),
    ("legacy version", "older edition"),
    ("working draft", "working copy"),
    ("draft policy", "working copy of the rule"),
    ("proposed policy", "suggested rule"),
    ("proposed requirement", "suggested requirement"),
    ("planning brief", "forward brief"),
    ("currently effective", "in force now"),
    ("effective immediately", "in force at once"),
    ("governing policy", "controlling rule"),
    ("current policy", "rule in force"),
    ("active policy", "rule in force"),
    ("withdrawn", "pulled back"),
    ("authoritative", "binding"),
    ("archived", "kept for the record"),
    ("drafting", "preparing"),
    ("drafts", "working copies"),
    ("draft", "working copy"),
]


def match_case(src: str, repl: str) -> str:
    if src.isupper():
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def rewrite(text: str) -> str:
    for cue, repl in REWRITES:
        text = re.sub(re.escape(cue), lambda m: match_case(m.group(0), repl), text, flags=re.IGNORECASE)
    return text


def main() -> int:
    if os.path.isdir(DST):
        shutil.rmtree(DST)
    os.makedirs(DST)
    changed = 0
    for name in sorted(os.listdir(SRC)):
        src = os.path.join(SRC, name)
        if not os.path.isfile(src):
            continue
        if name.endswith(".md") and name.startswith("Q"):
            with open(src, encoding="utf-8") as fh:
                text = fh.read()
            new = rewrite(text)
            changed += new != text
            with open(os.path.join(DST, name), "w", encoding="utf-8") as fh:
                fh.write(new)
        else:
            shutil.copy2(src, os.path.join(DST, name))
    print(f"wrote {DST}: {changed} documents rewritten")

    sys.path.insert(0, HERE)
    from pipeline.gov_rag_gemini import detect_status, authority_score  # noqa: E402
    from collections import Counter
    before, after, auth_after = Counter(), Counter(), []
    for name in sorted(os.listdir(SRC)):
        if not (name.endswith(".md") and name.startswith("Q")):
            continue
        with open(os.path.join(SRC, name), encoding="utf-8") as fh:
            before[detect_status(fh.read())] += 1
        with open(os.path.join(DST, name), encoding="utf-8") as fh:
            t = fh.read()
        after[detect_status(t)] += 1
        auth_after.append(authority_score(t))
    print("status detector, original pack :", dict(before))
    print("status detector, paraphrased   :", dict(after))
    print("authority score, paraphrased   : max", max(auth_after), "nonzero", sum(1 for a in auth_after if a > 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
