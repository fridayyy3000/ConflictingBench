#!/usr/bin/env python3
"""Download the public benchmarks the DocResolve demo and evaluation read.

    python fetch_benchmarks.py             # both benchmarks into ../data/external/
    python fetch_benchmarks.py --dest DIR  # another folder (set DOCRESOLVE_BENCHMARK_DIR for the API)

Files are fetched from their original hosts and kept under their own licences:

  RAMDocs    Wang et al., COLM 2025, MIT
             https://huggingface.co/datasets/HanNight/RAMDocs  -> ramdocs/RAMDocs_test.jsonl
  CONFLICTS  Cattan et al., 2025, Apache-2.0
             https://github.com/google-research-datasets/rag_conflicts -> conflicts/conflicts.jsonl

Existing files are left untouched; pass --force to re-download.
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DEST = os.path.join(os.path.dirname(HERE), "data", "external")

FILES = [
    ("ramdocs/RAMDocs_test.jsonl", "https://huggingface.co/datasets/HanNight/RAMDocs/resolve/main/RAMDocs_test.jsonl"),
    ("ramdocs/LICENSE", "https://huggingface.co/datasets/HanNight/RAMDocs/resolve/main/LICENSE"),
    ("conflicts/conflicts.jsonl", "https://raw.githubusercontent.com/google-research-datasets/rag_conflicts/main/conflicts.jsonl"),
    ("conflicts/LICENSE", "https://raw.githubusercontent.com/google-research-datasets/rag_conflicts/main/LICENSE"),
]


def fetch(url: str, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "docresolve-fetch-benchmarks"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        total = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
            sys.stdout.write(f"\r  {total / 1e6:7.1f} MB")
            sys.stdout.flush()
    os.replace(tmp, path)
    sys.stdout.write("\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=DEFAULT_DEST, help=f"target folder (default {DEFAULT_DEST})")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args()

    failures = 0
    for rel, url in FILES:
        path = os.path.join(args.dest, rel)
        if os.path.isfile(path) and not args.force:
            print(f"keep   {rel}")
            continue
        print(f"fetch  {rel}\n       {url}")
        try:
            fetch(url, path)
        except Exception as exc:  # report and continue with the next file
            failures += 1
            print(f"FAILED {rel}: {exc}")
            if os.path.exists(path + ".part"):
                os.remove(path + ".part")
    if failures:
        print(f"{failures} file(s) failed; the demo lists a benchmark as 'not installed' until its file is present.")
        return 1
    print(f"Done. Benchmarks are under {args.dest}; the API reads them from there "
          f"(override with DOCRESOLVE_BENCHMARK_DIR).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
