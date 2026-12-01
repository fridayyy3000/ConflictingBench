#!/usr/bin/env python3
"""Regenerate the pip package's pipeline modules from the evaluation harness.

    python sync_from_harness.py          # rewrites docresolve/core.py, providers.py, chunker.py, document_parser.py

The harness under ../docresolve/pipeline/ is the code every result file came from.
The package is that code with four mechanical changes, applied here so the two never
drift by hand:

  1. package-relative imports (``from .chunker import``, ``from . import core``)
  2. the Google SDKs are optional (no exit when absent; the Gemini classes raise if built)
  3. the paper's system configuration as defaults: hybrid retrieval, answer_and_flag_final
  4. the generator's base URL comes from DOCRESOLVE_BASE_URL when not given
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent / "docresolve" / "pipeline"
PKG = HERE / "docresolve"


def port_core(src: str) -> str:
    # 1. chunker import: the harness tries three spellings; the package needs one
    src, n = re.subn(
        r"try:\n    from pipeline\.chunker import chunk_text_with_locations\n.*?from chunker import chunk_text_with_locations\n",
        "from .chunker import chunk_text_with_locations\n", src, flags=re.S)
    assert n == 1, "chunker import block not found"
    # 2. optional Google SDKs
    start = src.index("# Import Vertex AI (for project-based authentication)")
    end = src.index("exit(1)\n", start) + len("exit(1)\n")
    src = src[:start] + (
        "# The Google SDKs are optional: the packaged pipeline defaults to a local\n"
        "# embedder and an OpenAI-compatible generator (see ``providers``). The Gemini\n"
        "# classes below raise a clear error only if they are actually constructed.\n"
        "USE_VERTEX_AI = False\n"
        "try:\n    import vertexai\n    from vertexai.language_models import TextEmbeddingModel\n    USE_VERTEX_AI = True\n"
        "except ImportError:\n    vertexai = None\n    TextEmbeddingModel = None\n"
        "try:\n    import google.generativeai as genai\nexcept ImportError:\n    genai = None\n"
    ) + src[end:]
    # 3. system defaults
    src, n = re.subn(r'def query\(self, question, context=None, mode="govrag", retrieval="dense", policy="strict"\):',
                     'def query(self, question, context=None, mode="govrag", retrieval="hybrid", policy="answer_and_flag_final"):', src)
    assert n == 1, "query signature not found"
    assert "from pipeline" not in src and "import pipeline" not in src, "harness-only import left in core"
    return src


def port_providers(src: str) -> str:
    src = src.replace("from pipeline import gov_rag_gemini as core", "from . import core")
    src = src.replace("Gemini path via ``pipeline.gov_rag_gemini`` so", "Gemini path via ``docresolve.core`` so")
    src, n = re.subn(r"        base_url: str = NVIDIA_BASE_URL,\n", "        base_url: Optional[str] = None,\n", src)
    assert n == 1, "base_url default not found"
    old = re.search(r"        self\.client = OpenAI\(api_key=key, base_url=base_url, max_retries=0,\n"
                    r"                             timeout=float\(os\.getenv\(\"NEMOTRON_TIMEOUT_S\", \"300\"\)\)\)\n", src)
    assert old, "OpenAI client construction not found"
    src = src[:old.start()] + (
        '        self.base_url = base_url or os.getenv("DOCRESOLVE_BASE_URL") or NVIDIA_BASE_URL\n'
        '        self.client = OpenAI(api_key=key, base_url=self.base_url, max_retries=0,\n'
        '                             timeout=float(os.getenv("NEMOTRON_TIMEOUT_S", "300")))\n'
    ) + src[old.end():]
    src = src.replace('        print(f"  Base URL: {base_url}")', '        print(f"  Base URL: {self.base_url}")')
    src = src.replace('"(set NVIDIA_API_KEY in the environment or docresolve/.env)."',
                      '"(set NVIDIA_API_KEY or OPENAI_API_KEY in the environment)."')
    src, n = re.subn(r'def generate\(self, question, candidates, context=None, baseline: bool = False, policy: str = "strict"\):',
                     'def generate(self, question, candidates, context=None, baseline: bool = False, policy: str = "answer_and_flag_final"):', src)
    assert n == 1, "generate signature not found"
    assert "from pipeline" not in src and "import pipeline" not in src, "harness-only import left in providers"
    if "Optional" not in src.split("\n\n")[0] and "from typing import" in src and "Optional" not in src[: src.index("class ")]:
        src = src.replace("from typing import ", "from typing import Optional, ", 1)
    return src


def main() -> int:
    (PKG / "core.py").write_text(port_core((HARNESS / "gov_rag_gemini.py").read_text()))
    (PKG / "providers.py").write_text(port_providers((HARNESS / "providers.py").read_text()))
    for name in ("chunker.py", "document_parser.py"):
        shutil.copyfile(HARNESS / name, PKG / name)
    print("synced core.py, providers.py, chunker.py, document_parser.py from", HARNESS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
