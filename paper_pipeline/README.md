# paper_pipeline: the pip package

`docresolve/` here is the Python package that `pip install docresolve` installs: the pipeline
exactly as evaluated in the paper, with no server, no benchmark code and no Google Cloud
dependency. The package metadata lives in the repository root (`pyproject.toml`).

## It is generated, not maintained by hand

```bash
python paper_pipeline/sync_from_harness.py
```

rewrites `core.py`, `providers.py`, `chunker.py` and `document_parser.py` from the evaluation
harness in `../docresolve/pipeline/`, applying four mechanical changes: package-relative
imports, optional Google SDKs, the paper's configuration as defaults (hybrid retrieval,
`answer_and_flag_final`), and `DOCRESOLVE_BASE_URL` as the default endpoint. Fix the harness,
rerun the sync, and the package follows; never edit those four files directly.

| Stage | Setting | Where |
|---|---|---|
| First-stage retrieval | BM25 + dense, reciprocal-rank fusion, top 30 chunks | `core.hybrid_retrieve` |
| Reranking | 0.3 semantic + gate x (0.5 authority + 0.2 scope) | `core.build_candidates` |
| Conflict diversification | one chunk per distinct claim value, 8 chunks kept | `core.diversify_conflicts` |
| Resolution policy | answer-and-flag, final prompt: governance, corroboration (distinct documents), consistency; factual disagreements always resolved, committed value only in the answer | `core.SYSTEM_PROMPT_ANSWER_AND_FLAG_FINAL` |
| Validation | retrieved chunk, verbatim quote, no rejected value in the answer; one repair, then salvage | `core.run_generation` |
| Embedder | `BAAI/bge-small-en-v1.5`, local | `providers.LocalEmbedder` |
| Generator | any OpenAI-compatible chat endpoint | `providers.OpenAICompatGenerator` |

Ablations by argument: `--policy answer_and_flag` (first prompt), `--policy strict`
(refuse on conflict), `--retrieval dense`.

## Use

```bash
pip install docresolve
export NVIDIA_API_KEY=...          # or OPENAI_API_KEY; or --env-file path/to/.env
docresolve ask --docs ./my_documents "What is the travel reimbursement limit?"
```

```python
from docresolve import load_folder, build_pipeline
pipe = build_pipeline(load_folder("./my_documents"))
result = pipe.query("What is the travel reimbursement limit?")
```

## Release

```bash
python -m pip install build twine
python -m build                    # dist/docresolve-<version>.tar.gz and .whl
python -m twine upload dist/*      # needs a PyPI API token
```

Bump `version` in `pyproject.toml` and `__version__` in `docresolve/__init__.py` together.
