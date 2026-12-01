# DocResolve

[![PyPI](https://img.shields.io/pypi/v/docresolve.svg)](https://pypi.org/project/docresolve/)
[![Downloads](https://static.pepy.tech/badge/docresolve/month)](https://pepy.tech/project/docresolve)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Conflict-aware question answering over documents that disagree. DocResolve retrieves,
notices when the sources give different values, **commits to an answer under a stated
resolution order, flags the dissent**, and cites every claim as a verbatim quote you can
open at the sentence in the original PDF, Word or text file.

Plain RAG follows the most repeated value, which is how superseded and copied documents
beat the one authoritative source. Refuse-on-conflict systems abstain on exactly the
questions people ask. DocResolve does neither: governance signals first (status, authority,
scope), then corroboration counted in distinct documents, then consistency; factual
disagreements are always resolved, the rejected value is named as rejected, and a reviewer
can override a document's status and watch the answer re-evaluate.

## Install

```bash
pip install docresolve
```

Or from source:

```bash
pip install git+https://github.com/fridayyy3000/ConflictingBench
```

Python 3.10 or newer. Embeddings run locally (`BAAI/bge-small-en-v1.5`, downloaded on first
use); generation goes to any OpenAI-compatible chat endpoint.

## Ask a question over a folder

```bash
export NVIDIA_API_KEY=...        # or OPENAI_API_KEY; or --env-file path/to/.env
docresolve ask --docs ./my_policies "Which defect-rate limit applies to Q4-certified suppliers?"
```

```
Decision : answered   (conflict flagged)
Answer   : 0.72%, per the active and authoritative Policy Bulletin ...
Short    : 0.72%
Citations:
  [governing  ] Policy Bulletin.md: "For Q4-certified suppliers, the current requirement is 0.72%."
  [conflicting] FAQ.md: "It answers that Q4-certified suppliers uses 1.00%"
```

Point it at another endpoint with `--base-url http://localhost:8000/v1 --model <name>`
(vLLM, Ollama, any OpenAI-compatible server). `--json` prints the full result.

From Python:

```python
from docresolve import load_folder, build_pipeline

pipe = build_pipeline(load_folder("./my_policies"))
result = pipe.query("Which defect-rate limit applies to Q4-certified suppliers?")
result["decision"], result["answer"], result["citations"]
```

Ablations are arguments: `policy="answer_and_flag"` (first prompt), `policy="strict"`
(refuse on conflict), `retrieval="dense"`.

## The browser demo

The evidence-review interface (result card, corroboration strip, reader with sentence
highlights in the original file, governance overrides, audit record) lives in
[`docresolve/`](docresolve/) as a FastAPI server:

```bash
git clone https://github.com/fridayyy3000/ConflictingBench && cd ConflictingBench
pip install -e ".[server]"
python -m uvicorn main:app --app-dir docresolve --port 8000
```

Open http://localhost:8000/app. The app ships with a 30-question governed policy pack and
can load any question of the RAMDocs and CONFLICTS benchmarks (`python
docresolve/fetch_benchmarks.py` downloads them once). See
[docresolve/README.md](docresolve/README.md).

## Paper

DocResolve is described in a NAACL 2027 System Demonstrations submission. Every number in
the paper is reproducible from this repository:

| | |
|---|---|
| Evaluation harness, baselines, judge | [`docresolve/`](docresolve/) |
| Per-item outputs behind every table | [`results_external/`](results_external/), [`results_gemini/`](results_gemini/) |
| Table and analysis scripts | [`paper/figures/`](paper/figures/) |
| Governed policy pack (30 questions, 360 documents) | [`conflictbench_fictional_all/`](conflictbench_fictional_all/) |
| The pip package (the pipeline as evaluated) | [`paper_pipeline/`](paper_pipeline/) |

The package is regenerated from the harness with `python paper_pipeline/sync_from_harness.py`,
so the code people install is the code the results came from.

## Citation

```bibtex
@inproceedings{najpande2027docresolve,
  title     = {DocResolve: Conflict-Aware Question Answering that Answers and Flags the Dissent},
  author    = {Najpande, Gaurav and Gupta, Vivek},
  booktitle = {Proceedings of NAACL 2027: System Demonstrations},
  year      = {2027},
  note      = {Under review}
}
```

## License

MIT. The RAMDocs (MIT) and CONFLICTS (Apache-2.0) benchmarks are downloaded from their
original hosts and keep their own licences.
