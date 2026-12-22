# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[all,tracing,figures,test]'
python -m pytest -q
```

The tests use the corpus in `examples/` and a deterministic hashing embedder, so they need no model download, no
network and no API key.

## Guidelines

- Add a regression test with every behaviour change.
- Keep results reproducible: a change to a benchmark should state its inputs, the dataset commit and the metric, and
  update the relevant file in `results/` together with `bash scripts/render_diagrams.sh`.
- Choose thresholds, fusion weights and prompts on the development half of the questions
  (`benchmarks/fusion_sweep.py` shows the split), not on the half you report.
- Use public or fictional documents only. EnterpriseRAG-Bench asks that its data stays out of training corpora:
  do not commit its documents, questions, gold answers, indexes built from them, or model output about them.
  `results/` holds aggregate numbers only.
