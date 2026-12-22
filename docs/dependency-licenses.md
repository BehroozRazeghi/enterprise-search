# Dependency licenses

This project is licensed under [Apache-2.0](../LICENSE). Third-party components keep their own licenses. This page
is a technical inventory, not legal advice.

| Extra | Components | License |
|---|---|---|
| core | [NumPy](https://numpy.org) | BSD-3-Clause |
| `static` | [WordLlama](https://github.com/dleemiller/WordLlama) and its bundled `l2_supercat` weights; [tokenizers](https://github.com/huggingface/tokenizers) | MIT; Apache-2.0 |
| `neural` | [Sentence Transformers](https://github.com/UKPLab/sentence-transformers), PyTorch, Transformers | Apache-2.0, BSD-3-Clause |
| `qdrant` | [qdrant-client](https://github.com/qdrant/qdrant-client); the Qdrant server | Apache-2.0 |
| `llm` | anthropic, openai | MIT, Apache-2.0 |
| `api` | FastAPI, Uvicorn, Pydantic | MIT, BSD-3-Clause |
| `files` | pypdf, python-docx | BSD-3-Clause, MIT |
| `tracing` | OpenTelemetry SDK and OTLP exporter | Apache-2.0 |
| `figures`, `test` | Matplotlib, pytest, httpx | PSF-based, MIT, BSD-3-Clause |

Packages pulled in indirectly can have different terms; for example certifi is MPL-2.0. Binary wheels and container
images can include native libraries with additional notices.

## Data and models

The repository contains no benchmark documents, model weights or third-party binaries.

- [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) is MIT-licensed and is cloned
  separately. Its README asks that the data never appears in training corpora, so nothing derived from its text
  is committed here.
- Embedding and reranking models that you name with `st:` or `ce:` are downloaded from the Hugging Face Hub under
  their own licenses (`BAAI/bge-small-en-v1.5` is MIT, `cross-encoder/ms-marco-MiniLM-L6-v2` is Apache-2.0). Check
  the model card of anything else you use.
- LLM, embedding and rerank API providers have their own terms of service and data-handling policies.
