# Security

## Reporting a vulnerability

Please report security issues privately through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
on this repository rather than in a public issue. Do not include confidential documents or credentials in a report.

## Deployment considerations

This project has not had a security audit. Before indexing real company documents:

- **The index is a copy of your documents.** `docs.sqlite` holds their full text. Store the index folder where the
  documents themselves would be allowed to live, and never commit it (`.esearch/` is git-ignored).
- **Authentication.** The API is single-tenant. Set `ESEARCH_API_KEY` or put the service behind your platform's
  authentication (for example Cloud Run IAM) before exposing it beyond your machine. Uploads through
  `POST /documents` are refused without a key.
- **Document permissions.** Documents can carry an ACL. The API applies it before ranking, so restricted text
  never reaches the reranker or the LLM for a caller who may not read it. The caller's groups are read from the
  `X-Principals` header only when `ESEARCH_TRUST_PRINCIPALS_HEADER=1`; enable that only behind a reverse proxy that
  authenticates users and overwrites the header. The CLI reads everything unless `--as GROUP` is given. ACLs are
  copied at indexing time: re-index after permissions change in the source system.
- **Data leaving your network.** The Anthropic, OpenAI and Cohere back ends send the question and the retrieved
  passages to that provider. For documents that must stay on your infrastructure use a self-hosted model through
  `--base-url`, the local cross-encoder, and a local embedding model.
- **Prompt injection.** Indexed documents are untrusted input. Prompts say so, the model has no tools beyond the
  output schema, and nothing it returns is executed. A citation check proves that a quote exists in the cited
  passage, not that the answer drawn from it is right.
- **Traces.** OpenTelemetry export sends timings and counts. Query and document text are excluded unless
  `ESEARCH_TRACE_CONTENT=1`.
- Never commit API keys, `.env` files, indexes, benchmark data, model weights or run folders. The `.gitignore`
  excludes the usual locations (`.esearch/`, `data/`, `runs/`, `.env`).
