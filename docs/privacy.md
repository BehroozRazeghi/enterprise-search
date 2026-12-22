# Privacy

A search index repeats what its documents say, so two different tools are needed for two different questions.

| Question | Tool | Guarantee |
|---|---|---|
| Who may see this document's text? | Access control: document ACLs applied before ranking | Restricted text is never ranked, reranked, or sent to an LLM for a caller without access |
| What can be published about the corpus as a whole? | Differential privacy: noisy aggregate counts | The published numbers change little whether or not any single document is in the index |

Search results, citations and generated answers are **not** differentially private and cannot be made so in a
useful way: their purpose is to reveal what specific documents say. They are protected by access control.

## Access control

Each document can carry an ACL (a list of groups). `SearchIndex.mask` removes unreadable chunks before BM25 and
vector scores are ranked, and the Qdrant back end applies the same rule as a payload filter. Filtering after ranking
would leak through result counts and scores, and would let restricted text reach the reranker or the LLM prompt.
See [SECURITY.md](../SECURITY.md) for how the API learns who the caller is.

## Private topic counts

`esearch private-stats topics.json --epsilon 1.0` answers "how many documents mention each topic?" for a fixed,
public list of topics, for example to report what a confidential archive contains without exposing any document.

```bash
esearch index examples/corpus
esearch private-stats examples/topics.json --epsilon 1.0
```

```json
{"topic_counts": {"engineering": 4, "finance": 4, "incidents": 2, "people": 2},
 "epsilon": 0.99999996, "delta": 0, "cap": 1, "alpha": "1001/2721", "privacy_unit": "document"}
```

(The counts are random; yours will differ.)

### Definition

- **Privacy unit and adjacency.** One document. Two corpora are neighbours if one is the other plus or minus a
  single document.
- **Public parameters.** The topic names, their keywords, the cap `C` and the tokenizer are chosen without looking
  at the data.
- **Bounded contribution.** A document votes for at most `C` topics: those with the most keyword matches, ties
  broken by topic name. Adding or removing a document therefore changes the vector of true counts by at most `C`
  in L1 norm.
- **Mechanism.** Independent discrete Laplace noise is added to each count: `P(Z = z) ∝ α^|z|` with
  `α = exp(-ε / C)`, rounded up to a rational number so that it can be sampled exactly with integer arithmetic on
  operating-system randomness. One release is ε-differentially private with δ = 0, and the realised ε, which is
  printed, never exceeds the requested one. Negative results are clamped to zero, which is post-processing.

### What it does not cover

- Repeated releases add up. Two releases at ε = 1 give ε = 2 in total; the tool does not keep a budget ledger.
- Timing, logs, error messages and anything else outside the returned numbers.
- A person or customer mentioned in many documents: the unit is the document, not the person.
- The mechanism has not been independently audited.
