# Reranker v3: fixed paired evaluation protocol

> Historical experiment record. See [the final research index](README.md) for completed results and decisions. These records are not the production default.

Pre-registered 2026-12-14 after the [v2 MRR audit](hydradb-qwen-mrr-audit.md).
The v2 full result showed Recall@10 0.8331, MRR@20 0.6975 for Qwen-only rerank;
the post-hoc top-1 preserving diagnostic gave 0.8331 / 0.7647. Do not promote
that diagnostic as a validated gain.

## Cohort availability and limitations

Verified official v1.0.0 question files and both Confluence slice SHA-256s,
5,189 documents and frozen corpus identity. Among all 500 core rows, **exactly
64** have all gold documents in this corpus; all are already development
queries. Of 100 extra rows, exactly 12 are compatible, all metadata. These
12 have different question text from the core 64 (two IDs overlap across
files; they belong to different namespaces). They were already used in
retriever development, so they are unseen only by this particular Qwen
rank-policy experiment, not a fully independent system test. No remaining
untouched official compatible cohort exists in this corpus.

## Two isolated experiments

| Cohort | Frozen pool | Comparison | Expected physical pairs |
|---|---|---|---:|
| 12 extra metadata questions | dev-v2 RRF top 20 | frozen RRF vs Qwen single vs preserve RRF #1 and Qwen rest | 240 |
| 64 core development questions | core-v1 RRF top 20 | frozen RRF vs Qwen single vs Qwen top-3 passages/max | 3,821 |

Core uses **four deterministic shards**, original IDs ordered by baseline,
indices `0::4`, `1::4`, `2::4`, `3::4` (16 queries each). Metadata is
unsharded. No graph or candidate expansion; no label-guided passage
selection; no parameter tuning. Same Qwen3-Reranker-0.6B Q8_0 model and llama.cpp
build as v2. Context 16,384 per slot (65,536 total, 4 slots); preflight
max UTF-8 bytes of query plus passage was 2,631 (core) / 2,014 (metadata),
excluding model template. Batches are capped at 16 pairs. Before rank
scoring each job runs a positive/negative relevance and reversed-input
smoke test, excluded from physical pair counts.

The treatment changes only the number of passages contributing to document
score: same title, 160 whitespace-word window, 120 stride, IDF query coverage;
choose up to 3 unique passages in descending coverage with stable input order
on ties. The first passage must equal the v2 best-passage function. Each
core document's **fresh first-passage score is shared between the control
and treatment**; multi uses maximum across all available selected passages.
No old v2 score is reused, and the newly scored single-passage ranks and
score differences are checked against the saved v2 result. Differences
could reflect backend or tied-passage selection, and the paired comparison
uses only the contemporaneous fresh scores.

The 3-passage arm spends more model work (3,821 actual pairs vs 1,280
single-passage pairs on core); it is not an equal-compute comparison. We
will report pairs and elapsed scoring time, not a statistically validated
speedup or end-to-end latency claim. CPU shards run in parallel on standard
GitHub-hosted runners. The primary comparison is macro Recall@10 and MRR@20;
add Hit@10, all evidence@10, and paired wins/losses/ties.

## Acceptance rules

- Metadata: check whether Top-1 preservation improves MRR relative to single
  Qwen while retaining its Recall, and compare to frozen RRF. With n=12 and
  metadata-only, a positive result is a cross-question diagnostic only.
- Core: prefer multi-passage only if both Recall and MRR improve over its
  freshly scored single-passage control, and weigh the extra pair cost.
  Both results are exploratory in this already-seen cohort.
- Do not tune from these labels, do not characterize an improvement as
  held-out, do not merge to main. A genuinely untouched corpus/cohort is
  required before adopting a production default.

## Reproduction, verification and recovery

`evaluation/probe_qwen_v3.py run` takes verified extracted slices, the official
question file for the named cohort, the pinned GGUF file and local llama.cpp
reranking endpoint, a shard index, output and append-only checkpoint path.
`aggregate` requires all five shard reports, validates cohort/shard IDs,
provenance, pair counts, and publishes the combined report. The separate
[Actions workflow](workflows/hydradb-reranker-v3.yml) stages data
and runner files with hash checks, runs all shards, checks no logged input
truncations, and uploads each checkpoint and server log even if scoring
fails. The combined report is committed only when all 76 queries and 4,061
physical pairs verify. It is a research-branch result, not a change to the
main search implementation.

Local preflight used actual corpus and actual official qrels with mocked
reranker scores: all 76 baseline ranks/metrics verified, all five reports
aggregated, and expected actual input pair counts were established.
The synthetic metrics were discarded and are **not** performance results.
