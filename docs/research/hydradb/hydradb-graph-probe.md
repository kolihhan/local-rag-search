# HydraDB-inspired graph expansion: offline probe v1

> Historical experiment record. See [the final research index](README.md) for completed results and decisions. These records are not the production default.

## Question and protocol

Can a one-hop corpus-derived relationship graph recover additional relevant
Confluence pages, beyond a fixed frozen RRF candidate set and ordinary
lexical/dense candidate expansion?

This is an inexpensive **development probe**, not a HydraDB implementation or
an end-to-end rerun. It preserves the existing 64-question / 5,189-document
EnterpriseRAG-Bench v1.0.0 cohort and consumes only the saved rankings from the
frozen core report. Corpus identity and original question SHA-256 must match.
The official qrels are only used after all rankings have been computed.

Four arms are compared:

1. Frozen RRF top 20, replayed unchanged.
2. The same 20 candidates, reranked with a CPU INT8 MS MARCO MiniLM cross-encoder.
3. The same candidates plus up to 10 extra documents from the existing BM25/dense
   top-20 lists, interleaved and deduplicated, then reranked.
4. The same candidates plus up to 10 extra documents reached via a document–phrase–
   document graph, then reranked.

Expansion budgets are matched per question between arms 3 and 4. All reranked
arms share computed cross-encoder scores so differences cannot arise from
different model passes. The graph is built from rare trigrams appearing in a
corpus title (document frequency 2–20); edges connect pages sharing an eligible
phrase. Expand one hop from the first five RRF results, ranked by inverse
frequency and seed rank. This is a deliberately simple **lexical proxy for
relation extraction**, not typed entities, temporal edges, or an LLM-built KG.

For each candidate, the cross-encoder reads the title and best 160-word
passage (stride 120; selected by query-term IDF coverage; model max length 256).
No new Qwen embeddings or queries are generated. Timings measure the shared
union rerank call and graph expansion, not comparable end-to-end latency.

## Reproduce

Get `confluence_slice_0001.zip`, `confluence_slice_0002.zip`, and
`questions.jsonl` from [the official v1.0.0 release](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/releases/tag/v1.0.0).
Extract each zip into a separate directory. SHA-256 values are recorded in
the frozen baseline report.

Download `tokenizer.json` and `onnx/model_quint8_avx2.onnx` from
[cross-encoder/ms-marco-MiniLM-L-6-v2 at pinned revision](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a).
Put both files directly in the model directory. The quantized artifact requires
an AVX2-capable CPU; this probe makes no GPU or external inference request.

Install the experiment-only dependencies in the project's environment:

```sh
uv pip install numpy onnxruntime tokenizers
uv run --no-sync python evaluation/probe_graph_expansion.py \
  --slice /path/to/slice_0001 --slice /path/to/slice_0002 \
  --questions /path/to/questions.jsonl --model-dir /path/to/minilm \
  --output runs/hydradb-graph-probe-v1/reproduction.json
```

The probe never overwrites an existing result. Its reference is HydraDB's
[general technical report](https://benchmarks.hydradb.com/hydradb), not its
closed experiment stack. No claim of reproducing its score is made.

## Measured result: 2026-12-14

The frozen corpus identity and question hash matched. All 64 rows completed;
the replay reproduced the prior RRF metrics exactly. The graph had 8,789
eligible phrase nodes and 5,132 connected documents. Indexing took 4.31 s.
On this CPU, median graph expansion was 0.26 ms and median shared-union passage
selection/reranking was 844 ms (not end-to-end latency).

| Arm | Recall@10 | MRR@20 | Hit@10 | All gold@10 |
|---|---:|---:|---:|---:|
| Frozen RRF | 0.7630 | 0.7418 | 0.8438 | 0.6875 |
| RRF + rerank | 0.7615 | 0.6385 | 0.8594 | 0.6719 |
| RRF + control expansion + rerank | 0.7484 | 0.5995 | 0.8438 | 0.6562 |
| RRF + graph expansion + rerank | 0.7283 | 0.6295 | 0.8281 | 0.6250 |

| Scope | Frozen RRF candidate Recall@20 | Control pool recall | Graph pool recall |
|---|---:|---:|---:|
| All 64 | 0.8513 | 0.8760 | 0.8786 |
| Single gold (42) | 0.8810 | 0.9048 | 0.8810 |
| Multiple gold (22) | 0.7947 | 0.8212 | 0.8742 |

Pool recall is the fraction of gold in all candidates before reranking; expanded
pools contain up to 30 candidates, so these are not Recall@10 scores.
The graph's multi-gold pool advantage over the equal-budget non-graph control
was 5.30 percentage points. However, final multi-gold Recall@10 fell from
0.6742 (original RRF) to 0.6640, and overall RRF + graph + reranking produced 6
per-query recall improvements, 9 regressions and 49 ties versus the frozen RRF.

**Decision: do not merge or claim an improvement.** The graph proxy offers
candidate discovery on multi-gold cases, but this reranking pipeline did not
translate that into top-ten evidence. Reranking itself also reduced MRR
substantially. Next, test a stronger retrieval-specific cross-encoder on the
same saved candidate pools as a single-variable ablation; use an independently
held-out cohort before accepting a change. The 64 cases are exploratory now.

Raw rankings and metrics: [report.json](../../../runs/hydradb-graph-probe-v1/report.json).
