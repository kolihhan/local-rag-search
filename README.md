# Local RAG Search

Local hybrid retrieval with BM25, Qwen embeddings, and reciprocal rank fusion (RRF).

## Key result

Frozen evaluation on **64 Confluence-only, qrel-compatible core queries** from EnterpriseRAG-Bench v1.0.0 over **5,189 documents**:

| Retrieval arm | Recall@10 | MRR@20 | Hit@10 |
|---|---:|---:|---:|
| BM25 | 0.7341 | 0.6792 | 0.7969 |
| Qwen Dense | 0.6797 | 0.6919 | 0.7656 |
| **BM25 + Dense RRF** | **0.7630** | **0.7418** | **0.8438** |

In this frozen slice, RRF recovered **5 BM25 top-10 misses** while losing 2 BM25 top-10 hits. That supports hybrid retrieval here; it is not a claim that fusion is universally better.

Source of truth: [`runs/enterprise-rag-qwen-core-v1/report.json`](runs/enterprise-rag-qwen-core-v1/report.json).

**Research archive (not the shipped default):** [HydraDB-inspired reranker experiments](docs/research/hydradb/README.md) includes the completed 64-query graph/reranker ablations, MRR audit, 12-query metadata check, raw outputs, and reproduction scripts. The canonical result above is unchanged.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> B[BM25 lexical]
    Q --> D[Qwen dense]
    B --> F[RRF fusion]
    D --> F
    F --> R[Ranked results]
    R --> P[Rank provenance]
```

```text
query
  ├─→ BM25 ─────┐
  └─→ Qwen Dense ├─→ RRF ─→ ranked results
                 ┘             ├─ BM25 rank
                               ├─ Dense rank
                               └─ final RRF rank
```

The repository keeps one shared `SearchService` behind the browser demo, CLI, and FastAPI surface.

## What the system exposes

- **Lexical vs semantic retrieval** — compare BM25 and local Qwen dense behavior on the same query.
- **Fusion provenance** — inspect BM25 rank, Dense rank, and final RRF rank per result.
- **Stable document identity** — keep document IDs and collection context visible through the pipeline.
- **Embedding cache** — avoid recomputing unchanged local embeddings.
- **Typed query signals** — optionally provide `lex`, `vec`, `hyde`, and `intent` fields.
- **One service boundary** — browser demo, CLI, and FastAPI all use the same retrieval implementation.

## Quickstart

```bash
uv sync
uv run uvicorn local_rag.api:demo_app --reload
```

Open **http://127.0.0.1:8000** and search the bundled corpus.

> [!NOTE]
> The bundled browser demo intentionally uses the deterministic lightweight `SimpleEmbeddingProvider`, so it works without Ollama. The measured serious benchmark path uses Qwen3-Embedding-0.6B through Ollama. The demo is a product sanity surface, not the source of the Qwen benchmark numbers.

Or from the CLI:

```bash
uv run rag-search --corpus demo_docs query "why were buyers unable to finish a purchase?" --explain
```

For local Qwen embeddings:

```bash
ollama pull qwen3-embedding:0.6b
uv run rag-search --embedding ollama --corpus demo_docs query "payment failure"
```

Windows users can run `run-demo.cmd` or `run-api.cmd`.

## Examples

Typed hybrid query with explain mode:

```bash
rag-search query "payment incident" \
  --lex "payment authorization" \
  --vec "users could not finish checkout" \
  --hyde "Payment checkout failed because authorization was rejected" \
  --explain
```

The CLI `--explain` option controls presentation of rank details. At the service/API layer, provenance fields are part of the stable `SearchResult` contract and are returned regardless; the current `explain` request flag is retained for interface compatibility rather than changing retrieval math or response shape.

## Evaluation

> [!IMPORTANT]
> The resume-facing run is a **64-query Confluence slice**, **not the full EnterpriseRAG-Bench leaderboard benchmark**. Retrieval metrics measure ranking quality, not generated-answer quality.

The repository also includes a **6-query deterministic demo evaluation** for local product checks:

| Demo mode | Recall@10 | MRR@20 |
|---|---:|---:|
| BM25 lexical | 83.3% | 70.0% |
| Demo dense | 100.0% | 70.8% |
| Hybrid RRF | **100.0%** | **77.4%** |

That 6-query run is a **product sanity check**, **not research evidence**. Evaluation queries and gold document IDs stay outside runtime search inputs.

The older 12-query metadata-extra Qwen experiment remains in the repository as historical development evidence. It is no longer the canonical source for portfolio metrics; see `docs/p2-enterprise-rag-benchmark.md`.

## Design decisions

This project is inspired by QMD, not a QMD clone; see [QMD inspiration](docs/qmd-inspiration.md).

- **BM25 + dense retrieval** so exact identifiers and semantic paraphrases can both surface.
- **RRF instead of raw-score mixing** because BM25 and vector scores are not directly comparable.
- **Visible provenance** so retrieval decisions can be inspected rather than treated as a black box.
- **Persistent embedding cache** for repeatable local runs without rebuilding unchanged vectors.
- **Thin interfaces** around one `SearchService` instead of separate retrieval implementations per UI.

## Limitations

- The frozen evaluation is Confluence-only.
- Dense retrieval adds embedding/index cost that BM25 avoids.
- On the measured local 64-query run, hybrid query latency was materially higher than BM25; the quality/latency trade-off should be treated as environment-specific rather than a universal deployment number.
- The browser demo uses a small bundled corpus and lightweight embedding fixture rather than the benchmark dataset/model path.
- Retrieval quality does not imply end-to-end answer quality.

More detail: [`docs/architecture.md`](docs/architecture.md) · [`docs/design-decisions.md`](docs/design-decisions.md) · [`docs/qmd-inspiration.md`](docs/qmd-inspiration.md)
