# HydraDB-inspired retrieval research · archived 2026-12-14

**Status:** completed and archived into main as research evidence. The
shipped BM25 + Dense RRF implementation and its canonical results are
unchanged. Qwen reranking and graph expansion are experimental, not API
defaults. This is not a reproduction of HydraDB.

## Decision record

| 64 core queries (5,189 documents) | Recall@10 | MRR@20 | Decision |
|---|---:|---:|---|
| Canonical BM25 + Dense RRF | 0.7630 | 0.7418 | Keep as production baseline |
| V1 Graph + MiniLM | 0.7283 | 0.6295 | Reject |
| V2 Qwen single | 0.8331 | 0.6975 | Recall improves; MRR regresses |
| V2 Graph + Qwen | 0.8358 | 0.6878 | +0.27pp Recall vs Qwen; not worth complexity yet |
| V2 preserve RRF top 1, Qwen rest (offline post-hoc) | 0.8331 | 0.7647 | Promising research candidate |
| V3 fresh Qwen single | 0.8331 | 0.7046 | Paired control |
| V3 multi-passage max | 0.8065 | 0.7765 | Reject as default: Recall falls and ~3× pairs |
| V3 preserve RRF top 1, Qwen rest (offline post-hoc replay) | 0.8331 | 0.7660 | Consistent direction on fresh scores, not held out |

The best next candidate is **preserve RRF rank 1 and rerank remaining
documents with Qwen**. This is an exploratory decision, not a production
change. V3's 12 metadata questions gave RRF 0.9167 / 0.7986, Qwen single
0.9167 / 0.7917, and preserve-top-1 0.9167 / 0.8194 (Recall@10 / MRR@20).
They were previously used to develop the retriever; neither cohort is
globally held out. Do not combine the two cohorts into a headline number.

On the original 64 queries in v2, 10 correctly top-ranked documents were
demoted by wholesale reranking. Single-passage lexical IDF selection can
also omit the gold answer, and near-topic documents may receive higher
semantic scores. The V3 multi-passage arm scored 3,821 pairs vs 1,280 for
single-passage control and improved MRR (+0.0719; 12 wins, 5 losses, 47 ties)
while reducing Recall (−0.0266; 1 win, 4 losses, 59 ties). No end-to-end
latency/speed claim is supported. V3's fresh single ranks exactly matched
V2 for only 18/64 queries; max absolute score drift was 0.0836. Its paired
passage comparison uses contemporaneous shared scores; the cross-run
difference is a reproducibility limitation, not evidence of an improvement.

The V3 top-1 offline replay above was computed during closeout from
`runs/hydradb-reranker-v3/report.json`, using the frozen baseline qrel IDs
(`gold_ranks` keys). All saved baseline and single-passage per-query metrics
were independently replayed before applying the fixed policy. It did not
perform new model inference or produce a new independent test.

## Evidence, in chronological order

| Stage | Record | Raw output |
|---|---|---|
| V1 graph candidate experiment | [Design and result](hydradb-graph-probe.md) | [64-query report](../../../runs/hydradb-graph-probe-v1/report.json) |
| V2 reranker | [Design, pilot and recovery](hydradb-qwen-probe.md) | [64-query full report](../../../runs/hydradb-qwen-probe-v2/report.json), [pilot](../../../runs/hydradb-qwen-probe-v2/pilot.json), [full checkpoint](../../../runs/hydradb-qwen-probe-v2/checkpoint-full.jsonl) |
| MRR audit | [Root-cause audit and diagnostic replay](hydradb-qwen-mrr-audit.md) | Uses V2 full report and official qrels |
| V3 paired ablations | [Pre-registered protocol](hydradb-reranker-v3.md) | [64 core + 12 metadata report](../../../runs/hydradb-reranker-v3/report.json) |

Completed workflow runs: [V2](https://github.com/kolihhan/local-rag-search/actions/runs/49225770193)
and [V3](https://github.com/kolihhan/local-rag-search/actions/runs/49246181632).
The [original research snapshot](https://github.com/kolihhan/local-rag-search/tree/b81f3003f9fdeddc55fc0b22b7e13bcd59ecfacc)
preserves original paths. One-off workflow definitions are moved to the
[inert workflows directory](workflows/) instead of leaving them active on
main. All raw reports and recorded checkpoints retain their original
`runs/` paths and bytes.

Reproduction scripts:
[graph probe](../../../evaluation/probe_graph_expansion.py),
[Qwen probe](../../../evaluation/probe_qwen_reranker.py),
[paired V3 probe](../../../evaluation/probe_qwen_v3.py).
The V2 and V3 reports are content-linked to the exact frozen corpus,
question source, model revision and SHA-256; follow the stage-specific
reproduction instructions. Relevant regression tests:
[graph](../../../tests/test_graph_expansion_probe.py),
[reranker](../../../tests/test_qwen_v3_probe.py).

## Branch hygiene and next steps

- Main contains the canonical implementation, historical research, and
  documentation. The research branch is eligible for archival after the
  combined tree passes tests; the completed experiment snapshot is also an
  ancestor of the integration merge.
- No automatic reranker or graph activation, no threshold fitting, no new
  production dependency.
- Any follow-on work should start a short-lived branch from current main
  with a genuinely untouched corpus/cohort, predeclared candidate policy,
  and realistic end-to-end latency comparison. The original Confluence
  corpus has no unused compatible official core questions.
- Other open pull requests and independent experiment branches are outside
  this archive.
