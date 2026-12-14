# HydraDB-inspired reranker ablation v2

> Historical experiment record. See [the final research index](README.md) for completed results and decisions. These records are not the production default.

## Design

The v1 graph proxy recovered more evidence in multi-document candidate pools but
MiniLM did not retain that advantage in the top ten. This experiment changes
only the **reranker implementation**: Qwen3-Reranker-0.6B Q8_0 through llama.cpp
instead of the MiniLM INT8 ONNX model. It replays the exact v1 candidates,
candidate ordering, title plus IDF-selected 160-word passage (stride 120),
and metric definitions. Model-native tokenization, templates, sequence limits
and quantizations differ; the passage strings themselves are unchanged.
This is a development ablation, not a replication of HydraDB.

The primary scope is all 64 frozen EnterpriseRAG-Bench Confluence questions
(5,189 documents, 2,521 unique query–candidate pairs across each query's union).
The pilot is defined in advance as every eighth question in the original v1
report order (8 questions, 315 pairs); it is a CPU feasibility check, not a
representative or held-out accuracy estimate. No model, graph or threshold
selection is allowed based on pilot labels. The same reranker scores are shared
across the base, control-expanded and graph-expanded arms. Candidate recall
cannot change. Official qrels are first loaded after ranking the declared scope.

## Reproduce

Follow the data setup in [v1](hydradb-graph-probe.md). Download the Q8_0 GGUF
from [the pinned model revision](https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/tree/a02f48bb4f057028298c21fa033da2b30d7742d5)
and use llama.cpp release [b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171).
The script checks the downloaded model SHA-256, source question hash, corpus
identity, frozen candidate counts and exact baseline metrics. A local relevance
and input-order smoke test must pass before scoring.

In one terminal, run the local CPU server:

```sh
llama-server -m /path/to/model.gguf --reranking --pooling rank \
  --host 127.0.0.1 --port 18765 -t 8 -tb 8 -c 16384 -np 16 \
  -b 1024 -ub 1024 -ngl 0
```

In the project's Python environment, run:

```sh
PYTHONPATH=src python evaluation/probe_qwen_reranker.py \
  --slice /path/to/slice_0001 --slice /path/to/slice_0002 \
  --questions /path/to/questions.jsonl --model /path/to/model.gguf \
  --checkpoint /path/to/qwen-reranker-checkpoint.jsonl \
  --output runs/hydradb-qwen-probe-v2/pilot.json --pilot
```

To finish all 64, omit `--pilot`, reuse the same checkpoint and set a new
output path such as `runs/hydradb-qwen-probe-v2/report.json`. Completed rows
are reused only if the provenance and frozen pool match. Every successful
scoring response is checked for finite scores and exact candidate coverage.
No result file is emitted until every query in the declared scope completes.
No output is overwritten. CPU time includes passage selection and scoring
shared by all arms, so it is **not** an end-to-end latency comparison.

## Measured pilot: 2026-12-14

**8/8 queries, 315/315 candidate pairs, 120,890 prompt tokens; zero failed
responses or logged input truncations.** CPU passage selection and shared scoring
took 298.04 seconds total (median 37.97 seconds/query). Both relevance/order
smoke tests passed. The scope is only the prespecified pilot. Do not compare
these metrics with the full 64-query v1 headline.

| Candidate arm | MiniLM Recall@10 | Qwen Recall@10 | MiniLM MRR@20 | Qwen MRR@20 |
|---|---:|---:|---:|---:|
| Frozen RRF (no reranking) | 0.6875 | 0.6875 | 0.7583 | 0.7583 |
| RRF reranked | 0.6042 | 0.8125 | 0.6632 | 0.5354 |
| Control expanded + reranked | 0.6042 | 0.7917 | 0.5250 | 0.4479 |
| Graph expanded + reranked | 0.5417 | 0.7917 | 0.6562 | 0.5312 |

On the three multi-gold pilot queries, Recall@10 was 0.8333 for frozen RRF,
0.8333 for Qwen reranking without expansion, and 0.7778 for either expanded
Qwen arm. Qwen's base-pool Recall@10 improvement versus frozen RRF came from
**one query** (qst_0272, relevant document rank 15 → 2; 1 win, 0 losses,
7 ties). Against MiniLM on the same pool, Qwen improved 3 queries and tied 5.
However, several early relevant results fell: qst_0011 first relevant rank
1 → 5, qst_0384 first relevant rank 1 → 3, and qst_0441 first relevant rank
1 → 4. In qst_0441 graph expansion found two additional gold documents but
the Qwen top ten retained only two of six total gold documents instead of
three under frozen RRF.

Graph + Qwen improved 0.25 Recall@10 over graph + MiniLM, but was 0.0208
below Qwen on the original RRF pool. Its Recall@10 tied the equal-budget
control and its MRR exceeded the control by 0.0833. None is an accepted
improvement: the small exploratory pilot is not independent evidence, and
all reranked arms reduced MRR relative to frozen RRF.

**Decision:** do not merge. Run all 64 with this exact protocol before
considering separately a predeclared rank-fusion ablation (to preserve
strong RRF ranks). Confirm any selected change on a held-out cohort.
An extrapolation from the current CPU pilot is roughly 40 min for all 64;
this is not measured full-run latency. Remaining 56 queries have not run.

Validation: 46 repository tests passed, one pre-existing README heading
contract failed. The standalone score contract check rejected duplicate,
missing, out-of-range and non-finite scores and correctly restored shuffled
indices (5/5 cases).

[Raw pilot report](../../../runs/hydradb-qwen-probe-v2/pilot.json) ·
[Resumable checkpoint](../../../runs/hydradb-qwen-probe-v2/checkpoint.jsonl)

## Full run recovery (2026-12-14)

The first [GitHub Actions run](https://github.com/kolihhan/local-rag-search/actions/runs/49219662612)
completed 34/64 queries (1,341/2,521 pairs including the pilot). Query
`qst_0259` returned HTTP 400 because llama.cpp allocated only 1,024
tokens per slot (`-c 16384 -np 16`), while a candidate input required
1,180 tokens. The run uploaded its partial checkpoint and server log.
The recovered 34-query checkpoint was verified against the original pilot,
frozen candidate pools and ranks, report hash, and finite scores; the old
server logged zero input truncations. The artifact SHA-256 was verified.

The retry uses 65,536 total context and 4 slots (16,384 per slot), the same
pinned model/server, and unchanged queries and passage strings. It resumes
the remaining 30 queries using
[checkpoint-recovered-34.jsonl](../../../runs/hydradb-qwen-probe-v2/checkpoint-recovered-34.jsonl).
This is a capacity fix, not a model or retrieval ablation change. Timing
across the two Actions runs and the local pilot is not comparable.
A full report is published only when all 64 queries and 2,521 pairs verify.
