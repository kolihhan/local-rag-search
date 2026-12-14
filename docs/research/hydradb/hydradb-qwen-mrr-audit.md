# Qwen reranker MRR regression audit (2026-12-14)

> Historical experiment record. See [the final research index](README.md) for completed results and decisions. These records are not the production default.

## Evidence and scope

Audited the completed [64-query Actions run](https://github.com/kolihhan/local-rag-search/actions/runs/49225770193) and its [full report](../../../runs/hydradb-qwen-probe-v2/report.json), the original EnterpriseRAG-Bench v1.0.0 official questions and both Confluence slices. Artifact ZIP SHA-256 matched the GitHub artifact digest; source question and archive hashes and corpus identity matched the frozen run. All 256 saved rankings (four arms × 64 queries) independently reproduced MRR@20 and Recall@10 against official qrels. No input truncation was logged. This is a frozen candidate replay, not a new end-to-end retrieval test.

## Why MRR fell

MRR@20 is the mean of 1 / first relevant rank, zero if none is present. It only uses the first relevant document; Recall@10 measures the fraction of all gold evidence in the top ten.

| First relevant rank | Frozen RRF | RRF + Qwen | Graph + Qwen |
|---|---:|---:|---:|
| 1 | 44 | 38 | 37 |
| 2–3 | 5 | 12 | 13 |
| 4–10 | 5 | 7 | 7 |
| 11–20 | 4 | 1 | 0 |
| Not in top 20 | 6 | 6 | 7 |

Qwen without expansion improved 10 questions, regressed 12, and tied 42 on MRR. Ten of the 44 originally rank-1 queries were demoted, costing 6.891667 summed reciprocal-rank units (−0.107682 mean MRR). Ten previously lower-ranked queries improved (+4.183333 units, +0.065365 mean); two other queries worsened (−0.125 units, −0.001953 mean). The net is −0.044271 MRR. No previously missing query was recovered without expanding the candidate pool. Recall@10 improved on 9 queries, regressed on 1, tied on 54.

| Query | Frozen first gold rank | Qwen first gold rank | MRR delta |
|---|---:|---:|---:|
| qst_0110 | 1 | 8 | −0.8750 |
| qst_0117 | 1 | 6 | −0.8333 |
| qst_0011 | 1 | 5 | −0.8000 |
| qst_0236 | 1 | 5 | −0.8000 |
| qst_0441 | 1 | 4 | −0.7500 |
| qst_0183 | 20 | 1 | +0.9500 |
| qst_0447 | 4 | 1 | +0.7500 |
| qst_0272 | 15 | 2 | +0.4333 |

### Concrete content failures

The current reranker sees title + a single 160-whitespace-word passage selected by query-token IDF coverage (stride 120), not the full document. Directly inspected the exact reconstructed passages:

- **qst_0110 (1→8):** The canonical Adaptive Degradation Safety & Verification Manual contained the requested canary ramp, but the selected passage discussed metrics/ownership/YAML instead. The non-qrel On-Prem Runtime Protection and Rollback Checklist contained a similar but different 1→5→25→100% rollout and received 0.999561 vs 0.970876 for the gold document.
- **qst_0117 (1→6):** The correct multi-model pipeline PRD contains Alpha (Q1), Beta (Q2), GA (Q3). None of these milestone strings occurred in its selected passage. A different Adaptive SLO Packages PRD includes quarter-based roadmap milestones in its selected passage (0.997252 vs gold 0.989565).
- **qst_0011 (1→5):** Gold bootcamp curriculum states 18 months, absent in selected passage. The top-scoring operator onboarding document discusses a different 6-month renewal (0.957477 vs gold 0.817418).
- **qst_0025 (1→2):** The canonical enterprise cutover communication/escalation document was displaced by a general tenant latency regression runbook discussing P99 rather than the requested P95 escalation gate (0.999898 vs 0.999833). Scores can be nearly saturated even for non-qrel candidates.
- **qst_0236 (1→5):** The gold network regression harness passage has relevant details; the top non-qrel GPU traffic synthesis library also has CI/test/sandbox details. Qwen assigned 0.999675 vs 0.998715 for the gold; passage omission alone does not explain all demotions.
- **qst_0183 (20→1):** The selected gold quantization lab PRD passage does contain the requested metric thresholds, and Qwen found it. This demonstrates the reranker's upside.

These examples establish at least two mechanisms: single-passage selection can hide evidence; semantic relevance can prioritize near-topic but wrong-entity/procedure documents. Hard replacement of the original rank discards strong lexical/dense evidence. A non-qrel document is not necessarily irrelevant in all cases. The examples above do not establish prevalence over all errors.

Graph makes the MRR loss slightly larger: 11 originally rank-1 questions are demoted, one previous hit falls outside top 20, and no previous miss is rescued. It adds just 0.002734 Recall@10 above plain Qwen here; not enough evidence to add graph complexity yet.

## Offline diagnostic interventions (post-hoc, no additional inference)

Preexisting scores/ranks only; original RRF top-20 candidate set unchanged. Equal weighted reciprocal-rank fusion uses k=60 (same constant as the original RRF); the second diagnostic preserves original rank 1 and orders all other candidates by Qwen. These are exploratory on the same 64 development questions and not an independent validation or tuning result.

| Method | Recall@10 | MRR@20 | Hit@10 | All gold@10 |
|---|---:|---:|---:|---:|
| Original RRF | 0.763021 | 0.741797 | 0.843750 | 0.687500 |
| Qwen only rerank | 0.833073 | 0.697526 | 0.890625 | 0.765625 |
| Equal rank RRF (k=60) | 0.827995 | 0.713114 | 0.890625 | 0.765625 |
| Preserve base top 1, Qwen rest | 0.833073 | 0.764670 | 0.890625 | 0.765625 |

The simple top-1 preservation diagnostic recovers MRR without losing measured Recall@10, and exceeds original MRR by 0.022873. Do not choose this as a production default without an independent cohort: it was devised after observing top-1 failures, and preserving an incorrect rank 1 can suppress a correct Qwen prediction. For context, the paired 10,000-resample percentile bootstrap (seed 20261214) for Qwen vs frozen RRF yielded MRR delta 95% interval [−0.126172, +0.035981] and Recall@10 delta [0.004948, 0.140104]; these are descriptive, small-sample and not held-out confirmation.

## Reproduction

With the official questions file and saved full report, run the following from repo root. No model is called:

```python
import json
from statistics import mean
report = json.load(open("runs/hydradb-qwen-probe-v2/report.json"))
questions = {q["question_id"]: q for q in map(json.loads, open("/path/to/questions.jsonl"))}
results = {name: [] for name in ("base", "qwen", "rank_fusion", "keep_top1")}
for qid, row in report["per_query"].items():
    gold = set(questions[qid]["expected_doc_ids"])
    base = row["rankings"]["rrf_frozen"]
    qwen = row["rankings"]["rrf_rerank"]
    assert set(base) == set(qwen)
    rank_q = {d: i + 1 for i, d in enumerate(qwen)}
    fusion = sorted(base, key=lambda d: -(1/(60+base.index(d)+1) + 1/(60+rank_q[d])))
    keep = base[:1] + [d for d in qwen if d != base[0]]
    for name, rank in zip(results, (base, qwen, fusion, keep)):
        recall = len(set(rank[:10]) & gold) / len(gold)
        mrr = next((1/i for i, d in enumerate(rank[:20], 1) if d in gold), 0.)
        results[name].append((recall, mrr))
for name, rows in results.items():
    print(name, mean(x[0] for x in rows), mean(x[1] for x in rows))
```

## Decision

Keep the production main unchanged. First validate a fixed top-1 preservation comparator on an independently held-out cohort (same corpus protocol and candidates, no parameter search). Then isolate the passage-selection bottleneck with a separate controlled multi-passage experiment (e.g., fixed top-3 passages per document, max aggregation versus the current single passage, identical reranker). Record recall, MRR, latency and pair budget. No claim of reproducing HydraDB or of deployment speed is made.
