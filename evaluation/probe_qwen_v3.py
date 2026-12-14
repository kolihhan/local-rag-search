"""Fixed-cohort reranker ablations. All ranking decisions precede evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import time

from probe_graph_expansion import (
    ROOT, _sha256, best_passage, corpus_identity, load_enterprise_rag_txt_corpus, metrics, tokens,
)
from probe_qwen_reranker import MODEL, REVISION, MODEL_SHA256, SERVER, scores

BASELINES = {
    "core": ROOT / "runs/enterprise-rag-qwen-core-v1/report.json",
    "metadata": ROOT / "runs/enterprise-rag-qwen-dev-v2/report.json",
}
PREVIOUS = ROOT / "runs/hydradb-qwen-probe-v2/report.json"
CLAIM = "exploratory fixed-cohort paired passage and rank-policy ablations"
SHARDS = {"core": 4, "metadata": 1}
COUNTS = {"core": 64, "metadata": 12}
EXPECTED_PAIRS = {"core": 3821, "metadata": 240}


def top_passages(query, doc, idf, limit):
    words = doc.text.split()
    terms = set(tokens(query))
    chunks = [" ".join(words[i:i + 160]) for i in range(0, max(1, len(words)), 120)]
    ranked = sorted(chunks, key=lambda p: -sum(idf.get(t, 0.) for t in terms & set(tokens(p))))
    # Same stable first passage as v2; deduplicate identical text.
    chosen = [doc.title + "\n" + p for p in list(dict.fromkeys(ranked))[:limit]]
    if chosen[0] != best_passage(query, doc, idf):
        raise ValueError("passage-selection replay mismatch")
    return chosen


def rank_arms(base, doc_scores, cohort):
    if list(doc_scores) != base or any(not v or any(not math.isfinite(s) for s in v) for v in doc_scores.values()):
        raise ValueError("invalid score coverage")
    single = sorted(base, key=lambda d: -doc_scores[d][0])
    arms = {"rrf_frozen": base, "qwen_single": single}
    if cohort == "metadata":
        arms["keep_top1"] = base[:1] + [d for d in single if d != base[0]]
    else:
        arms["qwen_multi_max"] = sorted(base, key=lambda d: -max(doc_scores[d]))
    return arms


def summarize(rows):
    names = list(next(iter(rows.values()))["metrics"])
    summary = {}
    for name in names:
        arms = [r["metrics"][name] for r in rows.values()]
        summary[name] = {m: statistics.mean(a[m] for a in arms) for m in arms[0]}
    return summary


def run(args):
    if args.output.exists():
        raise SystemExit("Refusing to overwrite an existing report")
    old = json.loads(BASELINES[args.cohort].read_text())
    previous = json.loads(PREVIOUS.read_text()) if args.cohort == "core" else None
    ids = old["question_ids"]
    if len(ids) != COUNTS[args.cohort] or len(set(ids)) != len(ids):
        raise ValueError("frozen question count mismatch")
    if not 0 <= args.shard < SHARDS[args.cohort]:
        raise ValueError("invalid shard index")
    selected = ids[args.shard::SHARDS[args.cohort]]
    expected_hash = (old["provenance"]["core_questions_sha256"] if args.cohort == "core"
                     else old["provenance"]["sha256"]["extra_questions"])
    if _sha256(args.questions) != expected_hash or _sha256(args.model) != MODEL_SHA256:
        raise ValueError("question or model hash mismatch")
    docs = load_enterprise_rag_txt_corpus(roots=args.slice)
    identity = corpus_identity(list(docs))
    if len(docs) != 5189 or identity != old["provenance"]["corpus_identity"]:
        raise ValueError("frozen corpus mismatch")
    by_id = {d.doc_id: d for d in docs}
    questions = {q["question_id"]: q["question"] for q in map(json.loads, args.questions.read_text().splitlines())
                 if q["question_id"] in selected}
    if set(questions) != set(selected):
        raise ValueError("question IDs mismatch")
    baseline = old["arms"]["rrf"]["per_query"]
    df = Counter()
    for doc in docs:
        df.update(set(tokens(doc.title + "\n" + doc.text)))
    idf = {t: math.log((len(docs) + 1)/(n + 1)) for t, n in df.items()}
    # Label-free interface smoke test; no score tuning.
    positive, negative = "Kuala Lumpur is the capital of Malaysia.", "Oranges are fruit."
    for passages, expected in (([positive, negative], 0), ([negative, positive], 1)):
        values, _ = scores(args.endpoint, "What is the capital of Malaysia?", passages)
        if max(range(2), key=lambda i: values[i]) != expected:
            raise ValueError("relevance/order smoke test failed")

    meta = {
        "cohort": args.cohort, "shard": args.shard, "shards": SHARDS[args.cohort],
        "selected_ids": selected, "baseline_sha256": _sha256(BASELINES[args.cohort]),
        "questions_sha256": expected_hash, "corpus_identity": identity, "model": MODEL,
        "model_revision": REVISION, "model_sha256": MODEL_SHA256, "server": SERVER,
        "limit_passages": 3 if args.cohort == "core" else 1,
        "chunk_words": 160, "stride_words": 120, "batch_pairs": 16,
    }
    rows = {}
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint.exists():
        records = list(map(json.loads, args.checkpoint.read_text().splitlines()))
        if records[0] != meta:
            raise ValueError("checkpoint provenance mismatch")
        for record in records[1:]:
            qid = record.pop("qid")
            if qid not in selected or qid in rows:
                raise ValueError("invalid checkpoint query")
            rows[qid] = record
    else:
        args.checkpoint.write_text(json.dumps(meta) + "\n")
    for i, qid in enumerate(selected, 1):
        base = baseline[qid]["ranking"]
        if len(base) != 20 or len(set(base)) != 20 or any(d not in by_id for d in base):
            raise ValueError("invalid base candidate set")
        if qid not in rows:
            start = time.perf_counter()
            passages = {d:top_passages(questions[qid], by_id[d], idf, meta["limit_passages"]) for d in base}
            flat = [p for d in base for p in passages[d]]
            values, prompt_tokens = [], 0
            for offset in range(0, len(flat), meta["batch_pairs"]):
                s, n = scores(args.endpoint, questions[qid], flat[offset:offset + meta["batch_pairs"]])
                values.extend(s)
                prompt_tokens += n
            if len(values) != len(flat):
                raise ValueError("incomplete score response")
            doc_scores = {}
            offset = 0
            for d in base:
                doc_scores[d] = values[offset:offset + len(passages[d])]
                offset += len(passages[d])
            row = {
                "scores": doc_scores, "rankings": rank_arms(base, doc_scores, args.cohort),
                "pairs": len(flat), "prompt_tokens": prompt_tokens, "seconds": time.perf_counter()-start,
            }
            rows[qid] = row
            with args.checkpoint.open("a") as f:
                f.write(json.dumps({"qid": qid, **row}) + "\n")
            print(f"{args.cohort}-{args.shard} {i}/{len(selected)} {qid}: {len(flat)} pairs, {row['seconds']:.1f}s", flush=True)
        row = rows[qid]
        if (row["rankings"] != rank_arms(base, row["scores"], args.cohort)
                or row["pairs"] != sum(len(s) for s in row["scores"].values())
                or any(len(s) > meta["limit_passages"] for s in row["scores"].values())):
            raise ValueError("checkpoint score/ranking mismatch")

    # Only now read the official evaluation labels.
    qrels = {q["question_id"]:set(q["expected_doc_ids"]) for q in map(json.loads, args.questions.read_text().splitlines())
             if q["question_id"] in selected}
    for qid in selected:
        gold = qrels[qid]
        if not gold or not gold <= by_id.keys():
            raise ValueError("invalid qrels")
        row = rows[qid]
        row["gold_count"] = len(gold)
        row["metrics"] = {a:metrics(rank, gold) for a,rank in row["rankings"].items()}
        expected = baseline[qid]
        if (abs(row["metrics"]["rrf_frozen"]["recall_at_10"] - expected["recall_at_10"]) > 1e-12
                or abs(row["metrics"]["rrf_frozen"]["mrr_at_20"] - expected["reciprocal_rank_at_20"]) > 1e-12):
            raise ValueError("frozen baseline replay mismatch")
        if previous:
            ref = previous["per_query"][qid]
            row["v2_single_rank_exact_match"] = row["rankings"]["qwen_single"] == ref["rankings"]["rrf_rerank"]
            row["v2_single_max_abs_score_diff"] = max(abs(row["scores"][d][0]-ref["scores"][d]) for d in row["scores"])
    result = {**meta, "status": "complete", "n": len(selected), "pairs": sum(r["pairs"] for r in rows.values()),
              "prompt_tokens": sum(r["prompt_tokens"] for r in rows.values()),
              "failed_responses": 0, "scoring_seconds": sum(r["seconds"] for r in rows.values()), "summary": summarize(rows),
              "per_query": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "per_query"}, indent=2), flush=True)


def aggregate(args):
    if args.output.exists():
        raise SystemExit("Refusing to overwrite an existing report")
    reports = [json.loads(p.read_text()) for p in args.inputs.glob("**/report.json")]
    if len(reports) != sum(SHARDS.values()):
        raise ValueError("expected exactly five completed shard reports")
    result = {"status":"complete", "scope":CLAIM, "model":MODEL, "model_sha256":MODEL_SHA256,
              "timing_note":"parallel CPU shard time is diagnostic only; no repeat-validated latency claim", "cohorts":{}}
    for cohort in COUNTS:
        baseline_report = json.loads(BASELINES[cohort].read_text())
        ids = baseline_report["question_ids"]
        expected_questions_hash = (baseline_report["provenance"]["core_questions_sha256"] if cohort == "core"
                                   else baseline_report["provenance"]["sha256"]["extra_questions"])
        shards = sorted((r for r in reports if r["cohort"] == cohort), key=lambda r:r["shard"])
        if [r["shard"] for r in shards] != list(range(SHARDS[cohort])):
            raise ValueError("missing or duplicate shard")
        rows = {}
        for shard in shards:
            expected = ids[shard["shard"]::SHARDS[cohort]]
            if (shard["status"] != "complete" or shard["model_sha256"] != MODEL_SHA256
                    or shard["baseline_sha256"] != _sha256(BASELINES[cohort])
                    or shard["questions_sha256"] != expected_questions_hash
                    or shard["corpus_identity"] != baseline_report["provenance"]["corpus_identity"]
                    or shard["failed_responses"] != 0
                    or shard["selected_ids"] != expected or list(shard["per_query"]) != expected
                    or shard["n"] != len(expected)):
                raise ValueError("shard provenance or query coverage mismatch")
            rows.update(shard["per_query"])
        if set(rows) != set(ids) or len(rows) != COUNTS[cohort]:
            raise ValueError("cohort coverage mismatch")
        rows = {q:rows[q] for q in ids}
        counts = [r["pairs"] for r in rows.values()]
        if (sum(counts) != EXPECTED_PAIRS[cohort]
                or any(not 20 <= n <= (60 if cohort == "core" else 20) for n in counts)):
            raise ValueError("pair count mismatch")
        outcome = {
            "n":len(rows), "pairs":sum(counts), "prompt_tokens":sum(r["prompt_tokens"] for r in rows.values()),
            "scoring_seconds":sum(r["seconds"] for r in rows.values()), "summary":summarize(rows),
            "shard_provenance":[{k:v for k,v in s.items() if k not in ("per_query","summary")} for s in shards],
            "per_query":rows,
        }
        if cohort == "core":
            outcome["v2_exact_single_rank_matches"] = sum(r["v2_single_rank_exact_match"] for r in rows.values())
            outcome["v2_max_abs_score_diff"] = max(r["v2_single_max_abs_score_diff"] for r in rows.values())
        target = "qwen_multi_max" if cohort == "core" else "keep_top1"
        outcome["paired_vs_single"] = {}
        for metric in ("recall_at_10", "mrr_at_20"):
            deltas = [r["metrics"][target][metric] - r["metrics"]["qwen_single"][metric] for r in rows.values()]
            outcome["paired_vs_single"][metric] = {
                "mean_delta": statistics.mean(deltas),
                "wins":sum(d > 1e-12 for d in deltas), "losses":sum(d < -1e-12 for d in deltas),
                "ties":sum(abs(d) <= 1e-12 for d in deltas),
            }
        result["cohorts"][cohort] = outcome
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for cohort, r in result["cohorts"].items():
        print(cohort, r["n"], "queries", r["pairs"], "pairs")
        print(json.dumps(r["summary"], indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--cohort", choices=COUNTS, required=True)
    rp.add_argument("--shard", type=int, required=True)
    rp.add_argument("--slice", type=Path, action="append", required=True)
    rp.add_argument("--questions", type=Path, required=True)
    rp.add_argument("--model", type=Path, required=True)
    rp.add_argument("--endpoint", default="http://127.0.0.1:18765/reranking")
    rp.add_argument("--checkpoint", type=Path, required=True)
    rp.add_argument("--output", type=Path, required=True)
    ap = sub.add_parser("aggregate")
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    (run if args.command == "run" else aggregate)(args)


if __name__ == "__main__":
    main()
