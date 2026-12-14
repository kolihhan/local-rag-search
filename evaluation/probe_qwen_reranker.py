"""Replay v1 candidates with a locally served, pinned Qwen3 reranker."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen

from probe_graph_expansion import (
    ROOT, _sha256, best_passage, corpus_identity, load_core_confluence_set,
    load_enterprise_rag_txt_corpus, metrics, rerank, tokens,
)

MODEL = "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF"
REVISION = "a02f48bb4f057028298c21fa033da2b30d7742d5"
MODEL_SHA256 = "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48"
SERVER = "llama.cpp b13171 (88405c1af)"


def scores(endpoint, query, passages):
    req = Request(endpoint, json.dumps({"query": query, "documents": passages}).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as response:
        result = json.load(response)
    values = {}
    for row in result["results"]:
        i, value = row["index"], float(row["relevance_score"])
        if i in values or not math.isfinite(value):
            raise ValueError("duplicate or invalid score")
        values[i] = value
    if set(values) != set(range(len(passages))):
        raise ValueError("missing or out-of-range score")
    return [values[i] for i in range(len(passages))], result["usage"]["prompt_tokens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", type=Path, required=True, action="append")
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18765/reranking")
    ap.add_argument("--v1", type=Path, default=ROOT / "runs/hydradb-graph-probe-v1/report.json")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true", help="Fixed 8 of 64: every eighth query in original order.")
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("Refusing to overwrite an existing result")
    old = json.loads(args.v1.read_text())
    if _sha256(args.questions) != old["question_sha256"] or _sha256(args.model) != MODEL_SHA256:
        raise ValueError("question or model hash mismatch")
    docs = load_enterprise_rag_txt_corpus(roots=args.slice)
    if len(docs) != 5189 or corpus_identity(list(docs)) != old["corpus_identity"]:
        raise ValueError("corpus mismatch")
    by_id = {d.doc_id: d for d in docs}
    ids = list(old["per_query"])
    if len(ids) != 64:
        raise ValueError("expected 64 frozen queries")
    pilot_ids = ids[::8]
    selected = pilot_ids if args.pilot else pilot_ids + [q for q in ids if q not in pilot_ids]
    queries = {r["question_id"]: r["question"] for r in map(json.loads, args.questions.read_text().splitlines())
               if r["question_id"] in ids}
    if set(queries) != set(ids):
        raise ValueError("question IDs mismatch")

    # Query-independent IDF and exactly the same passage selection as v1.
    df = Counter()
    for doc in docs:
        df.update(set(tokens(doc.title + "\n" + doc.text)))
    idf = {t: math.log((len(docs) + 1)/(n + 1)) for t, n in df.items()}
    positive = "Kuala Lumpur is the capital of Malaysia."
    negative = "Oranges are fruit."
    for passages, expected in (([positive, negative], 0), ([negative, positive], 1)):
        s, _ = scores(args.endpoint, "What is the capital of Malaysia?", passages)
        if max(range(2), key=lambda i: s[i]) != expected:
            raise ValueError("reranker failed relevance/order smoke test")

    meta = {"v1_sha256": _sha256(args.v1), "question_sha256": _sha256(args.questions),
            "model": MODEL, "model_revision": REVISION, "model_sha256": MODEL_SHA256,
            "server": SERVER, "corpus_identity": old["corpus_identity"]}
    rows = {}
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint.exists():
        lines = args.checkpoint.read_text().splitlines()
        if json.loads(lines[0]) != meta:
            raise ValueError("checkpoint provenance mismatch")
        for line in lines[1:]:
            record = json.loads(line)
            qid = record.pop("qid")
            if qid not in ids or qid in rows:
                raise ValueError("invalid checkpoint query")
            rows[qid] = record
    else:
        args.checkpoint.write_text(json.dumps(meta) + "\n")
    for i, qid in enumerate(selected, 1):
        ref = old["per_query"][qid]
        base = ref["rankings"]["rrf_frozen"]
        graph, control = ref["graph_extra"], ref["control_extra"]
        pool = list(dict.fromkeys(base + graph + control))
        if len(pool) != ref["union_scored_count"] or any(d not in by_id for d in pool):
            raise ValueError("frozen candidate mismatch")
        if qid in rows:
            if list(rows[qid]["scores"]) != pool:
                raise ValueError("checkpoint candidate mismatch")
            continue
        start = time.perf_counter()
        values, prompt_tokens = scores(args.endpoint, queries[qid],
                                       [best_passage(queries[qid], by_id[d], idf) for d in pool])
        by_score = dict(zip(pool, values))
        row = {"scores": by_score, "rankings": {
            "rrf_frozen": base,
            "rrf_rerank": rerank(base, by_score),
            "rrf_control_expand_rerank": rerank(base + control, by_score),
            "rrf_graph_expand_rerank": rerank(base + graph, by_score),
        }, "prompt_tokens": prompt_tokens, "seconds": time.perf_counter() - start}
        rows[qid] = row
        with args.checkpoint.open("a") as f:
            f.write(json.dumps({"qid": qid, **row}) + "\n")
        print(f"{i}/{len(selected)} {qid}: {len(pool)} pairs, {prompt_tokens} tokens, {row['seconds']:.1f}s", flush=True)

    # Labels enter after all candidate scoring for the declared scope.
    dataset = load_core_confluence_set(questions_path=args.questions, corpus_doc_ids=set(by_id))
    if list(dataset.question_ids) != ids:
        raise ValueError("official question IDs mismatch")
    names = list(rows[selected[0]]["rankings"])
    result_rows = {}
    for qid in selected:
        row, gold = rows[qid], dataset.qrels[qid]
        row["gold_count"] = len(gold)
        row["metrics"] = {name: metrics(rank, gold) for name, rank in row["rankings"].items()}
        if row["metrics"]["rrf_frozen"] != old["per_query"][qid]["metrics"]["rrf_frozen"]:
            raise ValueError("baseline replay mismatch")
        result_rows[qid] = row

    summary = {}
    for scope, subset in (("all", selected),
                          ("single", [q for q in selected if rows[q]["gold_count"] == 1]),
                          ("multi", [q for q in selected if rows[q]["gold_count"] > 1])):
        if not subset:
            continue
        summary[scope] = {"n": len(subset)}
        for backend in ("minilm", "qwen"):
            summary[scope][backend] = {name: {
                m: statistics.mean((old["per_query"] if backend == "minilm" else rows)[q]["metrics"][name][m] for q in subset)
                for m in rows[subset[0]]["metrics"][name]} for name in names}
    result = {**meta, "status": "pilot_complete" if args.pilot else "complete",
              "scope": "offline frozen candidate replay", "n": len(selected), "total": len(ids),
              "selection": "every eighth query in frozen order" if args.pilot else "all frozen queries",
              "candidate_pairs": sum(len(rows[q]["scores"]) for q in selected),
              "prompt_tokens": sum(rows[q]["prompt_tokens"] for q in selected),
              "shared_rerank_seconds": sum(rows[q]["seconds"] for q in selected),
              "summary": summary, "per_query": result_rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
