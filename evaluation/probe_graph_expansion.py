"""Offline HydraDB-inspired probe. Uses saved frozen RRF rankings, not an end-to-end rerun.

Install optional experiment dependencies: numpy, onnxruntime, tokenizers.
Inputs: official v1.0.0 Confluence slices extracted separately, questions.jsonl,
and the pinned MS MARCO MiniLM-L6 quantized ONNX model and tokenizer.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.evaluate import load_core_confluence_set, load_enterprise_rag_txt_corpus, _sha256
from local_rag.dense import corpus_identity

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
TOKEN_RE = re.compile(r"[a-z0-9]+")
SEED_COUNT = 5
EXTRA_BUDGET = 10
MAX_DF = 20


def tokens(text):
    return TOKEN_RE.findall(text.casefold())


def trigrams(words):
    return zip(words, words[1:], words[2:])


class TitlePhraseGraph:
    """Document–phrase bipartite graph. Phrases must occur in a corpus title.

    Only rare shared phrases qualify as edges; no labels or question text are
    used in construction. This is a lexical graph proxy, NOT an extracted KG.
    """
    def __init__(self, documents):
        vocab = {p for d in documents for p in trigrams(tokens(d.title))}
        posts = defaultdict(set)
        for d in documents:
            words = tokens(d.title + "\n" + d.text)
            for p in set(trigrams(words)) & vocab:
                posts[p].add(d.doc_id)
        self.postings = {p: ids for p, ids in posts.items() if 2 <= len(ids) <= MAX_DF}
        self.by_doc = defaultdict(list)
        for phrase, ids in self.postings.items():
            for doc_id in ids:
                self.by_doc[doc_id].append(phrase)
        self.n = len(documents)

    def expand(self, ranking, limit=EXTRA_BUDGET):
        excluded = set(ranking)
        scores = Counter()
        for rank, seed in enumerate(ranking[:SEED_COUNT], 1):
            for phrase in self.by_doc.get(seed, ()):
                neighbors = self.postings[phrase]
                weight = math.log(self.n / len(neighbors)) / rank
                for doc_id in neighbors - excluded:
                    scores[doc_id] += weight
        return sorted(scores, key=lambda d: (-scores[d], d))[:limit]


def rank_extras(base, bm25, dense, limit):
    """Rank interleaving is a non-graph expansion control with the same budget."""
    found = set(base)
    output = []
    for index in range(max(len(bm25), len(dense))):
        for row in (bm25, dense):
            if index < len(row) and row[index] not in found:
                found.add(row[index])
                output.append(row[index])
                if len(output) == limit:
                    return output
    return output[:limit]


def best_passage(query, doc, idf):
    """Select a fixed overlapping passage by lexical term coverage, label-free."""
    words = doc.text.split()
    query_terms = set(tokens(query))
    passages = [words[i:i + 160] for i in range(0, max(1, len(words)), 120)]
    best = max(passages, key=lambda chunk: sum(idf.get(term, 0.) for term in query_terms & set(tokens(" ".join(chunk)))))
    return doc.title + "\n" + " ".join(best)


class MiniLMReranker:
    def __init__(self, model_dir):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.np = np
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_dir / "model_quint8_avx2.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()

    def scores(self, query, passages):
        out = []
        for start in range(0, len(passages), 16):
            encoded = self.tokenizer.encode_batch([(query, p) for p in passages[start:start + 16]])
            inputs = {key: self.np.array([getattr(e, attr) for e in encoded], dtype=self.np.int64)
                      for key, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                        ("token_type_ids", "type_ids"))}
            logits = self.session.run(None, inputs)[0].reshape(-1)
            out.extend(float(x) for x in logits)
        return out


def rerank(pool, scores):
    return sorted(pool, key=lambda d: -scores[d])[:20]


def metrics(ranking, gold):
    return {
        "recall_at_10": len(set(ranking[:10]) & gold) / len(gold),
        "recall_at_20": len(set(ranking[:20]) & gold) / len(gold),
        "mrr_at_20": next((1 / i for i, d in enumerate(ranking[:20], 1) if d in gold), 0.),
        "hit_at_10": int(bool(set(ranking[:10]) & gold)),
        "all_evidence_at_10": int(gold.issubset(ranking[:10])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", type=Path, action="append", required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, default=ROOT / "runs/enterprise-rag-qwen-core-v1/report.json")
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("Refusing to overwrite a frozen report")
    old = json.loads(args.baseline.read_text())
    if _sha256(args.questions) != old["provenance"]["core_questions_sha256"]:
        raise ValueError("questions hash mismatch")
    docs = load_enterprise_rag_txt_corpus(roots=args.slice)
    if corpus_identity(list(docs)) != old["provenance"]["corpus_identity"] or len(docs) != 5189:
        raise ValueError("corpus identity mismatch")
    doc_by_id = {d.doc_id: d for d in docs}
    ids = old["question_ids"]
    queries = {}
    for line in args.questions.read_text().splitlines():
        row = json.loads(line)
        if row["question_id"] in ids:
            queries[row["question_id"]] = row["question"]
    if set(queries) != set(ids) or len(ids) != 64:
        raise ValueError("question IDs mismatch")

    started = time.perf_counter()
    graph = TitlePhraseGraph(docs)
    df = Counter()
    for doc in docs:
        df.update(set(tokens(doc.title + "\n" + doc.text)))
    idf = {t: math.log((len(docs) + 1)/(n + 1)) for t, n in df.items()}
    index_s = time.perf_counter() - started
    print(f"Graph: {len(graph.postings)} phrase nodes, {len(graph.by_doc)} connected documents; {index_s:.2f}s", flush=True)

    model = MiniLMReranker(args.model_dir)
    rows = {}
    for i, qid in enumerate(ids, 1):
        base, bm25, dense = [old["arms"][name]["per_query"][qid]["ranking"] for name in ("rrf", "bm25", "dense")]
        if any(doc_id not in doc_by_id for doc_id in base + bm25 + dense):
            raise ValueError("saved ranking has unknown ID")
        start = time.perf_counter()
        graph_extra = graph.expand(base)
        graph_ms = (time.perf_counter() - start) * 1000
        control_extra = rank_extras(base, bm25, dense, EXTRA_BUDGET)
        budget = min(len(graph_extra), len(control_extra), EXTRA_BUDGET)
        graph_extra, control_extra = graph_extra[:budget], control_extra[:budget]
        pool = list(dict.fromkeys(base + graph_extra + control_extra))
        query = queries[qid]
        start = time.perf_counter()
        values = model.scores(query, [best_passage(query, doc_by_id[d], idf) for d in pool])
        rerank_union_ms = (time.perf_counter() - start) * 1000
        scores = dict(zip(pool, values))
        rows[qid] = {
            "rankings": {"rrf_frozen": base, "rrf_rerank": rerank(base, scores),
                         "rrf_control_expand_rerank": rerank(base + control_extra, scores),
                         "rrf_graph_expand_rerank": rerank(base + graph_extra, scores)},
            "graph_extra": graph_extra, "control_extra": control_extra,
            "graph_candidate_count": budget, "union_scored_count": len(pool),
            "graph_expansion_ms": graph_ms, "shared_rerank_union_ms": rerank_union_ms,
        }
        print(f"{i}/{len(ids)} {qid}: candidates={len(pool)}, expansion={budget}, scoring={rerank_union_ms:.0f}ms", flush=True)

    # Official labels only enter after every retrieval/reranking decision.
    dataset = load_core_confluence_set(questions_path=args.questions, corpus_doc_ids=set(doc_by_id))
    if list(dataset.question_ids) != ids:
        raise ValueError("official question IDs mismatch")
    names = list(rows[ids[0]]["rankings"])
    for qid, row in rows.items():
        gold = dataset.qrels[qid]
        row["gold_count"] = len(gold)
        row["metrics"] = {name: metrics(rank, gold) for name, rank in row["rankings"].items()}
        base_set = set(row["rankings"]["rrf_frozen"])
        row["graph_pool_recall"] = len((base_set | set(row["graph_extra"])) & gold) / len(gold)
        row["control_pool_recall"] = len((base_set | set(row["control_extra"])) & gold) / len(gold)

    summary = {}
    for scope, subset in (("all", ids), ("single", [q for q in ids if rows[q]["gold_count"] == 1]),
                          ("multi", [q for q in ids if rows[q]["gold_count"] > 1])):
        summary[scope] = {name: {m: statistics.mean(rows[q]["metrics"][name][m] for q in subset)
                                 for m in rows[ids[0]]["metrics"][name]} for name in names}
        summary[scope]["n"] = len(subset)
        summary[scope]["graph_pool_recall"] = statistics.mean(rows[q]["graph_pool_recall"] for q in subset)
        summary[scope]["control_pool_recall"] = statistics.mean(rows[q]["control_pool_recall"] for q in subset)
    for metric in ("recall_at_10", "mrr_at_20", "hit_at_10"):
        if abs(summary["all"]["rrf_frozen"][metric] - old["arms"]["rrf"][metric]) > 1e-9:
            raise ValueError("baseline replay mismatch")
    result = {"status": "complete", "scope": "offline replay; no fresh BM25 or dense retrieval",
              "baseline": str(args.baseline.relative_to(ROOT) if args.baseline.is_relative_to(ROOT) else args.baseline),
              "baseline_sha256": _sha256(args.baseline), "question_sha256": _sha256(args.questions),
              "corpus_identity": corpus_identity(list(docs)), "model": MODEL, "model_revision": MODEL_REVISION,
              "model_sha256": _sha256(args.model_dir / "model_quint8_avx2.onnx"),
              "tokenizer_sha256": _sha256(args.model_dir / "tokenizer.json"),
              "design": {"seed_count": SEED_COUNT, "extra_budget": EXTRA_BUDGET, "max_phrase_df": MAX_DF,
                         "graph": "rare shared corpus-title trigrams, one document-phrase-document hop",
                         "reranker_context": "title plus query-selected 160-word passage, stride 120, max 256 tokens"},
              "index": {"phrase_nodes": len(graph.postings), "connected_documents": len(graph.by_doc), "build_seconds": index_s},
              "summary": summary, "per_query": rows,
              "timing_note": "shared union scoring is not treatment-specific or end-to-end latency"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
