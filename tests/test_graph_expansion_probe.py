from evaluation.probe_graph_expansion import TitlePhraseGraph, metrics, rank_extras, rerank
from local_rag.documents import Document


def doc(doc_id, title, text):
    return Document(doc_id, title, text, "", "confluence")


def test_graph_expands_shared_title_phrase_but_not_unrelated_document():
    graph = TitlePhraseGraph([
        doc("a", "alpha migration checklist", "see account recovery playbook"),
        doc("b", "account recovery playbook", "recovery steps"),
        doc("c", "billing configuration guide", "invoice procedures"),
    ])
    assert graph.expand(["a"]) == ["b"]
    assert graph.expand(["a", "b"]) == []


def test_control_expansion_deduplicates_and_respects_budget():
    assert rank_extras(["a", "b"], ["a", "c", "d"], ["b", "e", "c"], 2) == ["c", "e"]


def test_reranking_never_adds_out_of_pool_documents():
    assert rerank(["a", "b"], {"a": 0., "b": 1., "outside": 10.}) == ["b", "a"]


def test_metrics_measure_fraction_of_gold_not_just_a_hit():
    score = metrics(["a", "c"], {"a", "b"})
    assert score["recall_at_10"] == .5
    assert score["hit_at_10"] == 1
    assert score["all_evidence_at_10"] == 0
