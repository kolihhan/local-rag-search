"""Contract tests for the label-free ablation seam."""
import importlib
from pathlib import Path

import pytest

from local_rag.documents import Document


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "evaluation"))
    return importlib.import_module("probe_qwen_v3")


def test_single_passage_replays_original_and_respects_cap(probe):
    doc = Document("a", "Title", ("noise " * 160 + "answer " * 120 + "other " * 120), "", "confluence")
    selected = probe.top_passages("answer", doc, {"answer": 2}, 3)
    assert len(selected) == 3
    assert selected[0] == probe.best_passage("answer", doc, {"answer": 2})
    assert len(set(selected)) == 3
    assert probe.top_passages("answer", doc, {"answer": 2}, 1) == selected[:1]


def test_multi_uses_max_and_never_changes_candidate_set(probe):
    arms = probe.rank_arms(["a", "b"], {"a": [0.6, 0.7], "b": [0.5, 0.9]}, "core")
    assert arms == {"rrf_frozen": ["a", "b"], "qwen_single": ["a", "b"], "qwen_multi_max": ["b", "a"]}


def test_top1_preservation_is_metadata_only(probe):
    arms = probe.rank_arms(["a", "b", "c"], {"a": [0.1], "b": [0.9], "c": [0.8]}, "metadata")
    assert arms["qwen_single"] == ["b", "c", "a"]
    assert arms["keep_top1"] == ["a", "b", "c"]
    assert "qwen_multi_max" not in arms


def test_rejects_missing_or_nonfinite_scores(probe):
    with pytest.raises(ValueError):
        probe.rank_arms(["a", "b"], {"a": [0.1]}, "core")
    with pytest.raises(ValueError):
        probe.rank_arms(["a"], {"a": [float("nan")]}, "core")
