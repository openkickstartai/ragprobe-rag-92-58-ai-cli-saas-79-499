"""Tests for RAGProbe — retrieval quality regression detection engine."""
import json
import math
from pathlib import Path

from engine import (
    recall_at_k, precision_at_k, mrr, ndcg_at_k,
    evaluate_suite, compare_results,
)


def test_recall_at_k_basic():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = ["a", "c", "f"]
    assert recall_at_k(retrieved, relevant, 5) == 2 / 3
    assert recall_at_k(retrieved, relevant, 2) == 1 / 3
    assert recall_at_k(retrieved, relevant, 1) == 1 / 3
    assert recall_at_k(retrieved, [], 5) == 1.0


def test_precision_at_k_basic():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = ["a", "c"]
    assert precision_at_k(retrieved, relevant, 5) == 2 / 5
    assert precision_at_k(retrieved, relevant, 1) == 1.0
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert precision_at_k(retrieved, relevant, 0) == 0.0


def test_mrr_found_and_not_found():
    assert mrr(["a", "b", "c"], ["a"]) == 1.0
    assert mrr(["a", "b", "c"], ["b"]) == 0.5
    assert mrr(["a", "b", "c"], ["c"]) == 1 / 3
    assert mrr(["a", "b", "c"], ["z"]) == 0.0
    assert mrr(["a", "b", "c"], ["b", "c"]) == 0.5


def test_ndcg_perfect_ranking():
    assert ndcg_at_k(["a", "b"], ["a", "b"], 2) == 1.0
    score = ndcg_at_k(["a", "x", "b"], ["a", "b"], 3)
    assert 0.0 < score < 1.0  # imperfect order
    assert ndcg_at_k([], ["a"], 5) == 0.0
    assert ndcg_at_k(["x"], [], 5) == 1.0


def test_evaluate_suite_aggregation():
    cases = [
        {"query": "q1", "retrieved": ["a", "b", "c"], "relevant": ["a"]},
        {"query": "q2", "retrieved": ["d", "e", "f"], "relevant": ["e"]},
        {"query": "q3", "retrieved": ["g", "h", "i"], "relevant": ["g", "h"]},
    ]
    result = evaluate_suite(cases, k=3)
    assert result["n_queries"] == 3
    assert result["k"] == 3
    for m in ["recall", "precision", "mrr", "ndcg"]:
        assert 0.0 <= result["aggregate"][m] <= 1.0
    assert len(result["per_query"]) == 3
    assert result["per_query"][0]["query"] == "q1"


def test_compare_no_regression():
    base = {"aggregate": {"recall": 0.80, "precision": 0.60, "mrr": 0.90, "ndcg": 0.85}, "per_query": []}
    curr = {"aggregate": {"recall": 0.82, "precision": 0.62, "mrr": 0.91, "ndcg": 0.86}, "per_query": []}
    report = compare_results(curr, base)
    assert not report["regressions_detected"]
    for d in report["metrics"].values():
        assert not d["regressed"]
        assert d["delta"] >= 0


def test_compare_with_regression():
    base = {"aggregate": {"recall": 0.92, "precision": 0.80, "mrr": 0.95, "ndcg": 0.90}, "per_query": []}
    curr = {"aggregate": {"recall": 0.58, "precision": 0.40, "mrr": 0.60, "ndcg": 0.50}, "per_query": []}
    report = compare_results(curr, base)
    assert report["regressions_detected"]
    assert report["metrics"]["recall"]["regressed"]
    assert report["metrics"]["recall"]["pct_change"] < -30


def test_compare_within_threshold():
    base = {"aggregate": {"recall": 0.90, "precision": 0.70, "mrr": 0.85, "ndcg": 0.80}, "per_query": []}
    curr = {"aggregate": {"recall": 0.89, "precision": 0.69, "mrr": 0.84, "ndcg": 0.79}, "per_query": []}
    report = compare_results(curr, base, threshold=0.02)
    assert not report["regressions_detected"]  # delta is -0.01, within 0.02 threshold


def test_cli_init(tmp_path):
    """Test that init creates a valid YAML config."""
    import yaml
    from click.testing import CliRunner
    from ragprobe import cli
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        result = runner.invoke(cli, ["init", "-o", "test.yaml"])
        assert result.exit_code == 0
        cfg = yaml.safe_load(Path("test.yaml").read_text())
        assert "test_cases" in cfg
        assert len(cfg["test_cases"]) >= 3
