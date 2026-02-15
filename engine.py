"""RAGProbe engine — IR metrics computation and baseline comparison."""
import json
import math
import statistics
from pathlib import Path
from typing import Dict, List

import yaml


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Fraction of relevant docs found in top-k retrieved."""
    if not relevant:
        return 1.0
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Fraction of top-k retrieved docs that are relevant."""
    if k == 0:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / k


def mrr(retrieved: List[str], relevant: List[str]) -> float:
    """Mean Reciprocal Rank — 1/position of first relevant doc."""
    rel = set(relevant)
    for i, doc in enumerate(retrieved):
        if doc in rel:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k."""
    rel = set(relevant)
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(retrieved[:k]) if d in rel)
    ideal_n = min(len(relevant), k)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
    return dcg / ideal if ideal > 0 else 1.0


def evaluate_suite(test_cases: List[dict], k: int = 5) -> dict:
    """Run all metrics on a list of test cases."""
    per_query = []
    for tc in test_cases:
        r, rel = tc["retrieved"], tc["relevant"]
        per_query.append({
            "query": tc["query"],
            "recall": recall_at_k(r, rel, k),
            "precision": precision_at_k(r, rel, k),
            "mrr": mrr(r, rel),
            "ndcg": ndcg_at_k(r, rel, k),
        })
    metric_names = ["recall", "precision", "mrr", "ndcg"]
    agg = {
        m: round(statistics.mean([q[m] for q in per_query]), 4)
        for m in metric_names
    }
    return {"k": k, "n_queries": len(per_query), "aggregate": agg, "per_query": per_query}


def compare_results(current: dict, baseline: dict, threshold: float = 0.02) -> dict:
    """Compare current results against baseline, flag regressions."""
    diffs = {}
    for m in ["recall", "precision", "mrr", "ndcg"]:
        cur_val = current["aggregate"][m]
        base_val = baseline["aggregate"][m]
        delta = cur_val - base_val
        pct = (delta / base_val * 100) if base_val > 0 else 0.0
        diffs[m] = {
            "current": round(cur_val, 4),
            "baseline": round(base_val, 4),
            "delta": round(delta, 4),
            "pct_change": round(pct, 2),
            "regressed": delta < -threshold,
        }
    return {
        "regressions_detected": any(d["regressed"] for d in diffs.values()),
        "metrics": diffs,
    }


def load_config(path: str) -> dict:
    """Load YAML test suite config."""
    content = Path(path).read_text()
    cfg = yaml.safe_load(content)
    if not cfg or "test_cases" not in cfg:
        raise click.ClickException(f"Invalid config: {path} must contain 'test_cases'")
    return cfg
