"""
Evaluation metrics for RLM benchmarks.

Provides scoring functions for comparing model predictions against ground-truth
answers, as well as aggregation utilities for summarizing results across runs.
"""

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Union


def exact_match(predicted: str, ground_truth: str) -> bool:
    """
    Case-insensitive exact match after stripping whitespace.

    Args:
        predicted: Model's predicted answer.
        ground_truth: Expected correct answer.

    Returns:
        True if the normalized strings are identical.
    """
    return predicted.strip().lower() == ground_truth.strip().lower()


def contains_match(predicted: str, ground_truth: str) -> bool:
    """
    Check whether the ground truth appears within the prediction.

    Performs case-insensitive substring matching after normalizing whitespace.

    Args:
        predicted: Model's predicted answer.
        ground_truth: Expected correct answer (or key substring).

    Returns:
        True if ground_truth is found inside predicted.
    """
    pred_norm = " ".join(predicted.lower().split())
    gt_norm = " ".join(ground_truth.lower().split())
    return gt_norm in pred_norm


def _tokenize(text: str) -> List[str]:
    """Split text into lowercase alphanumeric tokens."""
    return re.findall(r"\w+", text.lower())


def f1_score(predicted: str, ground_truth: str) -> float:
    """
    Compute token-level F1 score between prediction and ground truth.

    Tokenizes both strings into lowercase words and computes precision,
    recall, and their harmonic mean.

    Args:
        predicted: Model's predicted answer.
        ground_truth: Expected correct answer.

    Returns:
        F1 score in [0.0, 1.0].
    """
    pred_tokens = _tokenize(predicted)
    gt_tokens = _tokenize(ground_truth)

    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    gt_counts = Counter(gt_tokens)

    # Number of common tokens (with multiplicity)
    common = sum((pred_counts & gt_counts).values())

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(gt_tokens)

    return 2 * precision * recall / (precision + recall)


def list_recall(predicted: str, ground_truth_items: List[str]) -> float:
    """
    Compute what fraction of ground-truth items appear in the prediction.

    Uses case-insensitive substring matching for each item. This is useful
    for summarization tasks where the model should mention all key points.

    Args:
        predicted: Model's predicted answer.
        ground_truth_items: List of expected items/key points.

    Returns:
        Recall in [0.0, 1.0] (fraction of items found).
    """
    if not ground_truth_items:
        return 1.0

    pred_lower = predicted.lower()
    found = 0
    for item in ground_truth_items:
        # Check if the core content of the item appears in the prediction.
        # We extract significant tokens and check if most of them appear.
        item_tokens = _tokenize(item)
        if not item_tokens:
            found += 1
            continue

        # Count how many of the item's significant tokens appear in prediction
        pred_tokens_set = set(_tokenize(predicted))
        # Use a threshold: if >= 60% of item tokens are present, count as found
        matches = sum(1 for t in item_tokens if t in pred_tokens_set)
        if matches / len(item_tokens) >= 0.6:
            found += 1

    return found / len(ground_truth_items)


def token_efficiency(tokens_used: int, correct: bool) -> float:
    """
    Compute a token-efficiency score.

    Returns tokens per correct answer. For incorrect answers, returns
    infinity (float('inf')) to indicate wasted tokens.

    Args:
        tokens_used: Total tokens consumed by the method.
        correct: Whether the answer was judged correct.

    Returns:
        Tokens per correct answer, or inf if incorrect.
    """
    if not correct:
        return float("inf")
    if tokens_used <= 0:
        return 0.0
    return float(tokens_used)


def compute_all_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute aggregate statistics across a list of benchmark results.

    Each result dict is expected to have at least:
        - method (str): Method name
        - answer (str): Model answer
        - ground_truth (str or list): Expected answer
        - correct (bool or None): Whether the answer was correct
        - tokens (int): Total tokens used
        - time (float): Wall-clock seconds

    This function groups results by method and computes per-method and
    overall statistics.

    Args:
        results: List of individual result dicts from benchmark runs.

    Returns:
        Dict with structure:
        {
            "per_method": {
                "<method_name>": {
                    "accuracy": float,
                    "avg_tokens": float,
                    "avg_time": float,
                    "avg_f1": float,
                    "total_runs": int,
                    "correct_runs": int,
                    "avg_token_efficiency": float,
                },
                ...
            },
            "overall": {
                "total_runs": int,
                "num_methods": int,
            }
        }
    """
    # Group by method
    by_method: Dict[str, List[Dict]] = {}
    for r in results:
        method = r.get("method", "unknown")
        by_method.setdefault(method, []).append(r)

    per_method = {}
    for method, method_results in sorted(by_method.items()):
        total = len(method_results)
        correct_count = sum(1 for r in method_results if r.get("correct", False))

        all_tokens = [r.get("tokens", 0) for r in method_results]
        all_times = [r.get("time", 0.0) for r in method_results]

        # Compute F1 scores where we have string ground truths
        f1_scores = []
        for r in method_results:
            gt = r.get("ground_truth", "")
            answer = r.get("answer", "")
            if isinstance(gt, str) and gt:
                f1_scores.append(f1_score(answer, gt))
            elif isinstance(gt, list):
                f1_scores.append(list_recall(answer, gt))

        # Token efficiency: average tokens for correct answers
        efficiencies = []
        for r in method_results:
            eff = token_efficiency(r.get("tokens", 0), r.get("correct", False))
            if eff != float("inf"):
                efficiencies.append(eff)

        per_method[method] = {
            "accuracy": correct_count / total if total > 0 else 0.0,
            "avg_tokens": sum(all_tokens) / total if total > 0 else 0.0,
            "avg_time": sum(all_times) / total if total > 0 else 0.0,
            "avg_f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
            "total_runs": total,
            "correct_runs": correct_count,
            "avg_token_efficiency": (
                sum(efficiencies) / len(efficiencies) if efficiencies else float("inf")
            ),
            "median_tokens": sorted(all_tokens)[len(all_tokens) // 2] if all_tokens else 0,
            "median_time": sorted(all_times)[len(all_times) // 2] if all_times else 0.0,
        }

    return {
        "per_method": per_method,
        "overall": {
            "total_runs": len(results),
            "num_methods": len(by_method),
        },
    }
