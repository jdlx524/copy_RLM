"""
Benchmark runner for RLM evaluation.

Orchestrates running multiple methods (RLM at various depths, baselines)
across multiple dataset configurations, collecting timing, token usage,
and accuracy metrics for each run.
"""

import json
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

from .datasets import NeedleInHaystack, MultiHopQA, SummarizationTask, CodeRepoTask
from .browsecomp import BrowseCompPlus
from .metrics import (
    exact_match,
    contains_match,
    f1_score,
    list_recall,
    compute_all_metrics,
)


# ---------------------------------------------------------------------------
# Dataset registry: maps dataset names to their generator class + defaults
# ---------------------------------------------------------------------------

_DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "needle_in_haystack": {
        "class": NeedleInHaystack,
        "default_configs": [
            {"num_paragraphs": 10, "needle_position": 0.5, "needle_type": "code"},
            {"num_paragraphs": 20, "needle_position": 0.5, "needle_type": "code"},
            {"num_paragraphs": 50, "needle_position": 0.5, "needle_type": "code"},
            {"num_paragraphs": 20, "needle_position": 0.1, "needle_type": "code"},
            {"num_paragraphs": 20, "needle_position": 0.9, "needle_type": "code"},
            {"num_paragraphs": 20, "needle_position": 0.5, "needle_type": "number"},
            {"num_paragraphs": 20, "needle_position": 0.5, "needle_type": "name"},
            {"num_paragraphs": 20, "needle_position": 0.5, "needle_type": "fact"},
        ],
        "scorer": "contains",
    },
    "multi_hop_qa": {
        "class": MultiHopQA,
        "default_configs": [
            {"num_facts": 2, "num_hops": 2, "num_filler_paragraphs": 10},
            {"num_facts": 2, "num_hops": 2, "num_filler_paragraphs": 20},
            {"num_facts": 3, "num_hops": 3, "num_filler_paragraphs": 15},
            {"num_facts": 3, "num_hops": 3, "num_filler_paragraphs": 30},
        ],
        "scorer": "contains",
    },
    "summarization": {
        "class": SummarizationTask,
        "default_configs": [
            {"num_key_points": 3, "filler_ratio": 2.0},
            {"num_key_points": 5, "filler_ratio": 3.0},
            {"num_key_points": 7, "filler_ratio": 4.0},
        ],
        "scorer": "list_recall",
    },
    "code_repo": {
        "class": CodeRepoTask,
        "default_configs": [
            {"num_files": 5, "bug_type": "off_by_one"},
            {"num_files": 5, "bug_type": "null_reference"},
            {"num_files": 5, "bug_type": "race_condition"},
            {"num_files": 5, "bug_type": "type_mismatch"},
            {"num_files": 8, "bug_type": "off_by_one"},
        ],
        "scorer": "contains",
    },
    "browsecomp_plus": {
        "class": BrowseCompPlus,
        "default_configs": [
            {"difficulty": "easy", "topic": "science", "seed": 42, "template_index": 0},
            {"difficulty": "easy", "topic": "history", "seed": 43, "template_index": 1},
            {"difficulty": "medium", "topic": "mixed", "seed": 44, "template_index": 2},
            {"difficulty": "medium", "topic": "technology", "seed": 45, "template_index": 3},
            {"difficulty": "medium", "topic": "science", "seed": 46, "template_index": 4},
            {"difficulty": "hard", "topic": "mixed", "seed": 47, "template_index": 5},
            {"difficulty": "hard", "topic": "mixed", "seed": 48, "template_index": 6},
            {"difficulty": "hard", "topic": "mixed", "seed": 49, "template_index": 7},
        ],
        "scorer": "contains",
    },
}


def _score_result(
    answer: str,
    ground_truth: Any,
    scorer_type: str,
) -> Dict[str, Any]:
    """
    Score a single answer against the ground truth.

    Returns a dict with 'correct' (bool) and individual metric values.
    """
    scores: Dict[str, Any] = {}

    if scorer_type == "list_recall" and isinstance(ground_truth, list):
        recall = list_recall(answer, ground_truth)
        scores["list_recall"] = round(recall, 4)
        scores["correct"] = recall >= 0.6  # Threshold: found >=60% of items
        # Also compute a loose F1 against the concatenated ground truth
        gt_str = " ".join(ground_truth)
        scores["f1"] = round(f1_score(answer, gt_str), 4)
    elif isinstance(ground_truth, str):
        scores["exact_match"] = exact_match(answer, ground_truth)
        scores["contains_match"] = contains_match(answer, ground_truth)
        scores["f1"] = round(f1_score(answer, ground_truth), 4)
        if scorer_type == "exact":
            scores["correct"] = scores["exact_match"]
        else:  # "contains" or default
            scores["correct"] = scores["contains_match"]
    else:
        scores["correct"] = False

    return scores


def _preview_text(value: Any, limit: int = 200) -> str:
    """Create a compact one-line preview for console diagnostics."""
    if isinstance(value, list):
        text = "; ".join(str(v) for v in value)
    else:
        text = str(value)
    text = " ".join(text.split())
    if len(text) > limit:
        return text[:limit] + "..."
    return text


def _print_debug_summary(debug: Dict[str, Any]):
    """Print compact per-iteration diagnostics for a failed run."""
    if not debug:
        return

    trace_path = debug.get("trace_path")
    if trace_path:
        print(f"      trace:     {trace_path}")

    iterations = debug.get("iterations", [])
    if not iterations:
        return

    print(f"      debug:     {len(iterations)} iterations")
    for iteration in iterations:
        iter_idx = iteration.get("iteration", "?")
        response_preview = _preview_text(iteration.get("response_preview", ""), limit=240)
        final_answer = iteration.get("final_answer")
        print(
            f"        iter {iter_idx}: "
            f"{iteration.get('num_code_blocks', 0)} code blocks"
            + (f", final={_preview_text(final_answer, 80)}" if final_answer else "")
        )
        if response_preview:
            print(f"          response: {response_preview}")

        for code_block in iteration.get("code_blocks", []):
            code_preview = _preview_text(code_block.get("code", ""), limit=140)
            print(
                f"          code[{code_block.get('index', '?')}]: "
                f"error={code_block.get('error', False)}, "
                f"rlm_calls={code_block.get('rlm_calls', 0)} | {code_preview}"
            )
            stdout = _preview_text(code_block.get("stdout", ""), limit=160)
            stderr = _preview_text(code_block.get("stderr", ""), limit=160)
            if stdout:
                print(f"            stdout: {stdout}")
            if stderr:
                print(f"            stderr: {stderr}")


def _classify_status(answer: str, scores: Dict[str, Any]) -> str:
    """Classify a run outcome for console display."""
    answer_upper = str(answer).upper()
    if "TIMEOUT" in answer_upper or "TIMED OUT" in answer_upper:
        return "TIMEOUT"
    if answer_upper.startswith("ERROR:") or answer_upper.startswith("CRITICAL ERROR:"):
        return "FAILED"
    return "CORRECT" if scores.get("correct") else "WRONG"


class BenchmarkRunner:
    """
    Central orchestrator for running RLM benchmarks.

    Supports registering multiple methods, running them on configured
    datasets, and collecting / saving results.

    Usage::

        runner = BenchmarkRunner(model_name="gpt-4o-mini", backend="openai")

        # Register methods
        runner.add_method("RLM-depth1", my_rlm_depth1_fn)
        runner.add_method("Vanilla", my_vanilla_fn)

        # Run specific benchmark
        results = runner.run_benchmark("needle_in_haystack")

        # Run all benchmarks
        all_results = runner.run_all()

        runner.save_results("results.json")
        runner.print_summary()
    """

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        backend: str = "openai",
        backend_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            model_name: Model identifier for display/logging.
            backend: LLM backend name.
            backend_kwargs: Extra kwargs passed to the backend constructor.
        """
        self.model_name = model_name
        self.backend = backend
        self.backend_kwargs = backend_kwargs or {}

        # Registered methods: name -> runner_fn
        # runner_fn(document, question) -> dict with at least "answer", "tokens", "time"
        self._methods: Dict[str, Callable] = {}

        # Collected results across all runs
        self._results: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ #
    # Method registration
    # ------------------------------------------------------------------ #

    def add_method(self, name: str, runner_fn: Callable) -> "BenchmarkRunner":
        """
        Register a method for benchmarking.

        The runner_fn should accept (document: str, question: str) and return
        a dict with at least:
            - answer (str)
            - tokens (int)
            - time (float)
        Optionally: calls (int), method (str).

        Args:
            name: Display name for this method.
            runner_fn: Callable that runs the method on a (document, question) pair.

        Returns:
            self (for chaining).
        """
        self._methods[name] = runner_fn
        return self

    # ------------------------------------------------------------------ #
    # Running benchmarks
    # ------------------------------------------------------------------ #

    def run_benchmark(
        self,
        dataset_name: str,
        configs: Optional[List[Dict[str, Any]]] = None,
        num_trials: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        Run all registered methods on a single dataset.

        Args:
            dataset_name: Name of the dataset (key in the dataset registry).
            configs: List of generation configs. Each config is passed as
                kwargs to the dataset's generate() method. If None, uses
                the dataset's default configs.
            num_trials: Number of times to repeat each (method, config) pair.

        Returns:
            List of result dicts, one per (method, config, trial).
        """
        if dataset_name not in _DATASET_REGISTRY:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. "
                f"Available: {list(_DATASET_REGISTRY.keys())}"
            )

        ds_info = _DATASET_REGISTRY[dataset_name]
        ds_class = ds_info["class"]
        scorer_type = ds_info["scorer"]

        if configs is None:
            configs = ds_info["default_configs"]

        if not self._methods:
            raise RuntimeError("No methods registered. Call add_method() first.")

        results = []

        for config_idx, config in enumerate(configs):
            # Generate the dataset instance
            try:
                generated = ds_class.generate(**config)
            except Exception as e:
                print(f"  [ERROR] Failed to generate {dataset_name} config {config}: {e}")
                continue

            # Unpack: handle both 2-tuple and 3-tuple returns
            if len(generated) == 3:
                document, question, ground_truth = generated
            else:
                document, question = generated[0], generated[1]
                ground_truth = None

            doc_length = len(document)
            config_label = _config_label(config)

            print(f"\n  Config {config_idx + 1}/{len(configs)}: {config_label} "
                  f"(doc length: {doc_length:,} chars)")

            for method_name, runner_fn in self._methods.items():
                for trial in range(num_trials):
                    trial_label = f" trial {trial + 1}/{num_trials}" if num_trials > 1 else ""
                    print(f"    Running {method_name}{trial_label}...", end="", flush=True)
                    result = {}

                    try:
                        start = time.time()
                        result = runner_fn(document, question)
                        elapsed = time.time() - start

                        answer = result.get("answer", "")
                        tokens = result.get("tokens", 0)
                        run_time = result.get("time", elapsed)
                        calls = result.get("calls", 0)

                    except Exception as e:
                        answer = f"ERROR: {str(e)}"
                        tokens = 0
                        run_time = time.time() - start
                        calls = 0
                        print(f" ERROR: {e}")
                        traceback.print_exc()

                    # Score the result
                    scores = _score_result(answer, ground_truth, scorer_type)

                    record = {
                        "dataset": dataset_name,
                        "config": config,
                        "config_label": config_label,
                        "method": method_name,
                        "model": self.model_name,
                        "trial": trial,
                        "answer": answer[:500],  # truncate for storage
                        "ground_truth": ground_truth if isinstance(ground_truth, str)
                            else (ground_truth if isinstance(ground_truth, list) else str(ground_truth)),
                        "tokens": tokens,
                        "time": round(run_time, 4),
                        "calls": calls,
                        "doc_length": doc_length,
                        **scores,
                    }
                    results.append(record)
                    self._results.append(record)

                    status = _classify_status(answer, scores)
                    print(f" {status} ({run_time:.1f}s, {tokens} tokens)")
                    if status != "CORRECT":
                        print(f"      predicted: {_preview_text(answer)}")
                        print(f"      expected:  {_preview_text(ground_truth)}")
                        metric_bits = [
                            f"{k}={v}"
                            for k, v in scores.items()
                            if k != "correct"
                        ]
                        if metric_bits:
                            print(f"      metrics:   {', '.join(metric_bits)}")
                        debug = result.get("debug") if isinstance(result, dict) else None
                        if debug:
                            _print_debug_summary(debug)

        return results

    def run_all(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Run all registered methods on all registered datasets with default configs.

        Returns:
            Dict mapping dataset_name -> list of result dicts.
        """
        all_results = {}
        for dataset_name in _DATASET_REGISTRY:
            print(f"\n{'=' * 60}")
            print(f"  Dataset: {dataset_name}")
            print(f"{'=' * 60}")
            results = self.run_benchmark(dataset_name)
            all_results[dataset_name] = results
        return all_results

    # ------------------------------------------------------------------ #
    # Results management
    # ------------------------------------------------------------------ #

    def get_results(self) -> List[Dict[str, Any]]:
        """Return all collected results."""
        return list(self._results)

    def clear_results(self):
        """Clear all collected results."""
        self._results.clear()

    def save_results(self, path: str):
        """
        Save all results to a JSON file.

        Args:
            path: Output file path (should end in .json).
        """
        output = {
            "metadata": {
                "model": self.model_name,
                "backend": self.backend,
                "num_methods": len(self._methods),
                "methods": list(self._methods.keys()),
                "total_runs": len(self._results),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "results": self._results,
            "summary": compute_all_metrics(self._results),
        }
        with open(path, "w") as f:
            json.dump(output, f, indent=2, default=str)
        print(f"\nResults saved to {path}")

    def print_summary(self):
        """Print a formatted comparison table of results."""
        if not self._results:
            print("No results to summarize.")
            return

        metrics = compute_all_metrics(self._results)
        per_method = metrics["per_method"]

        # Print overall summary
        print(f"\n{'=' * 80}")
        print(f"  BENCHMARK SUMMARY ({self.model_name})")
        print(f"  Total runs: {metrics['overall']['total_runs']} | "
              f"Methods: {metrics['overall']['num_methods']}")
        print(f"{'=' * 80}")

        # Table header
        header = (
            f"{'Method':<25} {'Accuracy':>10} {'Avg F1':>10} "
            f"{'Avg Tokens':>12} {'Avg Time':>10} {'Runs':>6}"
        )
        print(f"\n{header}")
        print("-" * len(header))

        for method, stats in per_method.items():
            acc_str = f"{stats['accuracy']:.1%}"
            f1_str = f"{stats['avg_f1']:.3f}"
            tok_str = f"{stats['avg_tokens']:,.0f}"
            time_str = f"{stats['avg_time']:.2f}s"
            runs_str = f"{stats['total_runs']}"
            print(
                f"{method:<25} {acc_str:>10} {f1_str:>10} "
                f"{tok_str:>12} {time_str:>10} {runs_str:>6}"
            )

        print()

        # Per-dataset breakdown
        datasets = set(r["dataset"] for r in self._results)
        for ds in sorted(datasets):
            ds_results = [r for r in self._results if r["dataset"] == ds]
            ds_metrics = compute_all_metrics(ds_results)

            print(f"\n  --- {ds} ---")
            for method, stats in ds_metrics["per_method"].items():
                print(
                    f"    {method:<22} "
                    f"acc={stats['accuracy']:.1%}  "
                    f"f1={stats['avg_f1']:.3f}  "
                    f"tokens={stats['avg_tokens']:,.0f}  "
                    f"time={stats['avg_time']:.2f}s  "
                    f"({stats['correct_runs']}/{stats['total_runs']})"
                )


def _config_label(config: Dict[str, Any]) -> str:
    """Create a short human-readable label from a config dict."""
    parts = []
    for key, value in sorted(config.items()):
        short_key = key.replace("num_", "n_").replace("filler_", "f_")
        parts.append(f"{short_key}={value}")
    return ", ".join(parts)
