"""
Ablation study harness for RLM evaluation.

Provides structured ablation experiments for systematically measuring the
impact of individual RLM design choices:
- Depth-limited recursion
- Prompt indexing
- Fixed vs adaptive token budgets
- Serial vs async subcalls
- Iteration limits

Each ablation varies a single parameter while holding others constant,
producing comparable accuracy, cost, and timing measurements.
"""

import json
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .datasets import NeedleInHaystack, MultiHopQA, SummarizationTask, CodeRepoTask
from .metrics import compute_all_metrics
from .runner import BenchmarkRunner, _score_result, _config_label, _DATASET_REGISTRY


# ---------------------------------------------------------------------------
# Ablation configuration and result types
# ---------------------------------------------------------------------------

@dataclass
class AblationConfig:
    """Defines one ablation experiment."""
    name: str                       # e.g., "depth_study", "indexing_impact"
    description: str                # Human-readable explanation
    base_config: dict               # Base RLM config fields
    variable: str                   # What parameter is being varied
    values: list                    # Values to test for the variable
    datasets: list                  # Dataset configs: [{"name": ..., "configs": [...]}]
    num_trials: int = 1             # Repetitions per (value, dataset_config)
    use_enhanced: bool = False      # Whether to use EnhancedRLM


@dataclass
class AblationPoint:
    """Results for a single value of the ablated variable."""
    variable_value: Any
    results: List[Dict[str, Any]] = field(default_factory=list)
    accuracy: float = 0.0
    avg_tokens: float = 0.0
    avg_time: float = 0.0
    avg_f1: float = 0.0
    correct_count: int = 0
    total_count: int = 0


@dataclass
class AblationResult:
    """Full results for one ablation study."""
    config: AblationConfig
    points: List[AblationPoint] = field(default_factory=list)
    total_time: float = 0.0
    model: str = ""

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dict."""
        return {
            "name": self.config.name,
            "description": self.config.description,
            "variable": self.config.variable,
            "model": self.model,
            "total_time": round(self.total_time, 2),
            "points": [
                {
                    "variable_value": _serialize_value(p.variable_value),
                    "accuracy": round(p.accuracy, 4),
                    "avg_tokens": round(p.avg_tokens, 1),
                    "avg_time": round(p.avg_time, 3),
                    "avg_f1": round(p.avg_f1, 4),
                    "correct_count": p.correct_count,
                    "total_count": p.total_count,
                    "results": p.results,
                }
                for p in self.points
            ],
        }


def _serialize_value(value: Any) -> Any:
    """Make a value JSON-serializable."""
    if isinstance(value, dict):
        return value
    if isinstance(value, bool):
        return value
    return value


# ---------------------------------------------------------------------------
# AblationRunner
# ---------------------------------------------------------------------------

class AblationRunner:
    """
    Orchestrates ablation studies for RLM evaluation.

    Each ablation varies a single parameter (e.g., max_depth, enable_indexing)
    while holding all other settings constant, then runs the configured
    datasets and collects accuracy, token usage, and timing metrics.

    Usage::

        runner = AblationRunner("gpt-4o-mini", "openai")
        ablations = runner.get_predefined_ablations()
        result = runner.run_ablation(ablations[0])
        all_results = runner.run_all_ablations()
    """

    def __init__(
        self,
        model_name: str,
        backend: str,
        backend_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            model_name: Model identifier (e.g., "gpt-4o-mini").
            backend: LLM backend name (e.g., "openai").
            backend_kwargs: Extra kwargs passed to the backend constructor.
        """
        self.model_name = model_name
        self.backend = backend
        self.backend_kwargs = backend_kwargs or {}

    # ------------------------------------------------------------------ #
    # Running ablations
    # ------------------------------------------------------------------ #

    def run_ablation(self, ablation: AblationConfig) -> AblationResult:
        """
        Run a single ablation study.

        For each value of the ablated variable, creates an appropriate RLM
        configuration and runs it on all specified datasets, collecting
        accuracy, token, and timing metrics.

        Args:
            ablation: The ablation experiment specification.

        Returns:
            AblationResult with per-value measurements.
        """
        result = AblationResult(config=ablation, model=self.model_name)
        study_start = time.time()

        print(f"\n{'=' * 70}")
        print(f"  ABLATION: {ablation.name}")
        print(f"  {ablation.description}")
        print(f"  Variable: {ablation.variable}")
        print(f"  Values: {ablation.values}")
        print(f"{'=' * 70}")

        for value in ablation.values:
            point = self._run_ablation_point(ablation, value)
            result.points.append(point)

        result.total_time = time.time() - study_start
        return result

    def run_all_ablations(
        self,
        ablations: Optional[List[AblationConfig]] = None,
    ) -> Dict[str, AblationResult]:
        """
        Run all ablation studies.

        Args:
            ablations: List of ablation configs. If None, uses the
                predefined ablation suite.

        Returns:
            Dict mapping ablation name -> AblationResult.
        """
        if ablations is None:
            ablations = self.get_predefined_ablations()

        results = {}
        total_start = time.time()

        print(f"\n{'#' * 70}")
        print(f"  RLM ABLATION STUDY SUITE")
        print(f"  Model: {self.model_name} | Backend: {self.backend}")
        print(f"  Studies: {len(ablations)}")
        print(f"{'#' * 70}")

        for ablation in ablations:
            result = self.run_ablation(ablation)
            results[ablation.name] = result

        total_time = time.time() - total_start
        print(f"\n{'#' * 70}")
        print(f"  All ablations complete in {total_time:.1f}s")
        print(f"{'#' * 70}")

        return results

    def get_predefined_ablations(
        self,
        quick: bool = False,
    ) -> List[AblationConfig]:
        """
        Return the standard ablation suite from the proposal.

        The suite covers:
        a) Depth study: how recursion depth affects accuracy and cost
        b) Indexing impact: PromptIndexer on/off
        c) Budget strategy: fixed budgets vs unlimited
        d) Serial vs async: AsyncSubcallManager on/off
        e) Iteration limit: how many REPL iterations are needed

        Args:
            quick: If True, use smaller dataset configs for faster runs.

        Returns:
            List of AblationConfig for each predefined study.
        """
        ablations = []

        # ----------------------------------------------------------
        # a) Depth Study
        # ----------------------------------------------------------
        if quick:
            depth_datasets = [
                {
                    "name": "needle_in_haystack",
                    "configs": [
                        {"num_paragraphs": 10, "needle_position": 0.5,
                         "needle_type": "code"},
                    ],
                },
            ]
        else:
            depth_datasets = [
                {
                    "name": "needle_in_haystack",
                    "configs": [
                        {"num_paragraphs": 20, "needle_position": 0.5,
                         "needle_type": "code"},
                    ],
                },
                {
                    "name": "multi_hop_qa",
                    "configs": [
                        {"num_facts": 2, "num_hops": 2,
                         "num_filler_paragraphs": 10},
                    ],
                },
            ]

        ablations.append(AblationConfig(
            name="depth_study",
            description=(
                "How recursion depth affects accuracy and token cost. "
                "Deeper recursion allows the model to decompose problems "
                "but increases compute."
            ),
            base_config={
                "max_iterations": 15 if quick else 30,
                "verbose": False,
            },
            variable="max_depth",
            values=[1, 2, 3, 4],
            datasets=depth_datasets,
            use_enhanced=False,
        ))

        # ----------------------------------------------------------
        # b) Indexing Impact
        # ----------------------------------------------------------
        if quick:
            index_datasets = [
                {
                    "name": "needle_in_haystack",
                    "configs": [
                        {"num_paragraphs": 20, "needle_position": 0.5,
                         "needle_type": "code"},
                    ],
                },
            ]
        else:
            index_datasets = [
                {
                    "name": "needle_in_haystack",
                    "configs": [
                        {"num_paragraphs": 50, "needle_position": 0.5,
                         "needle_type": "code"},
                    ],
                },
                {
                    "name": "multi_hop_qa",
                    "configs": [
                        {"num_facts": 3, "num_hops": 3,
                         "num_filler_paragraphs": 30},
                    ],
                },
            ]

        ablations.append(AblationConfig(
            name="indexing_impact",
            description=(
                "Impact of TF-IDF prompt indexing on retrieval accuracy. "
                "Tests whether search_context() helps the model find "
                "relevant information in large contexts."
            ),
            base_config={
                "max_depth": 2,
                "max_iterations": 15 if quick else 30,
                "verbose": False,
            },
            variable="enable_indexing",
            values=[True, False],
            datasets=index_datasets,
            use_enhanced=True,
        ))

        # ----------------------------------------------------------
        # c) Budget Strategy
        # ----------------------------------------------------------
        if quick:
            budget_datasets = [
                {
                    "name": "needle_in_haystack",
                    "configs": [
                        {"num_paragraphs": 10, "needle_position": 0.5,
                         "needle_type": "code"},
                    ],
                },
            ]
        else:
            budget_datasets = [
                {
                    "name": "needle_in_haystack",
                    "configs": [
                        {"num_paragraphs": 20, "needle_position": 0.5,
                         "needle_type": "code"},
                    ],
                },
            ]

        ablations.append(AblationConfig(
            name="budget_strategy",
            description=(
                "Fixed token budgets vs unlimited. Tests whether capping "
                "tokens forces the model to be more efficient or degrades "
                "accuracy."
            ),
            base_config={
                "max_depth": 2,
                "max_iterations": 15 if quick else 30,
                "verbose": False,
            },
            variable="max_tokens",
            values=[
                {"max_tokens": None},
                {"max_tokens": 5000},
                {"max_tokens": 10000},
                {"max_tokens": 20000},
            ],
            datasets=budget_datasets,
            use_enhanced=False,
        ))

        # ----------------------------------------------------------
        # d) Serial vs Async
        # ----------------------------------------------------------
        if quick:
            async_datasets = [
                {
                    "name": "needle_in_haystack",
                    "configs": [
                        {"num_paragraphs": 10, "needle_position": 0.5,
                         "needle_type": "code"},
                    ],
                },
            ]
        else:
            async_datasets = [
                {
                    "name": "needle_in_haystack",
                    "configs": [
                        {"num_paragraphs": 20, "needle_position": 0.5,
                         "needle_type": "code"},
                    ],
                },
            ]

        ablations.append(AblationConfig(
            name="serial_vs_async",
            description=(
                "Serial vs async subcall execution. Tests whether "
                "AsyncSubcallManager reduces wall-clock time for "
                "parallel LLM/RLM queries."
            ),
            base_config={
                "max_depth": 2,
                "max_iterations": 15 if quick else 30,
                "verbose": False,
            },
            variable="enable_async",
            values=[True, False],
            datasets=async_datasets,
            use_enhanced=True,
        ))

        # ----------------------------------------------------------
        # e) Iteration Limit Study
        # ----------------------------------------------------------
        if quick:
            iter_datasets = [
                {
                    "name": "needle_in_haystack",
                    "configs": [
                        {"num_paragraphs": 10, "needle_position": 0.5,
                         "needle_type": "code"},
                    ],
                },
            ]
            iter_values = [5, 10, 15]
        else:
            iter_datasets = [
                {
                    "name": "needle_in_haystack",
                    "configs": [
                        {"num_paragraphs": 20, "needle_position": 0.5,
                         "needle_type": "code"},
                    ],
                },
                {
                    "name": "code_repo",
                    "configs": [
                        {"num_files": 5, "bug_type": "off_by_one"},
                    ],
                },
            ]
            iter_values = [5, 10, 15, 20, 30]

        ablations.append(AblationConfig(
            name="iteration_limit",
            description=(
                "How many REPL iterations the model needs to converge. "
                "Tests the trade-off between giving the model more steps "
                "vs. token/time cost."
            ),
            base_config={
                "max_depth": 2,
                "verbose": False,
            },
            variable="max_iterations",
            values=iter_values,
            datasets=iter_datasets,
            use_enhanced=False,
        ))

        return ablations

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _run_ablation_point(
        self,
        ablation: AblationConfig,
        value: Any,
    ) -> AblationPoint:
        """
        Run all datasets for a single value of the ablated variable.

        Constructs the appropriate RLM (or EnhancedRLM) and evaluates it
        on each dataset config.

        Args:
            ablation: The ablation specification.
            value: The current value of the variable being tested.

        Returns:
            AblationPoint with aggregated metrics.
        """
        value_label = _format_value(value)
        print(f"\n  --- {ablation.variable} = {value_label} ---")

        point = AblationPoint(variable_value=value)

        for ds_spec in ablation.datasets:
            ds_name = ds_spec["name"]
            ds_configs = ds_spec["configs"]

            if ds_name not in _DATASET_REGISTRY:
                print(f"    [WARN] Unknown dataset '{ds_name}', skipping")
                continue

            ds_info = _DATASET_REGISTRY[ds_name]
            ds_class = ds_info["class"]
            scorer_type = ds_info["scorer"]

            for ds_config in ds_configs:
                config_label = _config_label(ds_config)

                for trial in range(ablation.num_trials):
                    trial_label = (
                        f" trial {trial + 1}/{ablation.num_trials}"
                        if ablation.num_trials > 1 else ""
                    )
                    print(
                        f"    {ds_name} [{config_label}]{trial_label}...",
                        end="", flush=True,
                    )

                    record = self._run_single(
                        ablation, value, ds_class, ds_config,
                        ds_name, scorer_type, config_label, trial,
                    )
                    point.results.append(record)

                    status = "CORRECT" if record.get("correct") else "WRONG"
                    print(
                        f" {status} "
                        f"({record['time']:.1f}s, {record['tokens']} tokens)"
                    )

        # Aggregate point metrics
        if point.results:
            total = len(point.results)
            correct = sum(1 for r in point.results if r.get("correct", False))
            point.accuracy = correct / total if total > 0 else 0.0
            point.avg_tokens = (
                sum(r.get("tokens", 0) for r in point.results) / total
            )
            point.avg_time = (
                sum(r.get("time", 0.0) for r in point.results) / total
            )
            f1_vals = [r.get("f1", 0.0) for r in point.results if "f1" in r]
            point.avg_f1 = sum(f1_vals) / len(f1_vals) if f1_vals else 0.0
            point.correct_count = correct
            point.total_count = total

        return point

    def _run_single(
        self,
        ablation: AblationConfig,
        value: Any,
        ds_class: Any,
        ds_config: dict,
        ds_name: str,
        scorer_type: str,
        config_label: str,
        trial: int,
    ) -> Dict[str, Any]:
        """
        Run a single (value, dataset_config, trial) combination.

        Returns a result dict compatible with BenchmarkRunner output format.
        """
        # Generate the dataset
        try:
            generated = ds_class.generate(**ds_config)
        except Exception as e:
            return {
                "dataset": ds_name,
                "config": ds_config,
                "config_label": config_label,
                "method": f"ablation_{ablation.name}",
                "model": self.model_name,
                "trial": trial,
                "answer": f"ERROR generating dataset: {e}",
                "ground_truth": "",
                "tokens": 0,
                "time": 0.0,
                "calls": 0,
                "correct": False,
                "variable": ablation.variable,
                "variable_value": _serialize_value(value),
            }

        if len(generated) == 3:
            document, question, ground_truth = generated
        else:
            document, question = generated[0], generated[1]
            ground_truth = None

        # Build the runner function for this ablation point
        runner_fn = self._build_runner(ablation, value)

        try:
            start = time.time()
            run_result = runner_fn(document, question)
            elapsed = time.time() - start

            answer = run_result.get("answer", "")
            tokens = run_result.get("tokens", 0)
            run_time = run_result.get("time", elapsed)
            calls = run_result.get("calls", 0)

        except Exception as e:
            traceback.print_exc()
            return {
                "dataset": ds_name,
                "config": ds_config,
                "config_label": config_label,
                "method": f"ablation_{ablation.name}",
                "model": self.model_name,
                "trial": trial,
                "answer": f"ERROR: {e}",
                "ground_truth": ground_truth or "",
                "tokens": 0,
                "time": time.time() - start,
                "calls": 0,
                "correct": False,
                "variable": ablation.variable,
                "variable_value": _serialize_value(value),
            }

        # Score the result
        scores = _score_result(answer, ground_truth, scorer_type)

        return {
            "dataset": ds_name,
            "config": ds_config,
            "config_label": config_label,
            "method": f"ablation_{ablation.name}",
            "model": self.model_name,
            "trial": trial,
            "answer": answer[:500],
            "ground_truth": (
                ground_truth if isinstance(ground_truth, (str, list))
                else str(ground_truth)
            ),
            "tokens": tokens,
            "time": round(run_time, 4),
            "calls": calls,
            "doc_length": len(document),
            "variable": ablation.variable,
            "variable_value": _serialize_value(value),
            **scores,
        }

    def _build_runner(
        self,
        ablation: AblationConfig,
        value: Any,
    ) -> Callable:
        """
        Build a runner function for a specific ablation variable value.

        Constructs either a base RLM or EnhancedRLM depending on the
        ablation configuration, applying the variable override.

        Args:
            ablation: The ablation specification.
            value: The current value of the variable.

        Returns:
            Callable(document, question) -> result dict.
        """
        from rlm import RLM
        from rlm.core.types import RLMConfig

        # Start with the base config
        config_kwargs = dict(ablation.base_config)
        config_kwargs["backend"] = self.backend
        config_kwargs["model_name"] = self.model_name
        config_kwargs["backend_kwargs"] = self.backend_kwargs

        # Enhancement kwargs (for EnhancedRLM)
        enhancement_kwargs = {}

        # Apply the variable being tested
        variable = ablation.variable

        if variable == "max_depth":
            config_kwargs["max_depth"] = value

        elif variable == "max_iterations":
            config_kwargs["max_iterations"] = value

        elif variable == "max_tokens":
            # Value is a dict like {"max_tokens": 5000}
            if isinstance(value, dict):
                token_val = value.get("max_tokens")
                config_kwargs["max_tokens"] = token_val
            else:
                config_kwargs["max_tokens"] = value

        elif variable == "enable_indexing":
            enhancement_kwargs["enable_indexing"] = value

        elif variable == "enable_async":
            enhancement_kwargs["enable_async"] = value

        else:
            # Generic: try setting on config directly
            config_kwargs[variable] = value

        # Build the runner
        if ablation.use_enhanced:
            return self._make_enhanced_runner(config_kwargs, enhancement_kwargs)
        else:
            return self._make_rlm_runner(config_kwargs)

    def _make_rlm_runner(self, config_kwargs: dict) -> Callable:
        """Create a runner function for base RLM."""
        from rlm import RLM
        from rlm.core.types import RLMConfig

        def runner(document: str, question: str) -> dict:
            # Filter to only valid RLMConfig fields
            valid_fields = {
                f.name for f in RLMConfig.__dataclass_fields__.values()
            }
            filtered = {
                k: v for k, v in config_kwargs.items() if k in valid_fields
            }
            config = RLMConfig(**filtered)
            rlm = RLM(config=config)
            result = rlm.completion(document, question)
            return {
                "answer": result.response,
                "time": result.execution_time,
                "tokens": result.usage_summary.total_tokens,
                "calls": result.usage_summary.num_calls,
                "iterations": result.num_iterations,
            }

        return runner

    def _make_enhanced_runner(
        self,
        config_kwargs: dict,
        enhancement_kwargs: dict,
    ) -> Callable:
        """Create a runner function for EnhancedRLM."""
        from rlm.enhancements import EnhancedRLM
        from rlm.core.types import RLMConfig

        def runner(document: str, question: str) -> dict:
            valid_fields = {
                f.name for f in RLMConfig.__dataclass_fields__.values()
            }
            filtered = {
                k: v for k, v in config_kwargs.items() if k in valid_fields
            }
            config = RLMConfig(**filtered)

            # Default enhancement settings (all enabled) unless overridden
            enh = {
                "enable_indexing": True,
                "enable_budget": True,
                "enable_async": True,
                "enable_tracing": False,  # Skip tracing for ablations (overhead)
            }
            enh.update(enhancement_kwargs)

            rlm = EnhancedRLM(config=config, **enh)
            result = rlm.completion(document, question)
            return {
                "answer": result.response,
                "time": result.execution_time,
                "tokens": result.usage_summary.total_tokens,
                "calls": result.usage_summary.num_calls,
                "iterations": result.num_iterations,
            }

        return runner


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _format_value(value: Any) -> str:
    """Format an ablation variable value for display."""
    if isinstance(value, dict):
        parts = [f"{k}={v}" for k, v in value.items()]
        return "{" + ", ".join(parts) + "}"
    if isinstance(value, bool):
        return str(value)
    return str(value)


def save_ablation_results(
    results: Dict[str, AblationResult],
    path: str,
    model_name: str = "",
):
    """
    Save ablation results to a JSON file.

    Args:
        results: Dict mapping ablation name -> AblationResult.
        path: Output file path.
        model_name: Model name for metadata.
    """
    output = {
        "metadata": {
            "model": model_name,
            "num_ablations": len(results),
            "ablation_names": list(results.keys()),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "ablations": {
            name: result.to_dict() for name, result in results.items()
        },
    }
    with open(path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nAblation results saved to {path}")
