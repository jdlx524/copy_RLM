"""
Evaluation pipeline for benchmarking RLM against baselines.

Provides dataset generators, metrics, a benchmark runner, ablation harness,
and visualization utilities for systematic comparison across multiple tasks
and configurations.
"""

from .datasets import NeedleInHaystack, MultiHopQA, SummarizationTask, CodeRepoTask
from .browsecomp import BrowseCompPlus
from .metrics import (
    exact_match,
    contains_match,
    f1_score,
    list_recall,
    token_efficiency,
    compute_all_metrics,
)
from .runner import BenchmarkRunner
from .visualize import (
    plot_accuracy_vs_length,
    plot_token_efficiency,
    plot_method_comparison,
    plot_needle_heatmap,
    generate_report,
)
from .ablation import (
    AblationConfig,
    AblationPoint,
    AblationResult,
    AblationRunner,
    save_ablation_results,
)
from .ablation_visualize import (
    print_ablation_table,
    print_all_ablation_tables,
    print_delta_table,
    plot_ablation,
    plot_all_ablations,
)

__all__ = [
    # Datasets
    "NeedleInHaystack",
    "MultiHopQA",
    "SummarizationTask",
    "CodeRepoTask",
    "BrowseCompPlus",
    # Metrics
    "exact_match",
    "contains_match",
    "f1_score",
    "list_recall",
    "token_efficiency",
    "compute_all_metrics",
    # Runner
    "BenchmarkRunner",
    # Ablation
    "AblationConfig",
    "AblationPoint",
    "AblationResult",
    "AblationRunner",
    "save_ablation_results",
    "print_ablation_table",
    "print_all_ablation_tables",
    "print_delta_table",
    "plot_ablation",
    "plot_all_ablations",
    # Visualization
    "plot_accuracy_vs_length",
    "plot_token_efficiency",
    "plot_method_comparison",
    "plot_needle_heatmap",
    "generate_report",
]
