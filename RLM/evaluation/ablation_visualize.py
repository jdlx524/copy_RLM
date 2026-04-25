"""
Visualization utilities for RLM ablation studies.

Provides both text-based tables (always available) and matplotlib plots
(optional dependency) for analyzing ablation results.
"""

import os
from typing import Any, Dict, List, Optional

from .ablation import AblationResult, _format_value


# ---------------------------------------------------------------------------
# Text tables (always available)
# ---------------------------------------------------------------------------

def print_ablation_table(result: AblationResult):
    """
    Print a formatted text table of ablation results.

    Shows: variable_value | accuracy | avg_tokens | avg_time | correct/total

    Args:
        result: AblationResult from a single ablation study.
    """
    name = result.config.name
    variable = result.config.variable

    print(f"\n{'=' * 72}")
    print(f"  ABLATION: {name}")
    print(f"  {result.config.description}")
    print(f"  Model: {result.model} | Total time: {result.total_time:.1f}s")
    print(f"{'=' * 72}")

    # Determine column width for variable values
    value_strs = [_format_value(p.variable_value) for p in result.points]
    max_val_len = max(len(s) for s in value_strs) if value_strs else 10
    val_col = max(max_val_len, len(variable))

    # Header
    header = (
        f"  {variable:<{val_col}}  {'Accuracy':>10}  {'Avg Tokens':>12}  "
        f"{'Avg Time':>10}  {'Avg F1':>8}  {'Correct':>10}"
    )
    print(f"\n{header}")
    print(f"  {'-' * (len(header) - 2)}")

    for point, val_str in zip(result.points, value_strs):
        acc_str = f"{point.accuracy:.1%}"
        tok_str = f"{point.avg_tokens:,.0f}"
        time_str = f"{point.avg_time:.2f}s"
        f1_str = f"{point.avg_f1:.3f}"
        correct_str = f"{point.correct_count}/{point.total_count}"

        print(
            f"  {val_str:<{val_col}}  {acc_str:>10}  {tok_str:>12}  "
            f"{time_str:>10}  {f1_str:>8}  {correct_str:>10}"
        )

    print()


def print_delta_table(results: Dict[str, AblationResult]):
    """
    Print a delta table showing each enhancement's impact.

    For ablations with two values (on/off studies), shows the delta
    between the first and second value. For multi-value ablations,
    shows best vs worst.

    Args:
        results: Dict mapping ablation name -> AblationResult.
    """
    print(f"\n{'=' * 78}")
    print(f"  ABLATION DELTA SUMMARY")
    print(f"{'=' * 78}")

    header = (
        f"  {'Ablation':<22}  {'Variable':<18}  "
        f"{'Acc Delta':>10}  {'Token Delta':>12}  {'Time Delta':>11}"
    )
    print(f"\n{header}")
    print(f"  {'-' * (len(header) - 2)}")

    for name, result in results.items():
        if len(result.points) < 2:
            continue

        points = result.points

        # For two-value ablations (True/False), compare them directly.
        # For multi-value, compare best accuracy vs worst accuracy.
        if len(points) == 2:
            p_a, p_b = points[0], points[1]
        else:
            sorted_by_acc = sorted(points, key=lambda p: p.accuracy)
            p_a = sorted_by_acc[-1]  # best
            p_b = sorted_by_acc[0]   # worst

        acc_delta = p_a.accuracy - p_b.accuracy
        tok_delta = p_a.avg_tokens - p_b.avg_tokens
        time_delta = p_a.avg_time - p_b.avg_time

        # Format with sign
        acc_str = f"{acc_delta:+.1%}"
        tok_str = f"{tok_delta:+,.0f}"
        time_str = f"{time_delta:+.2f}s"

        # Add context for what's being compared
        val_a = _format_value(p_a.variable_value)
        val_b = _format_value(p_b.variable_value)
        comparison = f"{val_a} vs {val_b}"
        if len(comparison) > 18:
            comparison = comparison[:15] + "..."

        print(
            f"  {name:<22}  {comparison:<18}  "
            f"{acc_str:>10}  {tok_str:>12}  {time_str:>11}"
        )

    print()


def print_all_ablation_tables(results: Dict[str, AblationResult]):
    """
    Print detailed tables for all ablation results, followed by a
    delta summary.

    Args:
        results: Dict mapping ablation name -> AblationResult.
    """
    for name, result in results.items():
        print_ablation_table(result)

    if len(results) > 1:
        print_delta_table(results)


# ---------------------------------------------------------------------------
# Matplotlib plots (optional)
# ---------------------------------------------------------------------------

def _check_matplotlib():
    """Check if matplotlib is available."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend for saving
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def plot_ablation(result: AblationResult, output_path: str):
    """
    Plot ablation results: accuracy (bars) and tokens (line) vs variable.

    Creates a dual-axis chart with accuracy on the left Y-axis (bar chart)
    and average tokens on the right Y-axis (line chart).

    Args:
        result: AblationResult from a single ablation study.
        output_path: File path for saving the plot (e.g., "depth_study.png").
    """
    plt = _check_matplotlib()
    if plt is None:
        print(f"  [WARN] matplotlib not available, skipping plot: {output_path}")
        return

    points = result.points
    if not points:
        return

    # X-axis labels
    x_labels = [_format_value(p.variable_value) for p in points]
    x_pos = list(range(len(points)))

    accuracies = [p.accuracy for p in points]
    tokens = [p.avg_tokens for p in points]
    times = [p.avg_time for p in points]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Accuracy bars
    bars = ax1.bar(
        x_pos, accuracies, color="#4C72B0", alpha=0.7,
        width=0.5, label="Accuracy",
    )
    ax1.set_xlabel(result.config.variable, fontsize=12)
    ax1.set_ylabel("Accuracy", color="#4C72B0", fontsize=12)
    ax1.set_ylim(0, 1.1)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels, rotation=30, ha="right")
    ax1.tick_params(axis="y", labelcolor="#4C72B0")

    # Add accuracy values on bars
    for bar, acc in zip(bars, accuracies):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f"{acc:.0%}", ha="center", va="bottom", fontsize=10,
            color="#4C72B0", fontweight="bold",
        )

    # Tokens line on secondary axis
    ax2 = ax1.twinx()
    ax2.plot(
        x_pos, tokens, color="#DD8452", marker="o", linewidth=2,
        markersize=8, label="Avg Tokens",
    )
    ax2.set_ylabel("Avg Tokens", color="#DD8452", fontsize=12)
    ax2.tick_params(axis="y", labelcolor="#DD8452")

    # Title
    title = f"Ablation: {result.config.name}"
    if result.model:
        title += f" ({result.model})"
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {output_path}")


def plot_ablation_time(result: AblationResult, output_path: str):
    """
    Plot ablation timing results: accuracy and wall-clock time vs variable.

    Useful for the serial_vs_async ablation where time is the key metric.

    Args:
        result: AblationResult from a single ablation study.
        output_path: File path for saving the plot.
    """
    plt = _check_matplotlib()
    if plt is None:
        print(f"  [WARN] matplotlib not available, skipping plot: {output_path}")
        return

    points = result.points
    if not points:
        return

    x_labels = [_format_value(p.variable_value) for p in points]
    x_pos = list(range(len(points)))

    accuracies = [p.accuracy for p in points]
    times = [p.avg_time for p in points]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Accuracy bars
    bars = ax1.bar(
        x_pos, accuracies, color="#4C72B0", alpha=0.7,
        width=0.5, label="Accuracy",
    )
    ax1.set_xlabel(result.config.variable, fontsize=12)
    ax1.set_ylabel("Accuracy", color="#4C72B0", fontsize=12)
    ax1.set_ylim(0, 1.1)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.tick_params(axis="y", labelcolor="#4C72B0")

    for bar, acc in zip(bars, accuracies):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f"{acc:.0%}", ha="center", va="bottom", fontsize=10,
            color="#4C72B0", fontweight="bold",
        )

    # Time line
    ax2 = ax1.twinx()
    ax2.plot(
        x_pos, times, color="#55A868", marker="s", linewidth=2,
        markersize=8, label="Avg Time (s)",
    )
    ax2.set_ylabel("Avg Time (s)", color="#55A868", fontsize=12)
    ax2.tick_params(axis="y", labelcolor="#55A868")

    title = f"Ablation: {result.config.name} (timing)"
    if result.model:
        title += f" ({result.model})"
    fig.suptitle(title, fontsize=14, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {output_path}")


def plot_all_ablations(
    results: Dict[str, AblationResult],
    output_dir: str,
):
    """
    Plot all ablation results, saving each as a separate PNG.

    Creates both token and timing plots for each ablation study.

    Args:
        results: Dict mapping ablation name -> AblationResult.
        output_dir: Directory to save plot files.
    """
    plt = _check_matplotlib()
    if plt is None:
        print("  [WARN] matplotlib not available, skipping all plots")
        return

    os.makedirs(output_dir, exist_ok=True)

    for name, result in results.items():
        # Standard accuracy + tokens plot
        token_path = os.path.join(output_dir, f"{name}_tokens.png")
        plot_ablation(result, token_path)

        # Timing plot (especially useful for serial_vs_async)
        time_path = os.path.join(output_dir, f"{name}_time.png")
        plot_ablation_time(result, time_path)

    # Summary comparison plot
    _plot_summary(results, output_dir)


def _plot_summary(
    results: Dict[str, AblationResult],
    output_dir: str,
):
    """
    Plot a summary comparison across all ablation studies.

    Shows the accuracy range (min to max) for each ablation, giving
    a quick visual of which design choices matter most.

    Args:
        results: Dict mapping ablation name -> AblationResult.
        output_dir: Directory to save the plot.
    """
    plt = _check_matplotlib()
    if plt is None:
        return

    names = []
    acc_mins = []
    acc_maxs = []
    acc_ranges = []

    for name, result in results.items():
        if not result.points:
            continue
        accs = [p.accuracy for p in result.points]
        names.append(name)
        acc_mins.append(min(accs))
        acc_maxs.append(max(accs))
        acc_ranges.append(max(accs) - min(accs))

    if not names:
        return

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.8)))

    y_pos = list(range(len(names)))

    # Draw range bars
    for i, (name, lo, hi) in enumerate(zip(names, acc_mins, acc_maxs)):
        ax.barh(
            i, hi - lo, left=lo, height=0.5,
            color="#4C72B0", alpha=0.7,
        )
        ax.plot(lo, i, "v", color="#C44E52", markersize=10)
        ax.plot(hi, i, "^", color="#55A868", markersize=10)

        # Annotate
        ax.text(
            hi + 0.02, i, f"{hi:.0%}",
            va="center", fontsize=10, color="#55A868",
        )
        ax.text(
            lo - 0.02, i, f"{lo:.0%}",
            va="center", ha="right", fontsize=10, color="#C44E52",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel("Accuracy Range", fontsize=12)
    ax.set_xlim(-0.05, 1.15)
    ax.set_title(
        "Ablation Impact Summary: Accuracy Range per Study",
        fontsize=13, fontweight="bold",
    )
    ax.invert_yaxis()

    fig.tight_layout()
    path = os.path.join(output_dir, "ablation_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Summary plot saved: {path}")
