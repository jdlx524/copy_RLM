"""
Visualization utilities for RLM benchmark results.

Generates plots comparing methods across accuracy, token usage, and
document lengths. Falls back to text-based tables when matplotlib
is not available.
"""

import os
import json
from collections import defaultdict
from typing import Any, Dict, List, Optional

# Try to import matplotlib; provide text fallbacks if unavailable.
try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend for file output
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_results(results: Any) -> List[Dict[str, Any]]:
    """Accept results as a list of dicts or a path to a JSON file."""
    if isinstance(results, str):
        with open(results) as f:
            data = json.load(f)
        # The runner saves results under a "results" key
        if isinstance(data, dict) and "results" in data:
            return data["results"]
        return data
    return results


def _group_by(records: List[Dict], key: str) -> Dict[str, List[Dict]]:
    """Group a list of dicts by a given key."""
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        groups[r.get(key, "unknown")].append(r)
    return dict(groups)


def _ensure_dir(path: str):
    """Create parent directory for *path* if it does not exist."""
    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Accuracy vs Document Length
# ---------------------------------------------------------------------------

def plot_accuracy_vs_length(
    results: Any,
    output_path: str = "accuracy_vs_length.png",
):
    """
    Plot accuracy as a function of document length for each method.

    Bins documents by length and computes the accuracy within each bin.

    Args:
        results: List of result dicts or path to a JSON results file.
        output_path: Where to save the plot image.
    """
    records = _load_results(results)
    if not records:
        print("No results to plot.")
        return

    by_method = _group_by(records, "method")

    if not HAS_MATPLOTLIB:
        _text_accuracy_vs_length(by_method)
        return

    _ensure_dir(output_path)
    fig, ax = plt.subplots(figsize=(10, 6))

    for method, runs in sorted(by_method.items()):
        # Sort by document length
        runs_sorted = sorted(runs, key=lambda r: r.get("doc_length", 0))

        # Bin into groups of roughly equal size
        bin_size = max(1, len(runs_sorted) // 8)
        lengths = []
        accuracies = []
        for i in range(0, len(runs_sorted), bin_size):
            chunk = runs_sorted[i : i + bin_size]
            avg_len = sum(r.get("doc_length", 0) for r in chunk) / len(chunk)
            acc = sum(1 for r in chunk if r.get("correct")) / len(chunk)
            lengths.append(avg_len)
            accuracies.append(acc)

        ax.plot(lengths, accuracies, marker="o", label=method, linewidth=2)

    ax.set_xlabel("Document Length (characters)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Accuracy vs Document Length", fontsize=14)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved accuracy vs length plot to {output_path}")


def _text_accuracy_vs_length(by_method: Dict[str, List[Dict]]):
    """Text fallback for accuracy vs length."""
    print("\n  Accuracy vs Document Length (text table)")
    print(f"  {'Method':<25} {'Short (<5K)':>12} {'Medium (5-20K)':>15} {'Long (>20K)':>12}")
    print("  " + "-" * 65)
    for method, runs in sorted(by_method.items()):
        buckets = {"short": [], "medium": [], "long": []}
        for r in runs:
            dl = r.get("doc_length", 0)
            if dl < 5000:
                buckets["short"].append(r)
            elif dl < 20000:
                buckets["medium"].append(r)
            else:
                buckets["long"].append(r)
        vals = []
        for bname in ("short", "medium", "long"):
            b = buckets[bname]
            if b:
                acc = sum(1 for r in b if r.get("correct")) / len(b)
                vals.append(f"{acc:.1%}")
            else:
                vals.append("n/a")
        print(f"  {method:<25} {vals[0]:>12} {vals[1]:>15} {vals[2]:>12}")


# ---------------------------------------------------------------------------
# 2. Token Efficiency
# ---------------------------------------------------------------------------

def plot_token_efficiency(
    results: Any,
    output_path: str = "token_efficiency.png",
):
    """
    Scatter plot of tokens used vs accuracy for each method.

    Each point represents one (method, dataset config) combination,
    averaged over trials.

    Args:
        results: List of result dicts or path to a JSON results file.
        output_path: Where to save the plot image.
    """
    records = _load_results(results)
    if not records:
        print("No results to plot.")
        return

    by_method = _group_by(records, "method")

    if not HAS_MATPLOTLIB:
        _text_token_efficiency(by_method)
        return

    _ensure_dir(output_path)
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = list(mcolors.TABLEAU_COLORS.values())
    for idx, (method, runs) in enumerate(sorted(by_method.items())):
        # Group by config_label within this method
        by_config = _group_by(runs, "config_label")
        tokens_list = []
        acc_list = []
        for config_label, config_runs in by_config.items():
            avg_tokens = sum(r.get("tokens", 0) for r in config_runs) / len(config_runs)
            acc = sum(1 for r in config_runs if r.get("correct")) / len(config_runs)
            tokens_list.append(avg_tokens)
            acc_list.append(acc)

        color = colors[idx % len(colors)]
        ax.scatter(tokens_list, acc_list, label=method, color=color, s=80, alpha=0.7)

    ax.set_xlabel("Average Tokens Used", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Token Efficiency: Tokens vs Accuracy", fontsize=14)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved token efficiency plot to {output_path}")


def _text_token_efficiency(by_method: Dict[str, List[Dict]]):
    """Text fallback for token efficiency."""
    print("\n  Token Efficiency (text table)")
    print(f"  {'Method':<25} {'Avg Tokens':>12} {'Accuracy':>10} {'Tokens/Correct':>15}")
    print("  " + "-" * 63)
    for method, runs in sorted(by_method.items()):
        avg_tok = sum(r.get("tokens", 0) for r in runs) / len(runs) if runs else 0
        acc = sum(1 for r in runs if r.get("correct")) / len(runs) if runs else 0
        correct = sum(1 for r in runs if r.get("correct"))
        tpc = avg_tok / correct if correct > 0 else float("inf")
        tpc_str = f"{tpc:,.0f}" if tpc != float("inf") else "inf"
        print(f"  {method:<25} {avg_tok:>12,.0f} {acc:>10.1%} {tpc_str:>15}")


# ---------------------------------------------------------------------------
# 3. Method Comparison (bar chart)
# ---------------------------------------------------------------------------

def plot_method_comparison(
    results: Any,
    output_path: str = "method_comparison.png",
):
    """
    Bar chart comparing methods on accuracy, average F1, and token usage.

    Args:
        results: List of result dicts or path to a JSON results file.
        output_path: Where to save the plot image.
    """
    records = _load_results(results)
    if not records:
        print("No results to plot.")
        return

    from .metrics import compute_all_metrics
    summary = compute_all_metrics(records)
    per_method = summary["per_method"]

    if not per_method:
        print("No per-method metrics to plot.")
        return

    if not HAS_MATPLOTLIB:
        _text_method_comparison(per_method)
        return

    _ensure_dir(output_path)
    methods = sorted(per_method.keys())
    accuracies = [per_method[m]["accuracy"] for m in methods]
    f1s = [per_method[m]["avg_f1"] for m in methods]

    x_pos = list(range(len(methods)))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(10, 6))

    bars1 = ax1.bar(
        [x - width / 2 for x in x_pos], accuracies,
        width, label="Accuracy", color="#4C72B0", alpha=0.85,
    )
    bars2 = ax1.bar(
        [x + width / 2 for x in x_pos], f1s,
        width, label="Avg F1", color="#DD8452", alpha=0.85,
    )

    ax1.set_ylabel("Score", fontsize=12)
    ax1.set_title("Method Comparison", fontsize=14)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(methods, rotation=30, ha="right", fontsize=10)
    ax1.set_ylim(0, 1.1)
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, axis="y", alpha=0.3)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(
            f"{height:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
        )
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(
            f"{height:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved method comparison plot to {output_path}")


def _text_method_comparison(per_method: Dict[str, Dict]):
    """Text fallback for method comparison."""
    print("\n  Method Comparison (text table)")
    print(f"  {'Method':<25} {'Accuracy':>10} {'Avg F1':>10} "
          f"{'Avg Tokens':>12} {'Avg Time':>10}")
    print("  " + "-" * 68)
    for method, stats in sorted(per_method.items()):
        print(
            f"  {method:<25} {stats['accuracy']:>10.1%} "
            f"{stats['avg_f1']:>10.3f} "
            f"{stats['avg_tokens']:>12,.0f} "
            f"{stats['avg_time']:>9.2f}s"
        )


# ---------------------------------------------------------------------------
# 4. Needle Heatmap (position x length)
# ---------------------------------------------------------------------------

def plot_needle_heatmap(
    results: Any,
    output_path: str = "needle_heatmap.png",
):
    """
    Accuracy heatmap for needle-in-haystack: needle position vs document length.

    Each cell shows the accuracy for a specific (position, length) combination
    across all methods or for a single method.

    Args:
        results: List of result dicts or path to a JSON results file.
        output_path: Where to save the plot image.
    """
    records = _load_results(results)
    # Filter to needle_in_haystack results only
    needle_records = [r for r in records if r.get("dataset") == "needle_in_haystack"]

    if not needle_records:
        print("No needle-in-haystack results found.")
        return

    by_method = _group_by(needle_records, "method")

    if not HAS_MATPLOTLIB:
        _text_needle_heatmap(by_method)
        return

    _ensure_dir(output_path)

    num_methods = len(by_method)
    fig, axes = plt.subplots(
        1, max(1, num_methods),
        figsize=(6 * num_methods, 5),
        squeeze=False,
    )

    for idx, (method, runs) in enumerate(sorted(by_method.items())):
        ax = axes[0][idx]

        # Extract unique positions and lengths
        position_length_acc: Dict[tuple, List[bool]] = defaultdict(list)
        for r in runs:
            config = r.get("config", {})
            pos = config.get("needle_position", 0.5)
            n_para = config.get("num_paragraphs", 0)
            correct = r.get("correct", False)
            position_length_acc[(pos, n_para)].append(correct)

        # Build matrix
        positions = sorted(set(k[0] for k in position_length_acc))
        lengths = sorted(set(k[1] for k in position_length_acc))

        if not positions or not lengths:
            ax.set_title(f"{method} (no data)")
            continue

        matrix = []
        for pos in positions:
            row = []
            for length in lengths:
                vals = position_length_acc.get((pos, length), [])
                if vals:
                    row.append(sum(vals) / len(vals))
                else:
                    row.append(float("nan"))
            matrix.append(row)

        import numpy as np
        data = np.array(matrix)

        im = ax.imshow(
            data, cmap="RdYlGn", vmin=0, vmax=1,
            aspect="auto", origin="lower",
        )

        ax.set_xticks(range(len(lengths)))
        ax.set_xticklabels([str(l) for l in lengths], fontsize=9)
        ax.set_yticks(range(len(positions)))
        ax.set_yticklabels([f"{p:.1f}" for p in positions], fontsize=9)
        ax.set_xlabel("Num Paragraphs", fontsize=10)
        ax.set_ylabel("Needle Position", fontsize=10)
        ax.set_title(method, fontsize=12)

        # Annotate cells
        for i in range(len(positions)):
            for j in range(len(lengths)):
                val = data[i, j]
                if not (val != val):  # not NaN
                    ax.text(
                        j, i, f"{val:.0%}",
                        ha="center", va="center",
                        fontsize=9, fontweight="bold",
                        color="black" if 0.3 < val < 0.7 else "white",
                    )

    fig.suptitle("Needle-in-Haystack Accuracy Heatmap", fontsize=14, y=1.02)
    fig.colorbar(im, ax=axes[0].tolist(), label="Accuracy", shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved needle heatmap to {output_path}")


def _text_needle_heatmap(by_method: Dict[str, List[Dict]]):
    """Text fallback for needle heatmap."""
    print("\n  Needle-in-Haystack Heatmap (text)")
    for method, runs in sorted(by_method.items()):
        print(f"\n  {method}:")
        cells: Dict[tuple, List[bool]] = defaultdict(list)
        for r in runs:
            config = r.get("config", {})
            pos = config.get("needle_position", 0.5)
            n_para = config.get("num_paragraphs", 0)
            cells[(pos, n_para)].append(r.get("correct", False))

        positions = sorted(set(k[0] for k in cells))
        lengths = sorted(set(k[1] for k in cells))

        header = f"  {'Pos \\ Len':<12}" + "".join(f"{l:>10}" for l in lengths)
        print(f"  {header}")
        print("  " + "-" * len(header))
        for pos in positions:
            row = f"  {pos:<12.1f}"
            for length in lengths:
                vals = cells.get((pos, length), [])
                if vals:
                    acc = sum(vals) / len(vals)
                    row += f"{acc:>10.0%}"
                else:
                    row += f"{'n/a':>10}"
            print(f"  {row}")


# ---------------------------------------------------------------------------
# 5. Full Report
# ---------------------------------------------------------------------------

def generate_report(
    results: Any,
    output_dir: str = "benchmark_report",
):
    """
    Generate all plots plus a summary table and save to output_dir.

    Creates:
        - accuracy_vs_length.png
        - token_efficiency.png
        - method_comparison.png
        - needle_heatmap.png
        - summary.txt

    Args:
        results: List of result dicts or path to a JSON results file.
        output_dir: Directory to write outputs into.
    """
    records = _load_results(results)
    if not records:
        print("No results for report generation.")
        return

    os.makedirs(output_dir, exist_ok=True)

    print(f"\nGenerating benchmark report in {output_dir}/")
    print("-" * 50)

    # Generate all plots
    plot_accuracy_vs_length(
        records, os.path.join(output_dir, "accuracy_vs_length.png")
    )
    plot_token_efficiency(
        records, os.path.join(output_dir, "token_efficiency.png")
    )
    plot_method_comparison(
        records, os.path.join(output_dir, "method_comparison.png")
    )
    plot_needle_heatmap(
        records, os.path.join(output_dir, "needle_heatmap.png")
    )

    # Write text summary
    from .metrics import compute_all_metrics
    summary = compute_all_metrics(records)
    summary_path = os.path.join(output_dir, "summary.txt")

    with open(summary_path, "w") as f:
        f.write("RLM Benchmark Summary\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total runs: {summary['overall']['total_runs']}\n")
        f.write(f"Methods evaluated: {summary['overall']['num_methods']}\n\n")

        f.write(f"{'Method':<25} {'Accuracy':>10} {'Avg F1':>10} "
                f"{'Avg Tokens':>12} {'Avg Time':>10}\n")
        f.write("-" * 68 + "\n")

        for method, stats in sorted(summary["per_method"].items()):
            f.write(
                f"{method:<25} {stats['accuracy']:>10.1%} "
                f"{stats['avg_f1']:>10.3f} "
                f"{stats['avg_tokens']:>12,.0f} "
                f"{stats['avg_time']:>9.2f}s\n"
            )

        f.write("\n\nPer-Dataset Breakdown\n")
        f.write("-" * 60 + "\n\n")

        datasets = set(r.get("dataset", "unknown") for r in records)
        for ds in sorted(datasets):
            ds_records = [r for r in records if r.get("dataset") == ds]
            ds_summary = compute_all_metrics(ds_records)
            f.write(f"\n{ds}:\n")
            for method, stats in sorted(ds_summary["per_method"].items()):
                f.write(
                    f"  {method:<22} "
                    f"acc={stats['accuracy']:.1%}  "
                    f"f1={stats['avg_f1']:.3f}  "
                    f"tokens={stats['avg_tokens']:,.0f}  "
                    f"time={stats['avg_time']:.2f}s  "
                    f"({stats['correct_runs']}/{stats['total_runs']})\n"
                )

    print(f"Saved summary to {summary_path}")
    print(f"\nReport complete. {len(records)} results across "
          f"{summary['overall']['num_methods']} methods.")
