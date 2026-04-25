#!/usr/bin/env python3
"""
Run ablation studies for RLM evaluation.

Systematically measures the impact of individual RLM design choices:
- depth_study: recursion depth vs accuracy/cost
- indexing_impact: TF-IDF prompt indexing on/off
- budget_strategy: fixed token budgets vs unlimited
- serial_vs_async: parallel vs serial subcall execution
- iteration_limit: REPL iteration count vs convergence

Usage:
    # Run all ablations with GPT-4o-mini
    python run_ablations.py --model gpt-4o-mini

    # Run a specific ablation
    python run_ablations.py --model gpt-4o-mini --ablation depth_study

    # Quick mode (smaller configs for smoke testing)
    python run_ablations.py --model gpt-4o-mini --quick

    # Use a local model
    python run_ablations.py --model llama3 --backend openai --base-url http://localhost:8000/v1

    # Save results and plots to custom location
    python run_ablations.py --model gpt-4o-mini --output ablation_results.json --plot-dir plots/
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluation.ablation import AblationRunner, save_ablation_results
from evaluation.ablation_visualize import (
    print_ablation_table,
    print_all_ablation_tables,
    print_delta_table,
    plot_all_ablations,
)


def main():
    parser = argparse.ArgumentParser(
        description="RLM Ablation Study Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model", default="gpt-4o-mini",
        help="Model name (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--backend", default="openai",
        help="Backend (openai, huggingface) (default: openai)",
    )
    parser.add_argument(
        "--base-url", default=None,
        help="API base URL for local models",
    )
    parser.add_argument(
        "--api-key", default=None,
        help="API key (defaults to environment variable)",
    )
    parser.add_argument(
        "--ablation", default=None,
        help=(
            "Run a specific ablation only. Options: "
            "depth_study, indexing_impact, budget_strategy, "
            "serial_vs_async, iteration_limit"
        ),
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick mode: smaller dataset configs for faster runs",
    )
    parser.add_argument(
        "--output", default="ablation_results.json",
        help="Output JSON path (default: ablation_results.json)",
    )
    parser.add_argument(
        "--plot-dir", default="ablation_plots",
        help="Directory for plot output (default: ablation_plots/)",
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip plot generation",
    )
    parser.add_argument(
        "--trials", type=int, default=1,
        help="Number of trials per configuration (default: 1)",
    )
    args = parser.parse_args()

    # Backend kwargs
    backend_kwargs = {}
    if args.base_url:
        backend_kwargs["base_url"] = args.base_url
    if args.api_key:
        backend_kwargs["api_key"] = args.api_key

    # Print header
    print("=" * 70)
    print("  RLM Ablation Study Runner")
    print(f"  Model: {args.model} | Backend: {args.backend}")
    if args.base_url:
        print(f"  Base URL: {args.base_url}")
    print(f"  Quick: {args.quick} | Trials: {args.trials}")
    if args.ablation:
        print(f"  Running: {args.ablation}")
    else:
        print("  Running: all predefined ablations")
    print("=" * 70)

    # Create runner
    runner = AblationRunner(
        model_name=args.model,
        backend=args.backend,
        backend_kwargs=backend_kwargs,
    )

    # Get predefined ablations
    all_ablations = runner.get_predefined_ablations(quick=args.quick)

    # Override num_trials if specified
    if args.trials > 1:
        for abl in all_ablations:
            abl.num_trials = args.trials

    # Filter to specific ablation if requested
    if args.ablation:
        matching = [a for a in all_ablations if a.name == args.ablation]
        if not matching:
            available = [a.name for a in all_ablations]
            print(f"\nError: Unknown ablation '{args.ablation}'")
            print(f"Available: {', '.join(available)}")
            sys.exit(1)
        ablations_to_run = matching
    else:
        ablations_to_run = all_ablations

    # Run ablations
    start_time = time.time()
    results = runner.run_all_ablations(ablations_to_run)
    total_time = time.time() - start_time

    # Print results tables
    print_all_ablation_tables(results)

    print(f"\nTotal ablation time: {total_time:.1f}s")

    # Save JSON results
    save_ablation_results(results, args.output, model_name=args.model)

    # Generate plots
    if not args.no_plots:
        print(f"\nGenerating plots...")
        try:
            plot_all_ablations(results, args.plot_dir)
        except Exception as e:
            print(f"  Warning: Plot generation failed: {e}")

    print(f"\nDone! Results: {args.output}")
    if not args.no_plots:
        print(f"Plots: {args.plot_dir}/")


if __name__ == "__main__":
    main()
