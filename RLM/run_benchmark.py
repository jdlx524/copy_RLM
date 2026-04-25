#!/usr/bin/env python3
"""
RLM Benchmark Runner
====================

End-to-end benchmarking script that compares RLM (at various depths)
against baselines (Vanilla, Compaction, ReAct) across multiple datasets.

Usage:
    # Run all benchmarks with GPT-4o-mini
    python run_benchmark.py --model gpt-4o-mini

    # Run only needle-in-haystack
    python run_benchmark.py --model gpt-4o-mini --dataset needle_in_haystack

    # Use a local model via vLLM/Ollama
    python run_benchmark.py --model llama3 --backend openai --base-url http://localhost:8000/v1

    # Run with enhanced RLM (prompt indexing + budget control)
    python run_benchmark.py --model gpt-4o-mini --enhanced

    # Quick smoke test (small configs only)
    python run_benchmark.py --model gpt-4o-mini --quick
"""

import argparse
import json
import os
import sys
import time
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rlm import RLM
from rlm.core.types import RLMConfig
from rlm.clients import get_client
from rlm.logger.rlm_logger import RLMLogger
from rlm.tracing.recorder import TraceRecorder
from baselines import VanillaBaseline, CompactionBaseline, ReActBaseline
from evaluation import BenchmarkRunner, generate_report


def _preview(text: Optional[str], limit: int = 200) -> str:
    if text is None:
        return ""
    text = " ".join(str(text).split())
    if len(text) > limit:
        return text[:limit] + "..."
    return text


def _build_iteration_debug(result, trace_path: Optional[str] = None) -> dict:
    metadata = result.metadata
    if metadata is None:
        return {}

    iterations = []
    for iteration in metadata.iterations:
        code_blocks = []
        for idx, code_block in enumerate(iteration.code_blocks, start=1):
            repl_result = code_block.result
            code_blocks.append({
                "index": idx,
                "code": code_block.code,
                "stdout": repl_result.stdout if repl_result else "",
                "stderr": repl_result.stderr if repl_result else "",
                "error": repl_result.error if repl_result else False,
                "rlm_calls": repl_result.rlm_calls if repl_result else 0,
            })
        iterations.append({
            "iteration": iteration.iteration,
            "response_preview": _preview(iteration.response, 300),
            "response": iteration.response,
            "final_answer": iteration.final_answer,
            "num_code_blocks": len(iteration.code_blocks),
            "code_blocks": code_blocks,
        })

    return {
        "trace_path": trace_path,
        "num_iterations": len(iterations),
        "final_answer": result.response,
        "iterations": iterations,
    }


def make_rlm_runner(
    config: RLMConfig,
    debug: bool = False,
    trace_dir: Optional[str] = None,
):
    """Create a runner function for RLM with given config."""
    def runner(document: str, question: str) -> dict:
        recorder = TraceRecorder() if debug or trace_dir else None
        logger = RLMLogger(verbose=debug)
        rlm = RLM(config=config, logger=logger, trace_recorder=recorder)
        result = rlm.completion(document, question)
        trace_path = None
        if recorder is not None:
            trace = rlm.get_trace()
            if trace_dir and trace is not None:
                os.makedirs(trace_dir, exist_ok=True)
                trace_path = os.path.join(
                    trace_dir,
                    f"{trace.session_id}_{config.model_name}_d{config.max_depth}.json",
                )
                trace.save(trace_path)
        return {
            "method": f"RLM-d{config.max_depth}",
            "answer": result.response,
            "time": result.execution_time,
            "tokens": result.usage_summary.total_tokens,
            "calls": result.usage_summary.num_calls,
            "iterations": result.num_iterations,
            "debug": _build_iteration_debug(result, trace_path=trace_path) if debug or trace_path else None,
        }
    return runner


def make_enhanced_rlm_runner(config: RLMConfig):
    """Create a runner function for Enhanced RLM."""
    from rlm.enhancements import EnhancedRLM

    def runner(document: str, question: str) -> dict:
        rlm = EnhancedRLM(
            config=config,
            enable_indexing=True,
            enable_budget=True,
            enable_async=True,
            enable_tracing=True,
        )
        result = rlm.completion(document, question)
        report = rlm.get_enhancement_report()
        return {
            "method": f"EnhancedRLM-d{config.max_depth}",
            "answer": result.response,
            "time": result.execution_time,
            "tokens": result.usage_summary.total_tokens,
            "calls": result.usage_summary.num_calls,
            "iterations": result.num_iterations,
            "enhancements": report,
        }
    return runner


def make_baseline_runner(baseline_cls, client, model_name, **kwargs):
    """Create a runner function for a baseline."""
    def runner(document: str, question: str) -> dict:
        # Create fresh client for each run to reset usage tracking
        fresh_client = get_client(
            client._backend_name if hasattr(client, '_backend_name') else "openai",
            model_name=model_name,
            **kwargs,
        )
        baseline = baseline_cls(client=fresh_client, model_name=model_name)
        return baseline.run(document, question)
    return runner


def main():
    parser = argparse.ArgumentParser(
        description="RLM Benchmark Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name")
    parser.add_argument("--backend", default="openai", help="Backend (openai, huggingface)")
    parser.add_argument("--base-url", default=None, help="API base URL for local models")
    parser.add_argument("--api-key", default=None, help="API key")
    parser.add_argument("--dataset", default=None,
                        help="Run specific dataset only (needle_in_haystack, multi_hop_qa, summarization, code_repo)")
    parser.add_argument("--output", default="benchmark_results.json", help="Output JSON path")
    parser.add_argument("--report-dir", default="benchmark_report", help="Report output directory")
    parser.add_argument("--enhanced", action="store_true", help="Include Enhanced RLM")
    parser.add_argument("--quick", action="store_true", help="Quick mode: smaller configs")
    parser.add_argument("--max-depth", type=int, default=2, help="Max RLM depth to test")
    parser.add_argument("--trials", type=int, default=1, help="Number of trials per config")
    parser.add_argument("--no-baselines", action="store_true", help="Skip baselines, only run RLM")
    parser.add_argument("--debug-rlm", action="store_true",
                        help="Capture and print detailed RLM iteration diagnostics")
    parser.add_argument("--trace-dir", default=None,
                        help="Directory to save per-run RLM trace JSON files")
    args = parser.parse_args()

    # Backend kwargs
    backend_kwargs = {}
    if args.base_url:
        backend_kwargs["base_url"] = args.base_url
    if args.api_key:
        backend_kwargs["api_key"] = args.api_key

    print("=" * 70)
    print(f"  RLM Benchmark Runner")
    print(f"  Model: {args.model} | Backend: {args.backend}")
    if args.base_url:
        print(f"  Base URL: {args.base_url}")
    print(f"  Enhanced: {args.enhanced} | Quick: {args.quick}")
    print("=" * 70)

    # Create benchmark runner
    runner = BenchmarkRunner(
        model_name=args.model,
        backend=args.backend,
        backend_kwargs=backend_kwargs,
    )

    # ── Register RLM methods ──
    for depth in range(1, args.max_depth + 1):
        config = RLMConfig(
            backend=args.backend,
            model_name=args.model,
            max_depth=depth,
            max_iterations=15 if args.quick else 30,
            verbose=args.debug_rlm,
            backend_kwargs=backend_kwargs,
        )
        runner.add_method(
            f"RLM-d{depth}",
            make_rlm_runner(config, debug=args.debug_rlm, trace_dir=args.trace_dir),
        )

    # ── Register Enhanced RLM ──
    if args.enhanced:
        config = RLMConfig(
            backend=args.backend,
            model_name=args.model,
            max_depth=2,
            max_iterations=15 if args.quick else 30,
            verbose=False,
            backend_kwargs=backend_kwargs,
        )
        runner.add_method("EnhancedRLM-d2", make_enhanced_rlm_runner(config))

    # ── Register baselines ──
    if not args.no_baselines:
        client = get_client(args.backend, model_name=args.model, **backend_kwargs)

        # Vanilla
        def vanilla_runner(document, question):
            b = VanillaBaseline(client=get_client(args.backend, model_name=args.model, **backend_kwargs),
                                model_name=args.model)
            return b.run(document, question)
        runner.add_method("Vanilla", vanilla_runner)

        # Compaction
        def compaction_runner(document, question):
            b = CompactionBaseline(client=get_client(args.backend, model_name=args.model, **backend_kwargs),
                                   model_name=args.model)
            return b.run(document, question)
        runner.add_method("Compaction", compaction_runner)

        # ReAct
        def react_runner(document, question):
            b = ReActBaseline(client=get_client(args.backend, model_name=args.model, **backend_kwargs),
                              model_name=args.model)
            return b.run(document, question)
        runner.add_method("ReAct", react_runner)

    # ── Quick mode configs ──
    quick_configs = {
        "needle_in_haystack": [
            {"num_paragraphs": 10, "needle_position": 0.5, "needle_type": "code"},
            {"num_paragraphs": 20, "needle_position": 0.5, "needle_type": "code"},
            {"num_paragraphs": 20, "needle_position": 0.1, "needle_type": "code"},
        ],
        "multi_hop_qa": [
            {"num_facts": 2, "num_hops": 2, "num_filler_paragraphs": 10},
        ],
        "summarization": [
            {"num_key_points": 3, "filler_ratio": 2.0},
        ],
        "code_repo": [
            {"num_files": 5, "bug_type": "off_by_one"},
        ],
    }

    # ── Run benchmarks ──
    start_time = time.time()

    if args.dataset:
        configs = quick_configs.get(args.dataset) if args.quick else None
        results = runner.run_benchmark(args.dataset, configs=configs, num_trials=args.trials)
    else:
        if args.quick:
            for ds_name, configs in quick_configs.items():
                print(f"\n{'=' * 60}")
                print(f"  Dataset: {ds_name}")
                print(f"{'=' * 60}")
                runner.run_benchmark(ds_name, configs=configs, num_trials=args.trials)
        else:
            runner.run_all()

    total_time = time.time() - start_time

    # ── Print results ──
    runner.print_summary()
    print(f"\nTotal benchmark time: {total_time:.1f}s")

    # ── Save results ──
    runner.save_results(args.output)

    # ── Generate report ──
    try:
        generate_report(runner.get_results(), args.report_dir)
    except Exception as e:
        print(f"Warning: Report generation failed: {e}")

    print(f"\nDone! Results: {args.output} | Report: {args.report_dir}/")


if __name__ == "__main__":
    main()
