"""
Needle-in-a-Haystack Benchmark

Tests RLM vs vanilla prompting across different document lengths
and needle positions. Produces quality-cost tradeoff data.

Usage:
    python examples/needle_in_haystack_benchmark.py --model gpt-4o-mini
"""

import sys
import os
import argparse
import json
import time
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlm import RLM
from rlm.core.types import RLMConfig
from rlm.clients import get_client


def generate_haystack_with_needle(
    num_paragraphs: int,
    needle_position: float,  # 0.0 = beginning, 1.0 = end
    needle_value: str = "OMEGA-4422",
) -> tuple:
    """Generate haystack with needle at specified relative position."""
    filler = (
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
        "Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. "
        "Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris. "
    )

    paragraphs = []
    for i in range(num_paragraphs):
        para = f"[Section {i+1}] " + filler * random.randint(2, 5)
        paragraphs.append(para)

    # Insert needle
    pos = max(0, min(int(needle_position * num_paragraphs), num_paragraphs - 1))
    needle_text = f"[Section {pos+1}] IMPORTANT: The verification code is {needle_value}. Remember this code."
    paragraphs[pos] = needle_text

    document = "\n\n".join(paragraphs)
    return document, needle_value


def run_vanilla_baseline(client, document: str, question: str, max_chars: int = 100000) -> dict:
    """Vanilla baseline: truncate and directly prompt."""
    start = time.time()

    truncated = document[:max_chars]
    if len(document) > max_chars:
        truncated += "\n\n[... document truncated ...]"

    messages = [
        {"role": "system", "content": "Answer the question based on the document. Be concise."},
        {"role": "user", "content": f"Document:\n{truncated}\n\nQuestion: {question}"},
    ]

    response = client.completion(messages)
    usage = client.get_last_usage()

    return {
        "method": "vanilla",
        "answer": response,
        "time": time.time() - start,
        "tokens": usage.total_tokens,
        "calls": 1,
    }


def run_rlm(config: RLMConfig, document: str, question: str) -> dict:
    """Run RLM on the document."""
    rlm = RLM(config=config)
    result = rlm.completion(document, question)

    return {
        "method": "rlm",
        "answer": result.response,
        "time": result.execution_time,
        "tokens": result.usage_summary.total_tokens,
        "calls": result.usage_summary.num_calls,
        "iterations": result.num_iterations,
    }


def check_correct(answer: str, needle_value: str) -> bool:
    """Check if the answer contains the correct needle value."""
    return needle_value in answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--backend", default="openai")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--output", default="benchmark_results.json")
    args = parser.parse_args()

    backend_kwargs = {}
    if args.base_url:
        backend_kwargs["base_url"] = args.base_url

    # Test configurations
    doc_lengths = [50, 100, 200, 500]  # paragraphs
    needle_positions = [0.1, 0.25, 0.5, 0.75, 0.9]
    depths = [1, 2]

    results = []

    for n_para in doc_lengths:
        for pos in needle_positions:
            print(f"\n{'='*60}")
            print(f"Document: {n_para} paragraphs, needle at {pos:.0%}")

            document, needle = generate_haystack_with_needle(n_para, pos)
            question = "What is the verification code mentioned in the document?"

            # Vanilla baseline
            print("  Running vanilla baseline...")
            client = get_client(args.backend, model_name=args.model, **backend_kwargs)
            vanilla_result = run_vanilla_baseline(client, document, question)
            vanilla_result["correct"] = check_correct(vanilla_result["answer"], needle)
            vanilla_result["doc_paragraphs"] = n_para
            vanilla_result["needle_position"] = pos
            results.append(vanilla_result)
            print(f"    Correct: {vanilla_result['correct']}, Tokens: {vanilla_result['tokens']}")

            # RLM at different depths
            for depth in depths:
                print(f"  Running RLM (depth={depth})...")
                config = RLMConfig(
                    backend=args.backend,
                    model_name=args.model,
                    max_depth=depth,
                    max_iterations=10,
                    verbose=False,
                    backend_kwargs=backend_kwargs,
                )
                rlm_result = run_rlm(config, document, question)
                rlm_result["correct"] = check_correct(rlm_result["answer"], needle)
                rlm_result["doc_paragraphs"] = n_para
                rlm_result["needle_position"] = pos
                rlm_result["max_depth"] = depth
                results.append(rlm_result)
                print(f"    Correct: {rlm_result['correct']}, Tokens: {rlm_result['tokens']}, Iters: {rlm_result.get('iterations', 0)}")

    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    for method in ["vanilla", "rlm"]:
        method_results = [r for r in results if r["method"] == method]
        if method_results:
            correct = sum(1 for r in method_results if r["correct"])
            total = len(method_results)
            avg_tokens = sum(r["tokens"] for r in method_results) / total
            avg_time = sum(r["time"] for r in method_results) / total
            print(f"{method}: {correct}/{total} correct ({correct/total:.0%}), "
                  f"avg tokens: {avg_tokens:.0f}, avg time: {avg_time:.1f}s")

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
