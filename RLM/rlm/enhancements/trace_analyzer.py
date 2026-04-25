"""
Trace Analyzer for RLM.

Analyzes RLM execution traces (RLMChatCompletion results) to identify
productive iterations, wasted computation, redundant queries, and
optimization opportunities.

Systems contribution: demonstrates post-hoc performance analysis that
enables data-driven optimization of RLM configurations and provides
actionable feedback for improving efficiency across runs.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ..core.types import (
    RLMChatCompletion,
    RLMIteration,
    RLMMetadata,
    CodeBlock,
)


@dataclass
class TraceReport:
    """Analysis report for a single RLM execution trace."""

    # Iteration classification
    productive_iterations: List[int] = field(default_factory=list)
    wasted_iterations: List[int] = field(default_factory=list)
    error_iterations: List[int] = field(default_factory=list)

    # Token breakdown by category
    token_breakdown: Dict[str, int] = field(default_factory=lambda: {
        "exploration": 0,
        "querying": 0,
        "errors": 0,
        "final_answer": 0,
        "overhead": 0,
    })

    # Redundancy detection
    redundant_queries: List[Tuple[int, int, float]] = field(default_factory=list)
    # (iter_a, iter_b, similarity)

    # Optimization suggestions
    optimization_suggestions: List[str] = field(default_factory=list)

    # Summary metrics
    total_iterations: int = 0
    total_tokens: int = 0
    productive_ratio: float = 0.0
    token_efficiency: float = 0.0  # productive tokens / total tokens
    execution_time_s: float = 0.0
    answer_found: bool = False


@dataclass
class ComparisonReport:
    """Comparison report across multiple RLM traces."""

    num_traces: int = 0
    avg_iterations: float = 0.0
    avg_tokens: float = 0.0
    avg_time_s: float = 0.0
    success_rate: float = 0.0
    avg_productive_ratio: float = 0.0

    # Per-trace summaries
    trace_summaries: List[Dict] = field(default_factory=list)

    # Cross-trace patterns
    common_suggestions: List[str] = field(default_factory=list)
    fastest_config: Optional[Dict] = None
    most_efficient_config: Optional[Dict] = None


def _extract_queries_from_code(code: str) -> List[str]:
    """Extract llm_query and rlm_query call arguments from code."""
    queries = []
    # Match llm_query("...") and rlm_query("...")
    patterns = [
        r'llm_query\(\s*["\'](.+?)["\']\s*\)',
        r'llm_query\(\s*f["\'](.+?)["\']\s*\)',
        r'rlm_query\(\s*["\'](.+?)["\']\s*\)',
    ]
    for pattern in patterns:
        matches = re.findall(pattern, code, re.DOTALL)
        queries.extend(matches)
    return queries


def _simple_similarity(a: str, b: str) -> float:
    """Compute simple Jaccard similarity between two strings."""
    if not a or not b:
        return 0.0
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union) if union else 0.0


def _classify_iteration(iteration: RLMIteration) -> str:
    """
    Classify an iteration into a category.

    Returns one of: "exploration", "querying", "error", "final_answer"
    """
    # Check for final answer
    if iteration.final_answer is not None:
        return "final_answer"

    # Check for errors in code blocks
    has_error = False
    has_query = False
    for block in iteration.code_blocks:
        if block.result and block.result.error:
            has_error = True
        if block.result and block.result.rlm_calls > 0:
            has_query = True
        # Check code for llm_query/rlm_query calls
        if block.code and ("llm_query" in block.code or "rlm_query" in block.code):
            has_query = True

    if has_error and not has_query:
        return "error"
    if has_query:
        return "querying"
    return "exploration"


class TraceAnalyzer:
    """
    Analyzes RLM execution traces for performance insights and
    optimization opportunities.

    Takes RLMChatCompletion results and produces TraceReport objects
    with detailed breakdowns of iteration productivity, token usage,
    redundancy detection, and actionable suggestions.

    Usage:
        analyzer = TraceAnalyzer()
        report = analyzer.analyze(rlm_result)
        print(report.optimization_suggestions)
    """

    def __init__(self, similarity_threshold: float = 0.7):
        """
        Args:
            similarity_threshold: Minimum Jaccard similarity to flag
                two queries as redundant (0.0 to 1.0).
        """
        self.similarity_threshold = similarity_threshold

    def analyze(self, result: RLMChatCompletion) -> TraceReport:
        """
        Analyze a single RLM execution trace.

        Args:
            result: The RLMChatCompletion returned by RLM.completion().

        Returns:
            TraceReport with detailed analysis.
        """
        report = TraceReport()
        report.answer_found = result.success
        report.execution_time_s = result.execution_time

        metadata = result.metadata
        if metadata is None or not metadata.iterations:
            report.optimization_suggestions.append(
                "No iteration data available for analysis."
            )
            return report

        iterations = metadata.iterations
        report.total_iterations = len(iterations)

        # Classify and analyze each iteration
        all_queries: List[Tuple[int, str]] = []  # (iteration_idx, query_text)
        total_tokens = 0

        for i, iteration in enumerate(iterations):
            category = _classify_iteration(iteration)
            iter_tokens = 0
            if iteration.usage:
                iter_tokens = iteration.usage.total_tokens
            total_tokens += iter_tokens

            if category == "error":
                report.error_iterations.append(i)
                report.wasted_iterations.append(i)
                report.token_breakdown["errors"] += iter_tokens

            elif category == "final_answer":
                report.productive_iterations.append(i)
                report.token_breakdown["final_answer"] += iter_tokens

            elif category == "querying":
                report.productive_iterations.append(i)
                report.token_breakdown["querying"] += iter_tokens

                # Extract queries for redundancy detection
                for block in iteration.code_blocks:
                    if block.code:
                        queries = _extract_queries_from_code(block.code)
                        for q in queries:
                            all_queries.append((i, q))

            elif category == "exploration":
                # Exploration is productive if it produces non-trivial output
                has_output = any(
                    block.result and block.result.stdout.strip()
                    for block in iteration.code_blocks
                )
                if has_output:
                    report.productive_iterations.append(i)
                else:
                    report.wasted_iterations.append(i)
                report.token_breakdown["exploration"] += iter_tokens

        report.total_tokens = total_tokens

        # Compute overhead (tokens not accounted for above)
        accounted = sum(report.token_breakdown.values())
        report.token_breakdown["overhead"] = max(0, total_tokens - accounted)

        # Compute productivity ratio
        if report.total_iterations > 0:
            report.productive_ratio = (
                len(report.productive_iterations) / report.total_iterations
            )

        # Compute token efficiency
        productive_tokens = (
            report.token_breakdown["querying"]
            + report.token_breakdown["exploration"]
            + report.token_breakdown["final_answer"]
        )
        if total_tokens > 0:
            report.token_efficiency = productive_tokens / total_tokens

        # Detect redundant queries
        for i in range(len(all_queries)):
            for j in range(i + 1, len(all_queries)):
                iter_a, query_a = all_queries[i]
                iter_b, query_b = all_queries[j]
                sim = _simple_similarity(query_a, query_b)
                if sim >= self.similarity_threshold:
                    report.redundant_queries.append((iter_a, iter_b, round(sim, 3)))

        # Generate optimization suggestions
        report.optimization_suggestions = self._generate_suggestions(report, iterations)

        return report

    def compare_traces(self, results: List[RLMChatCompletion]) -> ComparisonReport:
        """
        Compare multiple RLM execution traces to identify patterns.

        Args:
            results: List of RLMChatCompletion objects to compare.

        Returns:
            ComparisonReport with cross-trace analysis.
        """
        comparison = ComparisonReport()
        comparison.num_traces = len(results)

        if not results:
            return comparison

        reports = [self.analyze(r) for r in results]

        # Aggregate metrics
        comparison.avg_iterations = sum(r.total_iterations for r in reports) / len(reports)
        comparison.avg_tokens = sum(r.total_tokens for r in reports) / len(reports)
        comparison.avg_time_s = sum(r.execution_time_s for r in reports) / len(reports)
        comparison.success_rate = sum(1 for r in results if r.success) / len(results)
        comparison.avg_productive_ratio = (
            sum(r.productive_ratio for r in reports) / len(reports)
        )

        # Per-trace summaries
        for i, (result, report) in enumerate(zip(results, reports)):
            comparison.trace_summaries.append({
                "trace_index": i,
                "iterations": report.total_iterations,
                "tokens": report.total_tokens,
                "time_s": round(report.execution_time_s, 2),
                "success": result.success,
                "productive_ratio": round(report.productive_ratio, 3),
                "num_errors": len(report.error_iterations),
                "num_redundant_queries": len(report.redundant_queries),
            })

        # Find common suggestions
        suggestion_counts: Dict[str, int] = {}
        for report in reports:
            for suggestion in report.optimization_suggestions:
                suggestion_counts[suggestion] = suggestion_counts.get(suggestion, 0) + 1

        # Suggestions appearing in >50% of traces
        threshold = len(reports) / 2
        comparison.common_suggestions = [
            s for s, count in sorted(
                suggestion_counts.items(), key=lambda x: -x[1]
            )
            if count > threshold
        ]

        # Find fastest and most efficient traces
        successful_indices = [
            i for i, r in enumerate(results) if r.success
        ]
        if successful_indices:
            fastest_idx = min(
                successful_indices, key=lambda i: results[i].execution_time
            )
            comparison.fastest_config = comparison.trace_summaries[fastest_idx]

            most_efficient_idx = min(
                successful_indices, key=lambda i: reports[i].total_tokens
            )
            comparison.most_efficient_config = comparison.trace_summaries[most_efficient_idx]

        return comparison

    def _generate_suggestions(
        self,
        report: TraceReport,
        iterations: List[RLMIteration],
    ) -> List[str]:
        """Generate optimization suggestions based on trace analysis."""
        suggestions = []

        # High error rate
        if report.total_iterations > 0:
            error_rate = len(report.error_iterations) / report.total_iterations
            if error_rate > 0.3:
                suggestions.append(
                    f"High error rate ({error_rate:.0%}): Consider adding more "
                    f"error handling in the system prompt or increasing max_errors "
                    f"tolerance for transient failures."
                )

        # Low productive ratio
        if report.productive_ratio < 0.5 and report.total_iterations > 3:
            suggestions.append(
                f"Low productivity ({report.productive_ratio:.0%} of iterations "
                f"were productive): The model may be stuck. Consider reducing "
                f"max_iterations or adding intermediate checkpoints."
            )

        # Redundant queries
        if report.redundant_queries:
            suggestions.append(
                f"Detected {len(report.redundant_queries)} redundant query pair(s). "
                f"Consider caching LLM responses or deduplicating queries before "
                f"batching."
            )

        # Token waste from errors
        error_tokens = report.token_breakdown.get("errors", 0)
        if report.total_tokens > 0 and error_tokens / report.total_tokens > 0.2:
            suggestions.append(
                f"Error iterations consumed {error_tokens} tokens "
                f"({100 * error_tokens / report.total_tokens:.0f}% of total). "
                f"Reducing sandbox errors could significantly cut costs."
            )

        # Could benefit from batching
        sequential_queries = 0
        for iteration in iterations:
            iter_queries = 0
            for block in iteration.code_blocks:
                if block.code and "llm_query(" in block.code:
                    iter_queries += block.code.count("llm_query(")
            if iter_queries > 1 and "llm_query_batched" not in str(
                [b.code for b in iteration.code_blocks]
            ):
                sequential_queries += iter_queries

        if sequential_queries > 2:
            suggestions.append(
                f"Found {sequential_queries} sequential llm_query() calls that "
                f"could be converted to llm_query_batched() for parallelism."
            )

        # Too many iterations without answer
        if not report.answer_found:
            suggestions.append(
                "No answer was found within the iteration budget. Consider "
                "increasing max_iterations or using a more capable model."
            )

        # Suggest prompt indexing for large contexts
        if report.total_iterations > 10:
            suggestions.append(
                "Many iterations used. Consider enabling PromptIndexer to "
                "let the model search context more efficiently."
            )

        return suggestions
