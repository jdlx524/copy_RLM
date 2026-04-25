"""
Enhanced RLM - Integrates all systems enhancements into RLM.

Subclasses the core RLM engine and optionally enables:
- AsyncSubcallManager: parallel subcall execution
- BudgetController: adaptive budget management
- PromptIndexer: TF-IDF context search
- TraceAnalyzer: post-hoc execution analysis

Systems contribution: demonstrates how modular performance enhancements
compose cleanly with the core algorithm, providing a single entry point
for scalability-optimized RLM execution.
"""

import time
from typing import Any, Dict, List, Optional

from ..core.rlm import RLM
from ..core.types import (
    RLMConfig,
    RLMChatCompletion,
    RLMMetadata,
    RLMIteration,
    CodeBlock,
    REPLResult,
    UsageSummary,
    ModelUsage,
)
from ..clients.base_lm import BaseLM
from ..environments import get_environment
from ..utils.parsing import (
    find_code_blocks,
    find_final_answer,
    check_for_final_var,
    format_iteration,
)
from ..utils.prompts import build_rlm_system_prompt, build_user_prompt
from ..utils.token_utils import count_tokens
from ..logger.rlm_logger import RLMLogger

from .async_subcalls import AsyncSubcallManager
from .budget_controller import BudgetController
from .prompt_indexer import PromptIndexer
from .trace_analyzer import TraceAnalyzer, TraceReport


class EnhancedRLM(RLM):
    """
    RLM with integrated systems enhancements for scalability and
    performance optimization.

    Extends the base RLM with:
    - Automatic parallel subcall execution via AsyncSubcallManager
    - Adaptive budget management via BudgetController
    - Context indexing for fast retrieval via PromptIndexer
    - Post-execution trace analysis via TraceAnalyzer

    Each enhancement can be independently enabled/disabled. The enhanced
    completion() method integrates all active enhancements and produces
    an enriched result with enhancement metadata.

    Usage:
        rlm = EnhancedRLM(
            config=RLMConfig(backend="openai", model_name="gpt-4o-mini"),
            enable_indexing=True,
            enable_budget=True,
            enable_async=True,
            enable_tracing=True,
        )
        result = rlm.completion("Very long document...", "What is the main idea?")
        report = rlm.get_enhancement_report()
    """

    def __init__(
        self,
        config: Optional[RLMConfig] = None,
        client: Optional[BaseLM] = None,
        logger: Optional[RLMLogger] = None,
        enable_indexing: bool = True,
        enable_budget: bool = True,
        enable_async: bool = True,
        enable_tracing: bool = True,
        # Enhancement configuration
        index_chunk_size: int = 2000,
        index_overlap: int = 200,
        async_max_workers: int = 8,
        budget_max_tokens: Optional[int] = None,
        budget_max_time: Optional[float] = None,
        budget_max_cost: Optional[float] = None,
        budget_max_calls: Optional[int] = None,
        **kwargs,
    ):
        """
        Args:
            config: RLM configuration.
            client: Pre-built LLM client.
            logger: Logger for trace capture.
            enable_indexing: Enable PromptIndexer for context search.
            enable_budget: Enable BudgetController for adaptive termination.
            enable_async: Enable AsyncSubcallManager for parallel subcalls.
            enable_tracing: Enable TraceAnalyzer for post-hoc analysis.
            index_chunk_size: Chunk size for PromptIndexer.
            index_overlap: Overlap size for PromptIndexer.
            async_max_workers: Max workers for AsyncSubcallManager.
            budget_max_tokens: Token budget (overrides config if set).
            budget_max_time: Time budget (overrides config if set).
            budget_max_cost: Cost budget (overrides config if set).
            budget_max_calls: Call budget for BudgetController.
            **kwargs: Additional kwargs passed to RLM.__init__.
        """
        super().__init__(config=config, client=client, logger=logger, **kwargs)

        self._enable_indexing = enable_indexing
        self._enable_budget = enable_budget
        self._enable_async = enable_async
        self._enable_tracing = enable_tracing

        # Initialize enhancements
        self._indexer: Optional[PromptIndexer] = None
        if enable_indexing:
            self._indexer = PromptIndexer(
                chunk_size=index_chunk_size, overlap=index_overlap
            )

        self._budget: Optional[BudgetController] = None
        if enable_budget:
            default_max_calls = budget_max_calls
            if default_max_calls is None:
                default_max_calls = min(self.config.max_iterations, 8)
            self._budget = BudgetController(
                max_tokens=budget_max_tokens or self.config.max_tokens,
                max_time=budget_max_time or self.config.max_timeout,
                max_cost=budget_max_cost or self.config.max_budget,
                max_calls=default_max_calls,
            )

        self._async_manager: Optional[AsyncSubcallManager] = None
        if enable_async:
            self._async_manager = AsyncSubcallManager(
                max_workers=async_max_workers
            )

        self._trace_analyzer: Optional[TraceAnalyzer] = None
        if enable_tracing:
            self._trace_analyzer = TraceAnalyzer()

        # Store last analysis results
        self._last_trace_report: Optional[TraceReport] = None
        self._last_result: Optional[RLMChatCompletion] = None

    @staticmethod
    def _looks_like_exact_retrieval_question(question: str) -> bool:
        """Heuristic: exact retrieval tasks benefit most from indexed search."""
        normalized = question.lower()
        exact_markers = (
            "exact",
            "verbatim",
            "identifier",
            "code",
            "secret",
            "verification",
            "what is the",
            "which",
            "name",
            "number",
            "id",
        )
        return any(marker in normalized for marker in exact_markers)

    def _build_retrieval_guidance(
        self,
        prompt: str,
        root_prompt: str,
    ) -> Optional[str]:
        """Build an extra system nudge that makes indexing actionable."""
        if self._indexer is None:
            return None

        guidance = [
            "Retrieval policy for this run:",
            "- `search_context()` is cheaper than repeated blind slicing.",
            "- Start with `search_context()` when you need to locate a relevant span.",
            "- After it returns offsets, use `slice_context(start, end)` only around those offsets.",
            "- Avoid repeating nearly identical `slice_context()` or `find_in_context()` probes across iterations.",
        ]

        if len(prompt) <= 12000:
            guidance.append(
                "- This context is still small enough for direct verification once you have a candidate span."
            )

        if self._looks_like_exact_retrieval_question(root_prompt):
            guidance.extend([
                "- This looks like an exact retrieval question.",
                "- Prefer anchor-phrase search and verbatim extraction from the original context.",
                "- Do not answer `NOT FOUND` unless you verified absence directly in the context.",
            ])

        return "\n".join(guidance)

    def _build_prefetched_index_hits(
        self,
        root_prompt: str,
        top_k: int = 2,
        max_chars_per_hit: int = 320,
    ) -> Optional[str]:
        """Provide compact pre-fetched retrieval hits before iteration 0."""
        if self._indexer is None:
            return None

        matches = self._indexer.search_with_metadata(root_prompt, top_k=top_k)
        if not matches:
            return None

        parts = [
            "The following spans were pre-fetched from `search_context()` using the question as the query.",
            "Start from these spans before doing broader exploration.",
        ]
        for match in matches:
            chunk = " ".join(str(match["chunk"]).split())
            if len(chunk) > max_chars_per_hit:
                chunk = chunk[:max_chars_per_hit] + "..."
            parts.append(
                f"- chunk_id={match['chunk_id']} score={match['score']:.4f} "
                f"chars={match['start']}..{match['end']}: {chunk}"
            )
        return "\n".join(parts)

    @staticmethod
    def _code_uses_search_context(code: str) -> bool:
        return "search_context(" in code

    @staticmethod
    def _code_uses_local_probe(code: str) -> bool:
        return (
            "slice_context(" in code
            or "find_in_context(" in code
            or ".find(" in code
        )

    def _needs_retrieval_nudge(
        self,
        iterations: List[RLMIteration],
        nudges_sent: int,
    ) -> bool:
        """Detect when the model is stalled in repetitive local probing."""
        if self._indexer is None or nudges_sent > 0 or len(iterations) < 2:
            return False

        recent = iterations[-2:]
        if any(it.final_answer is not None for it in recent):
            return False

        used_local_probe = False
        used_search_context = False
        used_subcalls = False
        for iteration in recent:
            for block in iteration.code_blocks:
                code = block.code or ""
                used_local_probe = used_local_probe or self._code_uses_local_probe(code)
                used_search_context = used_search_context or self._code_uses_search_context(code)
                if block.result and block.result.rlm_calls > 0:
                    used_subcalls = True

        return used_local_probe and not used_search_context and not used_subcalls

    def _run_budget_recursion(
        self,
        prompt: str,
        root_prompt: str,
        depth: int,
    ) -> RLMChatCompletion:
        """
        Delegate the current task to a deeper child RLM when the budget
        controller decides this depth has diminishing returns.

        The child keeps the other enhancements enabled, but disables budget
        control so the recursion handoff itself does not immediately trigger
        another budget-based redirect before doing useful work.
        """
        child = EnhancedRLM(
            config=self.config,
            client=self._client,
            logger=self._logger,
            enable_indexing=self._enable_indexing,
            enable_budget=False,
            enable_async=self._enable_async,
            enable_tracing=self._enable_tracing,
        )
        return child.completion(prompt, root_prompt, depth=depth + 1)

    def completion(
        self,
        prompt: str,
        root_prompt: Optional[str] = None,
        depth: int = 0,
    ) -> RLMChatCompletion:
        """
        Run enhanced RLM on a prompt.

        Extends the base completion() with:
        1. Pre-indexing the context for search_context() support
        2. Budget-aware iteration control
        3. Wrapped subcall functions for parallelism tracking
        4. Post-execution trace analysis

        Args:
            prompt: The full context/document to process.
            root_prompt: The question to answer about the context.
            depth: Current recursion depth (0 for root call).

        Returns:
            RLMChatCompletion with the answer and enhancement metadata.
        """
        # Index the context if indexing is enabled
        if self._indexer is not None:
            self._indexer.index(prompt)

        # Reset budget controller for this call
        if self._budget is not None:
            self._budget.reset()

        # Reset async stats for this call
        if self._async_manager is not None:
            self._async_manager.reset_stats()

        # Run the completion (uses overridden _run_rlm_loop)
        result = super().completion(prompt, root_prompt, depth)

        # Post-execution trace analysis
        if self._trace_analyzer is not None:
            self._last_trace_report = self._trace_analyzer.analyze(result)

        self._last_result = result
        return result

    def _run_rlm_loop(
        self,
        prompt: str,
        root_prompt: str,
        depth: int,
        session_id: str,
        start_time: float,
    ) -> RLMChatCompletion:
        """
        Enhanced RLM loop with budget checks, prompt indexing, and
        async subcall wrapping.

        Overrides RLM._run_rlm_loop() to integrate enhancements at
        each iteration step.
        """
        env = get_environment(self.config.environment)
        metadata = RLMMetadata(depth=depth, model=self.config.model_name)

        try:
            # Create base subcall functions
            llm_query_fn = self._make_llm_query_fn()
            llm_query_batched_fn = self._make_llm_query_batched_fn()
            rlm_query_fn = self._make_rlm_query_fn(depth)
            rlm_query_batched_fn = self._make_rlm_query_batched_fn(depth)

            # Wrap with async manager if enabled
            if self._async_manager is not None:
                wrapped_llm = self._async_manager.wrap_llm_query(llm_query_fn)
                wrapped_rlm = self._async_manager.wrap_rlm_query(rlm_query_fn)
                llm_query_fn = wrapped_llm
                rlm_query_fn = wrapped_rlm
                if hasattr(wrapped_llm, 'batched'):
                    llm_query_batched_fn = wrapped_llm.batched
                if hasattr(wrapped_rlm, 'batched'):
                    rlm_query_batched_fn = wrapped_rlm.batched

            # Build custom tools with search_context if indexing is enabled
            custom_tools = dict(self.config.custom_tools) if self.config.custom_tools else {}
            if self._indexer is not None:
                custom_tools["search_context"] = self._indexer.get_repl_function()

            env.setup(
                context=prompt,
                llm_query_fn=llm_query_fn,
                llm_query_batched_fn=llm_query_batched_fn,
                rlm_query_fn=rlm_query_fn,
                rlm_query_batched_fn=rlm_query_batched_fn,
                custom_tools=custom_tools,
            )

            # Build system prompt with enhancement metadata
            context_metadata = {
                "context_length": f"{len(prompt)} characters",
                "context_tokens": f"~{count_tokens(prompt)} tokens",
            }

            # Add indexer info to context metadata
            if self._indexer is not None:
                idx_stats = self._indexer.stats()
                context_metadata["indexed_chunks"] = str(idx_stats["num_chunks"])
                context_metadata["index_build_time"] = f"{idx_stats['index_build_time']:.3f}s"

            # Build custom tools documentation
            custom_tool_docs = {}
            if self.config.custom_tools:
                custom_tool_docs = {
                    k: str(v) for k, v in self.config.custom_tools.items()
                }
            if self._indexer is not None:
                custom_tool_docs["search_context"] = (
                    "search_context(query: str, top_k: int = 5) -> str  "
                    "-- Search the context for the most relevant chunks. "
                    "Returns formatted text with matching sections, relevance "
                    "scores, and original character offsets. Use those offsets "
                    "with slice_context() for exact extraction instead of "
                    "scanning the entire context linearly."
                )

            system_prompt = build_rlm_system_prompt(
                context_metadata=context_metadata,
                custom_tools=custom_tool_docs if custom_tool_docs else None,
                depth=depth,
            )
            retrieval_guidance = self._build_retrieval_guidance(
                prompt, root_prompt
            )
            if retrieval_guidance:
                system_prompt = f"{system_prompt}\n\n## Indexed Retrieval Guidance\n{retrieval_guidance}"
            prefetched_hits = self._build_prefetched_index_hits(root_prompt)
            if prefetched_hits:
                system_prompt = f"{system_prompt}\n\n## Prefetched Index Hits\n{prefetched_hits}"

            messages = [{"role": "system", "content": system_prompt}]
            has_interacted = False
            consecutive_errors = 0
            final_answer = None
            nudges_sent = 0

            # ── ENHANCED ITERATION LOOP ──
            for iteration in range(self.config.max_iterations):
                iter_start = time.time()

                # ── BUDGET CHECK (enhancement) ──
                if self._budget is not None:
                    action = self._budget.should_continue(depth)
                    if action == "force_answer":
                        if self.config.verbose:
                            remaining = self._budget.remaining_fraction()
                            print(
                                f"  [Budget] Force answer "
                                f"({remaining:.0%} remaining)"
                            )
                        final_answer = self._force_answer(messages, root_prompt)
                        # Log the forced answer as a final iteration
                        rlm_iteration = RLMIteration(
                            iteration=iteration,
                            prompt_messages=messages,
                            response="[Budget: forced answer]",
                            code_blocks=[],
                            final_answer=final_answer,
                            iteration_time=time.time() - iter_start,
                        )
                        metadata.iterations.append(rlm_iteration)
                        break
                    elif action == "recurse":
                        if self.config.verbose:
                            remaining = self._budget.remaining_fraction()
                            print(
                                f"  [Budget] Recursing "
                                f"({remaining:.0%} remaining)"
                            )
                        child_result = self._run_budget_recursion(
                            prompt, root_prompt, depth
                        )
                        final_answer = child_result.response
                        self._usage = child_result.usage_summary
                        rlm_iteration = RLMIteration(
                            iteration=iteration,
                            prompt_messages=messages,
                            response="[Budget: recurse]",
                            code_blocks=[],
                            final_answer=final_answer,
                            iteration_time=time.time() - iter_start,
                        )
                        metadata.iterations.append(rlm_iteration)
                        break
                    elif action == "terminate":
                        if self.config.verbose:
                            remaining = self._budget.remaining_fraction()
                            print(
                                f"  [Budget] Terminating "
                                f"({remaining:.0%} remaining)"
                            )
                        break

                # Standard timeout/token checks
                if self.config.max_timeout:
                    elapsed = time.time() - start_time
                    if elapsed > self.config.max_timeout:
                        if self.config.verbose:
                            print(f"  Timeout reached ({elapsed:.0f}s)")
                        break

                if self.config.max_tokens:
                    if self._usage.total_tokens > self.config.max_tokens:
                        if self.config.verbose:
                            print(
                                f"  Token budget exhausted "
                                f"({self._usage.total_tokens})"
                            )
                        break

                # Build user prompt
                user_prompt = build_user_prompt(
                    root_prompt,
                    iteration,
                    has_interacted,
                    context_length=len(prompt),
                )
                current_messages = messages + [
                    {"role": "user", "content": user_prompt}
                ]

                # ── STEP 1: Call LLM ──
                response = self._client.completion(
                    current_messages, temperature=0.0
                )
                usage = self._client.get_last_usage()
                self._usage.add(usage)

                # ── Record iteration in budget controller ──
                if self._budget is not None:
                    self._budget.record_iteration(
                        tokens=usage.total_tokens,
                        time_s=time.time() - iter_start,
                        cost=usage.cost_usd,
                        depth=depth,
                    )

                # ── STEP 2: Extract code blocks ──
                code_blocks_str = find_code_blocks(response)
                code_blocks: List[CodeBlock] = []

                # ── STEP 3: Execute code blocks ──
                code_results = []
                for code_str in code_blocks_str:
                    repl_result = env.execute(code_str)
                    code_blocks.append(
                        CodeBlock(code=code_str, result=repl_result)
                    )

                    output = repl_result.stdout
                    if repl_result.stderr:
                        output += f"\nError: {repl_result.stderr}"
                    code_results.append((code_str, output))

                    if repl_result.final_answer is not None:
                        final_answer = repl_result.final_answer
                        break

                    if repl_result.error:
                        consecutive_errors += 1
                    else:
                        consecutive_errors = 0
                        has_interacted = True

                # ── STEP 4: Check for FINAL() ──
                if final_answer is None:
                    final_answer = find_final_answer(response)

                if final_answer is None:
                    final_var_name = check_for_final_var(response)
                    if final_var_name:
                        try:
                            final_answer = str(env.get_variable(final_var_name))
                        except NameError:
                            pass

                # Log iteration
                rlm_iteration = RLMIteration(
                    iteration=iteration,
                    prompt_messages=current_messages,
                    response=response,
                    code_blocks=code_blocks,
                    final_answer=final_answer,
                    iteration_time=time.time() - iter_start,
                    usage=usage,
                )
                metadata.iterations.append(rlm_iteration)
                self._logger.log_iteration(rlm_iteration)

                # ── STEP 5: Check termination ──
                if final_answer is not None:
                    break

                if consecutive_errors >= self.config.max_errors:
                    if self.config.verbose:
                        print(
                            f"  Too many consecutive errors "
                            f"({consecutive_errors})"
                        )
                    break

                # ── STEP 6: Append to history ──
                formatted = format_iteration(
                    response, code_results, self.config.max_output_chars
                )
                messages.extend(formatted)

                if self._needs_retrieval_nudge(metadata.iterations, nudges_sent):
                    messages.append({
                        "role": "user",
                        "content": (
                            "You are repeating local span probes without using the index. "
                            "Next, call `search_context()` with anchor phrases from the question, "
                            "then inspect only the returned offsets and extract the exact answer "
                            "from the original context."
                        ),
                    })
                    nudges_sent += 1

            # ── POST-LOOP ──
            if final_answer is None:
                final_answer = self._force_answer(messages, root_prompt)

        finally:
            env.cleanup()

        metadata.total_time = time.time() - start_time
        self._logger.end_session(
            final_answer or "", success=final_answer is not None
        )

        return RLMChatCompletion(
            prompt=(
                prompt[:200] + "..." if len(prompt) > 200 else prompt
            ),
            root_prompt=root_prompt,
            response=final_answer or "No answer found.",
            usage_summary=self._usage,
            execution_time=time.time() - start_time,
            metadata=metadata,
            model=self.config.model_name,
            depth=depth,
            num_iterations=len(metadata.iterations),
            success=final_answer is not None,
        )

    def get_enhancement_report(self) -> dict:
        """
        Get a comprehensive report from all active enhancements.

        Returns:
            Dictionary with reports from each enabled enhancement:
                async_stats: Parallelism statistics from AsyncSubcallManager
                budget_report: Budget usage from BudgetController
                index_stats: Index statistics from PromptIndexer
                trace_report: Trace analysis from TraceAnalyzer
                enhancements_enabled: List of enabled enhancement names
        """
        report: Dict[str, Any] = {
            "enhancements_enabled": [],
        }

        if self._enable_async:
            report["enhancements_enabled"].append("async_subcalls")
            if self._async_manager is not None:
                report["async_stats"] = self._async_manager.get_stats()

        if self._enable_budget:
            report["enhancements_enabled"].append("budget_controller")
            if self._budget is not None:
                report["budget_report"] = self._budget.get_budget_report()

        if self._enable_indexing:
            report["enhancements_enabled"].append("prompt_indexer")
            if self._indexer is not None:
                report["index_stats"] = self._indexer.stats()

        if self._enable_tracing:
            report["enhancements_enabled"].append("trace_analyzer")
            if self._last_trace_report is not None:
                tr = self._last_trace_report
                report["trace_report"] = {
                    "total_iterations": tr.total_iterations,
                    "productive_iterations": tr.productive_iterations,
                    "wasted_iterations": tr.wasted_iterations,
                    "error_iterations": tr.error_iterations,
                    "token_breakdown": tr.token_breakdown,
                    "redundant_queries": [
                        {"iter_a": a, "iter_b": b, "similarity": s}
                        for a, b, s in tr.redundant_queries
                    ],
                    "optimization_suggestions": tr.optimization_suggestions,
                    "productive_ratio": round(tr.productive_ratio, 3),
                    "token_efficiency": round(tr.token_efficiency, 3),
                    "answer_found": tr.answer_found,
                }

        return report

    def get_trace_report(self) -> Optional[TraceReport]:
        """Get the last trace analysis report, if tracing is enabled."""
        return self._last_trace_report

    def get_budget_status(self) -> Optional[dict]:
        """Get current budget status, if budget control is enabled."""
        if self._budget is not None:
            return self._budget.get_budget_report()
        return None
