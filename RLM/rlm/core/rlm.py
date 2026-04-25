"""
RLM - Recursive Language Model Engine

The core orchestration loop that connects:
- LLM clients (OpenAI, HuggingFace, MiniTorch)
- REPL sandbox (code execution environment)
- Budget controller (depth, calls, tokens, time limits)
- Logger (trace capture)

Algorithm (from Zhang et al., 2025):
1. Store the full prompt as `context` in a REPL environment
2. Send the LLM a system prompt explaining the REPL capabilities
3. Loop:
   a. LLM generates response with ```repl code blocks
   b. Execute each code block in the sandbox
   c. Check for FINAL() answer
   d. If not done, append results to history and continue
4. On rlm_query() call from generated code, spawn a child RLM (recursion)
"""

import time
import hashlib
from typing import Any, Callable, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from .types import (
    RLMConfig, RLMChatCompletion, RLMMetadata,
    RLMIteration, CodeBlock, REPLResult,
    UsageSummary, ModelUsage,
)
from ..clients import get_client
from ..clients.base_lm import BaseLM
from ..environments import get_environment
from ..environments.base_env import BaseEnv
from ..utils.parsing import (
    find_code_blocks, find_final_answer,
    check_for_final_var, format_iteration,
)
from ..utils.prompts import build_rlm_system_prompt, build_user_prompt
from ..utils.token_utils import count_tokens
from ..logger.rlm_logger import RLMLogger
from ..tracing.recorder import TraceRecorder, ExecutionTrace


class RLM:
    """
    Recursive Language Model engine.

    Main entry point for the RLM system. Orchestrates the REPL loop,
    manages recursion depth, and tracks usage/budget.

    Usage:
        rlm = RLM(config=RLMConfig(backend="openai", model_name="gpt-4o-mini"))
        result = rlm.completion("Very long document...", "What is the main idea?")
        print(result.response)
    """

    def __init__(
        self,
        config: Optional[RLMConfig] = None,
        client: Optional[BaseLM] = None,
        logger: Optional[RLMLogger] = None,
        trace_recorder: Optional[TraceRecorder] = None,
        # Convenience kwargs (override config fields)
        backend: str = "openai",
        model_name: str = "gpt-4o-mini",
        max_depth: int = 1,
        max_iterations: int = 30,
        verbose: bool = True,
        **kwargs,
    ):
        """
        Initialize the RLM engine.

        Args:
            config: Full configuration object
            client: Pre-built LLM client (overrides config.backend)
            logger: Logger for trace capture
            trace_recorder: Optional TraceRecorder for deterministic replay
            backend: LLM backend ("openai", "huggingface")
            model_name: Model identifier
            max_depth: Maximum recursion depth
            max_iterations: Max REPL iterations per call
            verbose: Print progress
            **kwargs: Additional config overrides
        """
        # Build config
        if config is None:
            config = RLMConfig(
                backend=backend,
                model_name=model_name,
                max_depth=max_depth,
                max_iterations=max_iterations,
                verbose=verbose,
                **{k: v for k, v in kwargs.items() if hasattr(RLMConfig, k)},
            )
        self.config = config

        # Build or use provided client
        if client is not None:
            self._client = client
        else:
            self._client = get_client(
                config.backend,
                model_name=config.model_name,
                **config.backend_kwargs,
            )

        # Logger
        self._logger = logger or RLMLogger(verbose=config.verbose)

        # Trace recorder (optional, for deterministic replay)
        self._trace_recorder = trace_recorder
        self._last_trace: Optional[ExecutionTrace] = None

        # Usage tracking
        self._usage = UsageSummary()

    def completion(
        self,
        prompt: str,
        root_prompt: Optional[str] = None,
        depth: int = 0,
    ) -> RLMChatCompletion:
        """
        Run RLM on a prompt (the context) with a question (root_prompt).

        This is the main entry point. It:
        1. If depth >= max_depth, falls back to plain LM call
        2. Otherwise, sets up a REPL environment and runs the iterative loop
        3. Returns the final answer with usage metadata

        Args:
            prompt: The full context/document to process
            root_prompt: The question to answer about the context.
                        If None, the prompt itself is treated as the question.
            depth: Current recursion depth (0 for root call)

        Returns:
            RLMChatCompletion with the answer, usage, and trace metadata
        """
        start_time = time.time()

        if root_prompt is None:
            root_prompt = prompt

        # Generate session ID
        session_id = hashlib.md5(
            f"{root_prompt[:100]}_{time.time()}_{depth}".encode()
        ).hexdigest()[:12]

        session_config = {
            "model_name": self.config.model_name,
            "max_depth": self.config.max_depth,
            "max_iterations": self.config.max_iterations,
            "depth": depth,
        }
        self._logger.start_session(session_id, session_config)

        # Start trace recording if recorder is active
        if self._trace_recorder and not self._trace_recorder.is_recording:
            self._trace_recorder.start(
                session_id=session_id,
                config=session_config,
                root_prompt=root_prompt,
                context=prompt,
            )

        # ── FALLBACK: If at max depth, use plain LM completion ──
        if depth >= self.config.max_depth:
            return self._fallback_answer(prompt, root_prompt, depth, start_time)

        # ── MAIN LOOP: Set up REPL and iterate ──
        try:
            result = self._run_rlm_loop(prompt, root_prompt, depth, session_id, start_time)
        except Exception as e:
            last_usage = self._client.get_last_usage()
            if self._usage.num_calls == 0 and last_usage.total_tokens > 0:
                self._usage.add(last_usage)
            self._logger.end_session(str(e), success=False)
            return RLMChatCompletion(
                prompt=prompt[:200],
                root_prompt=root_prompt,
                response=f"Error: {str(e)}",
                usage_summary=self._usage,
                execution_time=time.time() - start_time,
                model=self.config.model_name,
                depth=depth,
                success=False,
                error_message=str(e),
            )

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
        The core RLM iterative loop.

        Each iteration:
        1. Build messages (system prompt + history + user prompt)
        2. Call LLM to get response
        3. Extract ```repl code blocks
        4. Execute each code block in the sandbox
        5. Check for FINAL() / FINAL_VAR() answer
        6. If not done, append results to history and continue
        """
        # Set up the REPL environment
        env = get_environment(self.config.environment)
        metadata = RLMMetadata(depth=depth, model=self.config.model_name)

        try:
            # Create the llm_query and rlm_query functions for the REPL
            llm_query_fn = self._make_llm_query_fn()
            llm_query_batched_fn = self._make_llm_query_batched_fn()
            rlm_query_fn = self._make_rlm_query_fn(depth)
            rlm_query_batched_fn = self._make_rlm_query_batched_fn(depth)

            env.setup(
                context=prompt,
                llm_query_fn=llm_query_fn,
                llm_query_batched_fn=llm_query_batched_fn,
                rlm_query_fn=rlm_query_fn,
                rlm_query_batched_fn=rlm_query_batched_fn,
                custom_tools=self.config.custom_tools,
            )

            # Build initial messages
            context_metadata = {
                "context_length": f"{len(prompt)} characters",
                "context_tokens": f"~{count_tokens(prompt)} tokens",
            }
            system_prompt = build_rlm_system_prompt(
                context_metadata=context_metadata,
                custom_tools={k: str(v) for k, v in self.config.custom_tools.items()} if self.config.custom_tools else None,
                depth=depth,
            )

            messages = [{"role": "system", "content": system_prompt}]
            has_interacted = False
            consecutive_errors = 0
            final_answer = None

            # ── ITERATION LOOP ──
            for iteration in range(self.config.max_iterations):
                iter_start = time.time()

                # Check budget/timeout
                if self.config.max_timeout:
                    elapsed = time.time() - start_time
                    if elapsed > self.config.max_timeout:
                        if self.config.verbose:
                            print(f"  Timeout reached ({elapsed:.0f}s)")
                        if self._trace_recorder:
                            self._trace_recorder.record_budget_check(
                                depth, iteration, "timeout",
                                {"elapsed": elapsed, "limit": self.config.max_timeout},
                            )
                        break

                if self.config.max_tokens:
                    if self._usage.total_tokens > self.config.max_tokens:
                        if self.config.verbose:
                            print(f"  Token budget exhausted ({self._usage.total_tokens})")
                        if self._trace_recorder:
                            self._trace_recorder.record_budget_check(
                                depth, iteration, "token_limit",
                                {"used": self._usage.total_tokens, "limit": self.config.max_tokens},
                            )
                        break

                # Build user prompt for this iteration
                user_prompt = build_user_prompt(
                    root_prompt,
                    iteration,
                    has_interacted,
                    context_length=len(prompt),
                )
                current_messages = messages + [{"role": "user", "content": user_prompt}]

                # ── STEP 1: Call LLM ──
                llm_start = time.time()
                response = self._client.completion(current_messages, temperature=0.0)
                llm_duration = time.time() - llm_start
                usage = self._client.get_last_usage()
                self._usage.add(usage)

                # Record LLM call in trace
                if self._trace_recorder:
                    self._trace_recorder.record_llm_call(
                        depth, iteration, current_messages, response,
                        usage={
                            "prompt_tokens": usage.prompt_tokens,
                            "completion_tokens": usage.completion_tokens,
                            "total_tokens": usage.total_tokens,
                        },
                        duration=llm_duration,
                    )

                # ── STEP 2: Extract code blocks ──
                code_blocks_str = find_code_blocks(response)
                code_blocks: List[CodeBlock] = []

                # ── STEP 3: Execute code blocks ──
                code_results = []
                for code_str in code_blocks_str:
                    repl_result = env.execute(code_str)
                    code_blocks.append(CodeBlock(code=code_str, result=repl_result))

                    # Record code execution in trace
                    if self._trace_recorder:
                        self._trace_recorder.record_code_exec(
                            depth, iteration, code_str,
                            stdout=repl_result.stdout,
                            stderr=repl_result.stderr,
                            duration=repl_result.execution_time,
                            error=repl_result.error,
                        )

                    output = repl_result.stdout
                    if repl_result.stderr:
                        output += f"\nError: {repl_result.stderr}"
                    code_results.append((code_str, output))

                    # Check for FINAL_VAR from code execution
                    if repl_result.final_answer is not None:
                        final_answer = repl_result.final_answer
                        break

                    # Track errors
                    if repl_result.error:
                        consecutive_errors += 1
                    else:
                        consecutive_errors = 0
                        has_interacted = True

                # ── STEP 4: Check for FINAL() in response text ──
                if final_answer is None:
                    final_answer = find_final_answer(response)

                # Also check for FINAL_VAR in response text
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

                # ── STEP 5: Check termination conditions ──
                if final_answer is not None:
                    if self._trace_recorder:
                        self._trace_recorder.record_final_answer(
                            depth, iteration, final_answer,
                        )
                    break

                if consecutive_errors >= self.config.max_errors:
                    if self.config.verbose:
                        print(f"  Too many consecutive errors ({consecutive_errors})")
                    break

                # ── STEP 6: Append results to history ──
                formatted = format_iteration(response, code_results, self.config.max_output_chars)
                messages.extend(formatted)

            # ── POST-LOOP: If no answer found, ask for best guess ──
            if final_answer is None:
                final_answer = self._force_answer(messages, root_prompt)

        finally:
            env.cleanup()

        metadata.total_time = time.time() - start_time
        self._logger.end_session(final_answer or "", success=final_answer is not None)

        # Finish trace recording
        if self._trace_recorder and self._trace_recorder.is_recording:
            self._last_trace = self._trace_recorder.finish(
                final_answer=final_answer,
                total_tokens=self._usage.total_tokens,
            )

        return RLMChatCompletion(
            prompt=prompt[:200] + "..." if len(prompt) > 200 else prompt,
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

    def _fallback_answer(
        self,
        prompt: str,
        root_prompt: str,
        depth: int,
        start_time: float,
    ) -> RLMChatCompletion:
        """
        Plain LM completion without REPL (used at max recursion depth).

        Truncates the prompt to fit the model's context window and
        directly asks for an answer.
        """
        if self.config.verbose:
            print(f"  [Depth {depth}] Fallback to plain LM (max_depth reached)")

        # Truncate prompt to reasonable size
        max_chars = 500000  # ~125K tokens
        truncated = prompt[:max_chars]
        if len(prompt) > max_chars:
            truncated += f"\n\n[... truncated, {len(prompt)} total chars ...]"

        messages = [
            {"role": "system", "content": "Answer the question based on the provided context. Be concise and accurate."},
            {"role": "user", "content": f"Context:\n{truncated}\n\nQuestion: {root_prompt}"},
        ]

        response = self._client.completion(messages, temperature=0.0)
        usage = self._client.get_last_usage()
        self._usage.add(usage)

        self._logger.end_session(response, success=True)

        return RLMChatCompletion(
            prompt=prompt[:200],
            root_prompt=root_prompt,
            response=response,
            usage_summary=self._usage,
            execution_time=time.time() - start_time,
            model=self.config.model_name,
            depth=depth,
            num_iterations=0,
            success=True,
        )

    def _force_answer(self, messages: List[Dict[str, str]], root_prompt: str) -> str:
        """Ask the LLM to provide its best answer from accumulated history."""
        force_msg = (
            f"You have used all your iterations. Based on everything you've learned, "
            f"provide your best answer to the question: {root_prompt}\n\n"
            f"Respond with FINAL(your answer)."
        )
        messages_copy = messages + [{"role": "user", "content": force_msg}]
        response = self._client.completion(messages_copy, temperature=0.0)
        usage = self._client.get_last_usage()
        self._usage.add(usage)

        answer = find_final_answer(response)
        return answer or response

    # ──────────────────────────────────────
    # Factory methods for REPL-callable functions
    # ──────────────────────────────────────

    def _make_llm_query_fn(self) -> Callable:
        """Create the llm_query function that REPL code can call."""
        client = self._client
        usage_tracker = self._usage

        def llm_query(prompt: str) -> str:
            messages = [{"role": "user", "content": prompt}]
            response = client.completion(messages, temperature=0.0)
            usage_tracker.add(client.get_last_usage())
            return response

        return llm_query

    def _make_llm_query_batched_fn(self) -> Callable:
        """Create the llm_query_batched function for concurrent LLM calls."""
        llm_query = self._make_llm_query_fn()

        def llm_query_batched(prompts: list) -> list:
            results = [None] * len(prompts)
            with ThreadPoolExecutor(max_workers=min(8, len(prompts))) as executor:
                futures = {
                    executor.submit(llm_query, p): i
                    for i, p in enumerate(prompts)
                }
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        results[idx] = future.result()
                    except Exception as e:
                        results[idx] = f"Error: {str(e)}"
            return results

        return llm_query_batched

    def _make_rlm_query_fn(self, current_depth: int) -> Callable:
        """Create the rlm_query function for recursive RLM calls."""
        config = self.config
        trace_recorder = self._trace_recorder

        def rlm_query(prompt: str) -> str:
            # Record subcall start
            if trace_recorder:
                trace_recorder.record_subcall_start(
                    current_depth, 0, prompt[:500],
                )

            # Create a child RLM at depth+1
            child = RLM(
                config=RLMConfig(
                    backend=config.backend,
                    model_name=config.recursive_model_name or config.model_name,
                    max_depth=config.max_depth,
                    max_iterations=config.max_iterations,
                    max_errors=config.max_errors,
                    max_output_chars=config.max_output_chars,
                    verbose=config.verbose,
                    backend_kwargs=config.backend_kwargs,
                ),
                client=self._client,  # Share the client
                trace_recorder=trace_recorder,  # Share the recorder
            )
            result = child.completion(prompt, depth=current_depth + 1)
            # Accumulate child's usage
            child_usage = ModelUsage(
                prompt_tokens=result.usage_summary.total_prompt_tokens,
                completion_tokens=result.usage_summary.total_completion_tokens,
                total_tokens=result.usage_summary.total_tokens,
                cost_usd=result.usage_summary.total_cost_usd,
            )
            self._usage.add(child_usage)

            # Record subcall end
            if trace_recorder:
                trace_recorder.record_subcall_end(
                    current_depth, 0, result.response[:500],
                    tokens=result.usage_summary.total_tokens,
                )

            return result.response

        return rlm_query

    def _make_rlm_query_batched_fn(self, current_depth: int) -> Callable:
        """Create the rlm_query_batched function for parallel recursive calls."""
        rlm_query = self._make_rlm_query_fn(current_depth)

        def rlm_query_batched(prompts: list) -> list:
            results = [None] * len(prompts)
            with ThreadPoolExecutor(max_workers=min(4, len(prompts))) as executor:
                futures = {
                    executor.submit(rlm_query, p): i
                    for i, p in enumerate(prompts)
                }
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        results[idx] = future.result()
                    except Exception as e:
                        results[idx] = f"Error: {str(e)}"
            return results

        return rlm_query_batched

    # ──────────────────────────────────────
    # Utility methods
    # ──────────────────────────────────────

    def get_trace(self) -> Optional[ExecutionTrace]:
        """Get the trace from the last execution (if trace recording was enabled)."""
        return self._last_trace

    def get_usage(self) -> UsageSummary:
        """Get cumulative usage summary."""
        return self._usage

    def reset_usage(self):
        """Reset usage tracking."""
        self._usage = UsageSummary()
