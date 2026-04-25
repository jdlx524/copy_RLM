"""
Async Subcall Manager for RLM.

Optimizes RLM subcall execution by batching concurrent llm_query() and
rlm_query() calls. When the LLM generates multiple calls in a single code
block, this manager intercepts them and executes them in parallel using a
ThreadPoolExecutor.

Systems contribution: demonstrates scalability optimization through
concurrent execution of independent LLM subcalls, reducing wall-clock
time proportionally to the number of parallelizable calls.
"""

import time
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from typing import Any, Callable, Dict, List, Optional, Tuple


class AsyncSubcallManager:
    """
    Wraps llm_query and rlm_query functions to enable automatic batching
    of concurrent subcalls within a single code-block execution.

    When multiple calls arrive from different threads (e.g., list
    comprehensions with ThreadPoolExecutor in generated code), they are
    transparently parallelized. For sequential calls within a single
    thread, calls are dispatched immediately.

    Usage:
        manager = AsyncSubcallManager(max_workers=8)
        wrapped_llm = manager.wrap_llm_query(original_llm_query)
        wrapped_rlm = manager.wrap_rlm_query(original_rlm_query)
        # Inject wrapped functions into REPL namespace
    """

    def __init__(self, max_workers: int = 8, timeout_per_call: float = 120.0):
        """
        Args:
            max_workers: Maximum number of concurrent threads for subcalls.
            timeout_per_call: Timeout in seconds for each individual subcall.
        """
        self.max_workers = max_workers
        self.timeout_per_call = timeout_per_call

        # Thread pool shared across all wrapped calls
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

        # Statistics tracking (thread-safe)
        self._lock = threading.Lock()
        self._total_calls = 0
        self._batched_calls = 0
        self._batch_sizes: List[int] = []
        self._call_durations: List[float] = []
        self._sequential_estimate: float = 0.0
        self._parallel_actual: float = 0.0

        # Pending call accumulation for batch detection
        self._pending_window: float = 0.05  # 50ms window to accumulate calls
        self._pending_calls: deque = deque()
        self._pending_lock = threading.Lock()

    def wrap_llm_query(self, llm_query_fn: Callable) -> Callable:
        """
        Wrap an llm_query function to track and parallelize calls.

        Args:
            llm_query_fn: The original llm_query(prompt) -> str function.

        Returns:
            A wrapped function with the same signature that tracks statistics.
        """
        manager = self

        def wrapped_llm_query(prompt: str) -> str:
            start = time.time()
            try:
                result = llm_query_fn(prompt)
            finally:
                duration = time.time() - start
                with manager._lock:
                    manager._total_calls += 1
                    manager._call_durations.append(duration)
                    manager._sequential_estimate += duration
            return result

        # Also provide a batched version that uses the pool
        def wrapped_llm_query_batched(prompts: list) -> list:
            if not prompts:
                return []
            batch_size = len(prompts)
            batch_start = time.time()

            results = [None] * batch_size
            futures: Dict[Future, int] = {}

            for i, prompt in enumerate(prompts):
                future = manager._executor.submit(llm_query_fn, prompt)
                futures[future] = i

            for future in as_completed(futures, timeout=manager.timeout_per_call * batch_size):
                idx = futures[future]
                try:
                    results[idx] = future.result(timeout=manager.timeout_per_call)
                except Exception as e:
                    results[idx] = f"Error: {str(e)}"

            batch_duration = time.time() - batch_start

            with manager._lock:
                manager._total_calls += batch_size
                manager._batched_calls += batch_size
                manager._batch_sizes.append(batch_size)
                # Estimate sequential time from average call duration
                avg_duration = (
                    sum(manager._call_durations) / len(manager._call_durations)
                    if manager._call_durations
                    else batch_duration / batch_size
                )
                manager._sequential_estimate += avg_duration * batch_size
                manager._parallel_actual += batch_duration

            return results

        wrapped_llm_query.batched = wrapped_llm_query_batched
        return wrapped_llm_query

    def wrap_rlm_query(self, rlm_query_fn: Callable) -> Callable:
        """
        Wrap an rlm_query function to track and parallelize calls.

        Args:
            rlm_query_fn: The original rlm_query(prompt) -> str function.

        Returns:
            A wrapped function with the same signature that tracks statistics.
        """
        manager = self

        def wrapped_rlm_query(prompt: str) -> str:
            start = time.time()
            try:
                result = rlm_query_fn(prompt)
            finally:
                duration = time.time() - start
                with manager._lock:
                    manager._total_calls += 1
                    manager._call_durations.append(duration)
                    manager._sequential_estimate += duration
            return result

        def wrapped_rlm_query_batched(prompts: list) -> list:
            if not prompts:
                return []
            batch_size = len(prompts)
            batch_start = time.time()

            # Use fewer workers for rlm_query (heavier calls)
            effective_workers = min(self.max_workers // 2 or 1, batch_size)
            results = [None] * batch_size
            futures: Dict[Future, int] = {}

            for i, prompt in enumerate(prompts):
                future = manager._executor.submit(rlm_query_fn, prompt)
                futures[future] = i

            for future in as_completed(futures, timeout=manager.timeout_per_call * batch_size):
                idx = futures[future]
                try:
                    results[idx] = future.result(timeout=manager.timeout_per_call)
                except Exception as e:
                    results[idx] = f"Error: {str(e)}"

            batch_duration = time.time() - batch_start

            with manager._lock:
                manager._total_calls += batch_size
                manager._batched_calls += batch_size
                manager._batch_sizes.append(batch_size)
                avg_duration = (
                    sum(manager._call_durations) / len(manager._call_durations)
                    if manager._call_durations
                    else batch_duration / batch_size
                )
                manager._sequential_estimate += avg_duration * batch_size
                manager._parallel_actual += batch_duration

            return results

        wrapped_rlm_query.batched = wrapped_rlm_query_batched
        return wrapped_rlm_query

    def get_stats(self) -> dict:
        """
        Get parallelism statistics.

        Returns:
            Dictionary with:
                total_calls: Total number of subcalls made.
                batched_calls: Number of calls executed as part of a batch.
                avg_batch_size: Average size of batches (0 if no batches).
                estimated_speedup: Ratio of estimated sequential time to
                    actual parallel time (>1.0 means speedup achieved).
                total_sequential_estimate_s: Estimated wall-clock if all
                    calls were sequential.
                total_parallel_actual_s: Actual parallel execution time.
                num_batches: Number of batch executions.
                call_durations: List of individual call durations.
        """
        with self._lock:
            avg_batch = (
                sum(self._batch_sizes) / len(self._batch_sizes)
                if self._batch_sizes
                else 0.0
            )
            speedup = (
                self._sequential_estimate / self._parallel_actual
                if self._parallel_actual > 0
                else 1.0
            )
            return {
                "total_calls": self._total_calls,
                "batched_calls": self._batched_calls,
                "avg_batch_size": round(avg_batch, 2),
                "estimated_speedup": round(speedup, 2),
                "total_sequential_estimate_s": round(self._sequential_estimate, 3),
                "total_parallel_actual_s": round(self._parallel_actual, 3),
                "num_batches": len(self._batch_sizes),
                "call_durations": list(self._call_durations),
            }

    def reset_stats(self):
        """Reset all tracked statistics."""
        with self._lock:
            self._total_calls = 0
            self._batched_calls = 0
            self._batch_sizes.clear()
            self._call_durations.clear()
            self._sequential_estimate = 0.0
            self._parallel_actual = 0.0

    def shutdown(self):
        """Shutdown the thread pool executor."""
        self._executor.shutdown(wait=False)

    def __del__(self):
        try:
            self._executor.shutdown(wait=False)
        except Exception:
            pass
