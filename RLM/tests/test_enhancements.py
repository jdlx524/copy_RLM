"""
Tests for RLM systems enhancements.

Tests PromptIndexer, BudgetController, AsyncSubcallManager,
TraceAnalyzer, and EnhancedRLM.
"""

import sys
import os
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlm.enhancements.prompt_indexer import PromptIndexer
from rlm.enhancements.budget_controller import BudgetController
from rlm.enhancements.async_subcalls import AsyncSubcallManager
from rlm.enhancements.trace_analyzer import (
    TraceAnalyzer,
    TraceReport,
    _simple_similarity,
    _extract_queries_from_code,
)
from rlm.core.types import (
    RLMChatCompletion,
    RLMIteration,
    RLMMetadata,
    CodeBlock,
    REPLResult,
    UsageSummary,
    ModelUsage,
)


# ---------------------------------------------------------------------------
# Test PromptIndexer
# ---------------------------------------------------------------------------

class TestPromptIndexer(unittest.TestCase):

    def test_build_index(self):
        """Indexing a context should populate internal state."""
        indexer = PromptIndexer(chunk_size=100, overlap=20)
        context = "The quick brown fox jumps over the lazy dog. " * 20
        indexer.index(context)

        self.assertTrue(indexer._indexed)
        self.assertGreater(len(indexer._chunks), 0)
        self.assertGreater(len(indexer._idf), 0)

    def test_search_returns_relevant_chunks(self):
        """Searching for a term should return chunks containing that term."""
        indexer = PromptIndexer(chunk_size=200, overlap=50)
        context = (
            "Section A: Python is a programming language used for data science. " * 5
            + "Section B: The weather forecast predicts rain tomorrow. " * 5
            + "Section C: Machine learning models require training data. " * 5
        )
        indexer.index(context)
        results = indexer.search("Python programming language", top_k=3)

        self.assertGreater(len(results), 0)
        # The top result should contain "Python"
        top_chunk, top_score = results[0]
        self.assertIn("Python", top_chunk)
        self.assertGreater(top_score, 0)

    def test_search_with_metadata_returns_offsets(self):
        """Metadata search should expose chunk ids and original offsets."""
        indexer = PromptIndexer(chunk_size=80, overlap=10)
        context = "Header. " + ("Important fact lives here. " * 10) + "Footer."
        indexer.index(context)

        results = indexer.search_with_metadata("important fact", top_k=2)
        self.assertGreater(len(results), 0)
        top = results[0]
        self.assertIn("chunk_id", top)
        self.assertIn("start", top)
        self.assertIn("end", top)
        self.assertIn("chunk", top)
        self.assertIn("score", top)
        self.assertGreaterEqual(top["start"], 0)
        self.assertGreater(top["end"], top["start"])
        self.assertIn("Important", top["chunk"])

    def test_search_empty_query(self):
        """Empty query should return no results."""
        indexer = PromptIndexer(chunk_size=100)
        indexer.index("Some context text here.")
        results = indexer.search("")
        self.assertEqual(len(results), 0)

    def test_search_before_indexing(self):
        """Searching before indexing should return empty results."""
        indexer = PromptIndexer()
        results = indexer.search("anything")
        self.assertEqual(len(results), 0)

    def test_empty_context(self):
        """Indexing empty context should not crash."""
        indexer = PromptIndexer()
        indexer.index("")
        self.assertTrue(indexer._indexed)
        results = indexer.search("anything")
        self.assertEqual(len(results), 0)

    def test_stats(self):
        """stats() should return expected keys."""
        indexer = PromptIndexer(chunk_size=100, overlap=20)
        indexer.index("Hello world " * 50)
        stats = indexer.stats()

        self.assertIn("num_chunks", stats)
        self.assertIn("avg_chunk_size", stats)
        self.assertIn("index_build_time", stats)
        self.assertIn("vocabulary_size", stats)
        self.assertIn("total_context_chars", stats)
        self.assertGreater(stats["num_chunks"], 0)

    def test_get_chunk(self):
        """get_chunk should return the correct chunk by index."""
        indexer = PromptIndexer(chunk_size=50, overlap=0)
        indexer.index("A" * 50 + "B" * 50)
        chunk0 = indexer.get_chunk(0)
        chunk1 = indexer.get_chunk(1)
        self.assertTrue(chunk0.startswith("A"))
        self.assertTrue(chunk1.startswith("B"))

    def test_get_chunk_out_of_range(self):
        """get_chunk with invalid index should raise IndexError."""
        indexer = PromptIndexer(chunk_size=100)
        indexer.index("short text")
        with self.assertRaises(IndexError):
            indexer.get_chunk(999)

    def test_repl_function(self):
        """get_repl_function should return a callable that searches."""
        indexer = PromptIndexer(chunk_size=200, overlap=50)
        context = "Important fact: the secret code is ALPHA-7749. " * 10
        indexer.index(context)

        search_fn = indexer.get_repl_function()
        result = search_fn("secret code ALPHA")
        self.assertIsInstance(result, str)
        self.assertIn("ALPHA-7749", result)
        self.assertIn("score", result.lower())
        self.assertIn("chunk_id", result)
        self.assertIn("chars:", result)

    def test_repl_function_no_results(self):
        """REPL function should return a message when nothing is found."""
        indexer = PromptIndexer(chunk_size=100)
        indexer.index("Hello world")
        search_fn = indexer.get_repl_function()
        result = search_fn("zzznonexistenttermzzz")
        self.assertIn("No relevant chunks", result)

    def test_overlapping_chunks(self):
        """Overlapping chunks should share content at boundaries."""
        indexer = PromptIndexer(chunk_size=100, overlap=30)
        text = "ABCDE" * 50  # 250 chars
        indexer.index(text)
        # With overlap=30 and chunk_size=100, step=70
        # Chunks should overlap
        self.assertGreater(len(indexer._chunks), 2)

    def test_top_k_limits_results(self):
        """Search should return at most top_k results."""
        indexer = PromptIndexer(chunk_size=50, overlap=0)
        indexer.index("hello world " * 100)
        results = indexer.search("hello", top_k=2)
        self.assertLessEqual(len(results), 2)


# ---------------------------------------------------------------------------
# Test BudgetController
# ---------------------------------------------------------------------------

class TestBudgetController(unittest.TestCase):

    def test_budget_tracking(self):
        """Recording iterations should update totals."""
        bc = BudgetController(max_tokens=10000)
        bc.record_iteration(tokens=500, time_s=1.0, cost=0.01, depth=0)
        bc.record_iteration(tokens=300, time_s=0.5, cost=0.005, depth=0)

        self.assertEqual(bc._total_tokens, 800)
        self.assertAlmostEqual(bc._total_cost, 0.015)
        self.assertEqual(bc._total_calls, 2)
        self.assertEqual(len(bc._records), 2)

    def test_should_continue_with_budget(self):
        """Should return 'continue' when plenty of budget remains."""
        bc = BudgetController(max_tokens=10000)
        bc.record_iteration(tokens=100, time_s=0.1, cost=0.0, depth=0)
        action = bc.should_continue(current_depth=0)
        self.assertEqual(action, "continue")

    def test_should_force_answer_near_budget(self):
        """Should return 'force_answer' when <10% budget remains."""
        bc = BudgetController(max_tokens=1000)
        bc.record_iteration(tokens=920, time_s=1.0, cost=0.0, depth=0)
        action = bc.should_continue(current_depth=0)
        self.assertEqual(action, "force_answer")

    def test_should_terminate_low_budget(self):
        """Should return 'terminate' when <25% budget remains."""
        bc = BudgetController(max_tokens=1000)
        bc.record_iteration(tokens=800, time_s=1.0, cost=0.0, depth=0)
        action = bc.should_continue(current_depth=0)
        self.assertEqual(action, "terminate")

    def test_unlimited_budget(self):
        """With no budgets set, should always continue."""
        bc = BudgetController()
        bc.record_iteration(tokens=999999, time_s=9999, cost=999, depth=0)
        action = bc.should_continue(current_depth=0)
        self.assertEqual(action, "continue")

    def test_remaining_fraction_full(self):
        """Remaining fraction should be 1.0 at start."""
        bc = BudgetController(max_tokens=1000)
        self.assertAlmostEqual(bc.remaining_fraction(), 1.0)

    def test_remaining_fraction_half(self):
        """Remaining fraction should be 0.5 after using half."""
        bc = BudgetController(max_tokens=1000)
        bc.record_iteration(tokens=500, time_s=0.0, cost=0.0, depth=0)
        self.assertAlmostEqual(bc.remaining_fraction(), 0.5)

    def test_remaining_fraction_unlimited(self):
        """Remaining fraction should be 1.0 when no limits set."""
        bc = BudgetController()
        self.assertAlmostEqual(bc.remaining_fraction(), 1.0)

    def test_estimate_remaining_iterations(self):
        """Should estimate based on average consumption."""
        bc = BudgetController(max_tokens=1000)
        bc.record_iteration(tokens=100, time_s=1.0, cost=0.0, depth=0)
        bc.record_iteration(tokens=100, time_s=1.0, cost=0.0, depth=0)
        estimate = bc.estimate_remaining_iterations()
        # Used 200 of 1000, avg 100/iter -> ~8 remaining
        self.assertEqual(estimate, 8)

    def test_budget_report(self):
        """get_budget_report should return expected keys."""
        bc = BudgetController(max_tokens=5000, max_calls=10)
        bc.record_iteration(tokens=100, time_s=0.5, cost=0.01, depth=0)
        report = bc.get_budget_report()

        self.assertIn("total_tokens", report)
        self.assertIn("total_calls", report)
        self.assertIn("remaining_fraction", report)
        self.assertIn("budgets", report)
        self.assertIn("tokens", report["budgets"])
        self.assertIn("calls", report["budgets"])

    def test_reset(self):
        """reset() should clear all tracking state."""
        bc = BudgetController(max_tokens=1000)
        bc.record_iteration(tokens=500, time_s=1.0, cost=0.01, depth=0)
        bc.reset()
        self.assertEqual(bc._total_tokens, 0)
        self.assertEqual(bc._total_calls, 0)
        self.assertEqual(len(bc._records), 0)

    def test_multiple_budget_dimensions(self):
        """Tightest budget should determine remaining fraction."""
        bc = BudgetController(max_tokens=10000, max_calls=2)
        bc.record_iteration(tokens=100, time_s=0.1, cost=0.0, depth=0)
        # Tokens: 9900/10000 = 99% remaining
        # Calls: 1/2 = 50% remaining
        frac = bc.remaining_fraction()
        self.assertAlmostEqual(frac, 0.5)

    def test_diminishing_returns_not_triggered_early(self):
        """Diminishing returns should not trigger with few iterations."""
        bc = BudgetController(max_tokens=100000)
        bc.record_iteration(tokens=100, time_s=1.0, cost=0.0, depth=0)
        self.assertFalse(bc._has_diminishing_returns(0))


# ---------------------------------------------------------------------------
# Test AsyncSubcallManager
# ---------------------------------------------------------------------------

class TestAsyncSubcallManager(unittest.TestCase):

    def test_wrap_llm_query(self):
        """Wrapped function should still return correct results."""
        manager = AsyncSubcallManager(max_workers=4)
        original_fn = lambda prompt: f"response to: {prompt}"
        wrapped = manager.wrap_llm_query(original_fn)

        result = wrapped("test prompt")
        self.assertEqual(result, "response to: test prompt")
        manager.shutdown()

    def test_parallel_execution_batched(self):
        """Batched execution should process all prompts."""
        manager = AsyncSubcallManager(max_workers=4)
        original_fn = lambda prompt: f"answer: {prompt}"
        wrapped = manager.wrap_llm_query(original_fn)

        prompts = ["q1", "q2", "q3", "q4"]
        results = wrapped.batched(prompts)

        self.assertEqual(len(results), 4)
        for i, r in enumerate(results):
            self.assertEqual(r, f"answer: q{i+1}")
        manager.shutdown()

    def test_batched_empty_list(self):
        """Batched with empty list should return empty list."""
        manager = AsyncSubcallManager(max_workers=2)
        wrapped = manager.wrap_llm_query(lambda p: p)
        results = wrapped.batched([])
        self.assertEqual(results, [])
        manager.shutdown()

    def test_wrap_rlm_query(self):
        """Wrapped rlm_query should work correctly."""
        manager = AsyncSubcallManager(max_workers=2)
        original_fn = lambda prompt: f"rlm: {prompt}"
        wrapped = manager.wrap_rlm_query(original_fn)

        result = wrapped("test")
        self.assertEqual(result, "rlm: test")
        manager.shutdown()

    def test_rlm_query_batched(self):
        """Batched rlm_query should handle multiple prompts."""
        manager = AsyncSubcallManager(max_workers=2)
        wrapped = manager.wrap_rlm_query(lambda p: f"r:{p}")

        results = wrapped.batched(["a", "b"])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0], "r:a")
        self.assertEqual(results[1], "r:b")
        manager.shutdown()

    def test_stats_tracking(self):
        """Stats should track call counts."""
        manager = AsyncSubcallManager(max_workers=2)
        wrapped = manager.wrap_llm_query(lambda p: p)

        wrapped("call1")
        wrapped("call2")
        stats = manager.get_stats()

        self.assertEqual(stats["total_calls"], 2)
        self.assertEqual(len(stats["call_durations"]), 2)
        manager.shutdown()

    def test_stats_batched_tracking(self):
        """Batched calls should be tracked in stats."""
        manager = AsyncSubcallManager(max_workers=4)
        wrapped = manager.wrap_llm_query(lambda p: p)

        wrapped.batched(["a", "b", "c"])
        stats = manager.get_stats()

        self.assertEqual(stats["total_calls"], 3)
        self.assertEqual(stats["batched_calls"], 3)
        self.assertEqual(stats["num_batches"], 1)
        manager.shutdown()

    def test_reset_stats(self):
        """reset_stats should clear all counters."""
        manager = AsyncSubcallManager(max_workers=2)
        wrapped = manager.wrap_llm_query(lambda p: p)
        wrapped("test")
        manager.reset_stats()

        stats = manager.get_stats()
        self.assertEqual(stats["total_calls"], 0)
        self.assertEqual(len(stats["call_durations"]), 0)
        manager.shutdown()

    def test_error_handling_in_batch(self):
        """Batched calls should handle errors gracefully."""
        def failing_fn(prompt):
            if prompt == "fail":
                raise ValueError("intentional error")
            return prompt

        manager = AsyncSubcallManager(max_workers=2)
        wrapped = manager.wrap_llm_query(failing_fn)

        results = wrapped.batched(["ok", "fail", "ok2"])
        self.assertEqual(results[0], "ok")
        self.assertIn("Error", results[1])
        self.assertEqual(results[2], "ok2")
        manager.shutdown()


# ---------------------------------------------------------------------------
# Test TraceAnalyzer
# ---------------------------------------------------------------------------

def _make_mock_trace(
    iterations_data=None,
    success=True,
    execution_time=5.0,
):
    """Create a mock RLMChatCompletion for testing TraceAnalyzer."""
    if iterations_data is None:
        iterations_data = []

    iterations = []
    for i, data in enumerate(iterations_data):
        code_blocks = []
        for code, stdout, stderr, error, rlm_calls in data.get("blocks", []):
            repl_result = REPLResult(
                stdout=stdout,
                stderr=stderr,
                error=error,
                rlm_calls=rlm_calls,
            )
            code_blocks.append(CodeBlock(code=code, result=repl_result))

        usage = ModelUsage(
            prompt_tokens=data.get("prompt_tokens", 100),
            completion_tokens=data.get("completion_tokens", 50),
            total_tokens=data.get("total_tokens", 150),
        )
        iteration = RLMIteration(
            iteration=i,
            prompt_messages=[],
            response=data.get("response", ""),
            code_blocks=code_blocks,
            final_answer=data.get("final_answer", None),
            iteration_time=data.get("time", 1.0),
            usage=usage,
        )
        iterations.append(iteration)

    metadata = RLMMetadata(iterations=iterations, depth=0, model="test")

    return RLMChatCompletion(
        prompt="test prompt",
        root_prompt="test question",
        response="test answer",
        usage_summary=UsageSummary(total_tokens=sum(
            d.get("total_tokens", 150) for d in (iterations_data or [{}])
        )),
        execution_time=execution_time,
        metadata=metadata,
        success=success,
        num_iterations=len(iterations),
    )


class TestTraceAnalyzer(unittest.TestCase):

    def test_analyze_empty_trace(self):
        """Should handle a trace with no iterations."""
        trace = _make_mock_trace(iterations_data=[])
        analyzer = TraceAnalyzer()
        report = analyzer.analyze(trace)
        self.assertEqual(report.total_iterations, 0)
        self.assertGreater(len(report.optimization_suggestions), 0)

    def test_analyze_productive_iterations(self):
        """Should correctly classify productive iterations."""
        data = [
            {
                "blocks": [
                    ("print(len(context))", "1000\n", "", False, 0),
                ],
                "total_tokens": 200,
            },
            {
                "blocks": [
                    ('result = llm_query("summarize")', "summary text\n", "", False, 1),
                ],
                "total_tokens": 300,
            },
            {
                "final_answer": "the answer",
                "blocks": [],
                "total_tokens": 100,
            },
        ]
        trace = _make_mock_trace(iterations_data=data)
        analyzer = TraceAnalyzer()
        report = analyzer.analyze(trace)

        self.assertEqual(report.total_iterations, 3)
        self.assertGreater(len(report.productive_iterations), 0)
        self.assertTrue(report.answer_found)

    def test_analyze_error_iterations(self):
        """Should classify error iterations as wasted."""
        data = [
            {
                "blocks": [
                    ("x = 1/0", "", "ZeroDivisionError", True, 0),
                ],
                "total_tokens": 150,
            },
        ]
        trace = _make_mock_trace(iterations_data=data, success=False)
        analyzer = TraceAnalyzer()
        report = analyzer.analyze(trace)

        self.assertIn(0, report.error_iterations)
        self.assertIn(0, report.wasted_iterations)
        self.assertGreater(report.token_breakdown["errors"], 0)

    def test_analyze_no_answer(self):
        """Should suggest increasing iterations if no answer found."""
        trace = _make_mock_trace(
            iterations_data=[{"blocks": [], "total_tokens": 100}],
            success=False,
        )
        analyzer = TraceAnalyzer()
        report = analyzer.analyze(trace)
        self.assertFalse(report.answer_found)
        # Should suggest increasing max_iterations
        suggestions_text = " ".join(report.optimization_suggestions)
        self.assertIn("answer", suggestions_text.lower())

    def test_compare_traces(self):
        """compare_traces should produce a ComparisonReport."""
        traces = [
            _make_mock_trace(
                iterations_data=[{"blocks": [], "final_answer": "a", "total_tokens": 100}],
                success=True, execution_time=1.0,
            ),
            _make_mock_trace(
                iterations_data=[{"blocks": [], "final_answer": "b", "total_tokens": 200}],
                success=True, execution_time=2.0,
            ),
        ]
        analyzer = TraceAnalyzer()
        comparison = analyzer.compare_traces(traces)

        self.assertEqual(comparison.num_traces, 2)
        self.assertAlmostEqual(comparison.success_rate, 1.0)
        self.assertEqual(len(comparison.trace_summaries), 2)

    def test_simple_similarity(self):
        """_simple_similarity should compute Jaccard similarity."""
        self.assertAlmostEqual(_simple_similarity("a b c", "a b c"), 1.0)
        self.assertAlmostEqual(_simple_similarity("a b c", "d e f"), 0.0)
        sim = _simple_similarity("a b c d", "a b e f")
        self.assertGreater(sim, 0.0)
        self.assertLess(sim, 1.0)

    def test_simple_similarity_empty(self):
        self.assertAlmostEqual(_simple_similarity("", "hello"), 0.0)
        self.assertAlmostEqual(_simple_similarity("", ""), 0.0)

    def test_extract_queries_from_code(self):
        """Should extract llm_query and rlm_query calls."""
        code = '''
result = llm_query("What is the meaning?")
other = rlm_query("Deep analysis needed")
'''
        queries = _extract_queries_from_code(code)
        self.assertGreaterEqual(len(queries), 2)


# ---------------------------------------------------------------------------
# Test EnhancedRLM (construction only - full integration requires LLM)
# ---------------------------------------------------------------------------

class TestEnhancedRLM(unittest.TestCase):

    def test_create_with_all_enhancements(self):
        """Should create without errors with all enhancements enabled."""
        from rlm.enhancements.enhanced_rlm import EnhancedRLM
        from rlm.core.types import RLMConfig
        from rlm.clients.base_lm import BaseLM

        class DummyLLM(BaseLM):
            def completion(self, messages, temperature=0.0, max_tokens=None):
                self._update_usage(10, 5)
                return "FINAL(test)"

        config = RLMConfig(
            backend="openai", model_name="test",
            max_iterations=2, max_depth=1, verbose=False,
        )
        rlm = EnhancedRLM(
            config=config, client=DummyLLM("test"),
            enable_indexing=True, enable_budget=True,
            enable_async=True, enable_tracing=True,
        )
        self.assertTrue(rlm._enable_indexing)
        self.assertTrue(rlm._enable_budget)
        self.assertTrue(rlm._enable_async)
        self.assertTrue(rlm._enable_tracing)
        self.assertIsNotNone(rlm._indexer)
        self.assertIsNotNone(rlm._budget)
        self.assertIsNotNone(rlm._async_manager)
        self.assertIsNotNone(rlm._trace_analyzer)

    def test_create_with_no_enhancements(self):
        """Should create without errors with all enhancements disabled."""
        from rlm.enhancements.enhanced_rlm import EnhancedRLM
        from rlm.core.types import RLMConfig
        from rlm.clients.base_lm import BaseLM

        class DummyLLM(BaseLM):
            def completion(self, messages, temperature=0.0, max_tokens=None):
                self._update_usage(10, 5)
                return "FINAL(test)"

        config = RLMConfig(
            backend="openai", model_name="test",
            max_iterations=2, max_depth=1, verbose=False,
        )
        rlm = EnhancedRLM(
            config=config, client=DummyLLM("test"),
            enable_indexing=False, enable_budget=False,
            enable_async=False, enable_tracing=False,
        )
        self.assertFalse(rlm._enable_indexing)
        self.assertFalse(rlm._enable_budget)
        self.assertFalse(rlm._enable_async)
        self.assertFalse(rlm._enable_tracing)
        self.assertIsNone(rlm._indexer)
        self.assertIsNone(rlm._budget)
        self.assertIsNone(rlm._async_manager)
        self.assertIsNone(rlm._trace_analyzer)

    def test_enhancement_report_structure(self):
        """get_enhancement_report should return expected keys."""
        from rlm.enhancements.enhanced_rlm import EnhancedRLM
        from rlm.core.types import RLMConfig
        from rlm.clients.base_lm import BaseLM

        class DummyLLM(BaseLM):
            def completion(self, messages, temperature=0.0, max_tokens=None):
                self._update_usage(10, 5)
                return "FINAL(test)"

        config = RLMConfig(
            backend="openai", model_name="test",
            max_iterations=2, verbose=False,
        )
        rlm = EnhancedRLM(
            config=config, client=DummyLLM("test"),
            enable_indexing=True, enable_budget=True,
            enable_async=True, enable_tracing=True,
        )
        report = rlm.get_enhancement_report()

        self.assertIn("enhancements_enabled", report)
        self.assertIn("async_subcalls", report["enhancements_enabled"])
        self.assertIn("budget_controller", report["enhancements_enabled"])
        self.assertIn("prompt_indexer", report["enhancements_enabled"])
        self.assertIn("trace_analyzer", report["enhancements_enabled"])

    def test_selective_enhancements(self):
        """Should only create components for enabled enhancements."""
        from rlm.enhancements.enhanced_rlm import EnhancedRLM
        from rlm.core.types import RLMConfig
        from rlm.clients.base_lm import BaseLM

        class DummyLLM(BaseLM):
            def completion(self, messages, temperature=0.0, max_tokens=None):
                self._update_usage(10, 5)
                return "FINAL(test)"

        config = RLMConfig(
            backend="openai", model_name="test",
            max_iterations=2, verbose=False,
        )
        rlm = EnhancedRLM(
            config=config, client=DummyLLM("test"),
            enable_indexing=True, enable_budget=False,
            enable_async=False, enable_tracing=True,
        )
        self.assertIsNotNone(rlm._indexer)
        self.assertIsNone(rlm._budget)
        self.assertIsNone(rlm._async_manager)
        self.assertIsNotNone(rlm._trace_analyzer)

        report = rlm.get_enhancement_report()
        self.assertIn("prompt_indexer", report["enhancements_enabled"])
        self.assertIn("trace_analyzer", report["enhancements_enabled"])
        self.assertNotIn("async_subcalls", report["enhancements_enabled"])
        self.assertNotIn("budget_controller", report["enhancements_enabled"])

    def test_retrieval_guidance_for_exact_questions(self):
        """EnhancedRLM should emit indexed retrieval guidance for exact tasks."""
        from rlm.enhancements.enhanced_rlm import EnhancedRLM
        from rlm.core.types import RLMConfig
        from rlm.clients.base_lm import BaseLM

        class DummyLLM(BaseLM):
            def completion(self, messages, temperature=0.0, max_tokens=None):
                self._update_usage(10, 5)
                return "FINAL(test)"

        config = RLMConfig(
            backend="openai", model_name="test",
            max_iterations=2, verbose=False,
        )
        rlm = EnhancedRLM(
            config=config, client=DummyLLM("test"),
            enable_indexing=True, enable_budget=False,
            enable_async=False, enable_tracing=False,
        )

        guidance = rlm._build_retrieval_guidance(
            "A short context with a verification code ABC-123.",
            "What is the exact verification code?",
        )

        self.assertIsNotNone(guidance)
        self.assertIn("search_context()", guidance)
        self.assertIn("exact retrieval question", guidance)
        self.assertIn("NOT FOUND", guidance)

    def test_completion_passes_context_length_hint(self):
        """EnhancedRLM should preserve the short-context prompt hint."""
        from rlm.enhancements.enhanced_rlm import EnhancedRLM
        from rlm.core.types import RLMConfig
        from rlm.clients.base_lm import BaseLM

        class CapturingLLM(BaseLM):
            def __init__(self):
                super().__init__("test")
                self.last_messages = None

            def completion(self, messages, temperature=0.0, max_tokens=None):
                self.last_messages = messages
                self._update_usage(10, 5)
                return "FINAL(test)"

        client = CapturingLLM()
        config = RLMConfig(
            backend="openai", model_name="test",
            max_iterations=2, verbose=False,
        )
        rlm = EnhancedRLM(
            config=config, client=client,
            enable_indexing=True, enable_budget=False,
            enable_async=False, enable_tracing=False,
        )
        rlm.completion(
            "Short context with a verification code HOTEL-8871-SIER.",
            "What is the verification code?",
        )

        self.assertIsNotNone(client.last_messages)
        final_user_message = client.last_messages[-1]["content"]
        system_message = client.last_messages[0]["content"]
        self.assertIn("The context is only", final_user_message)
        self.assertIn("Indexed Retrieval Guidance", system_message)
        self.assertIn("Prefetched Index Hits", system_message)
        self.assertIn("chunk_id=", system_message)

    def test_retrieval_nudge_detects_repeated_local_probes(self):
        """EnhancedRLM should detect when indexing is available but unused."""
        from rlm.enhancements.enhanced_rlm import EnhancedRLM
        from rlm.core.types import RLMConfig
        from rlm.clients.base_lm import BaseLM

        class DummyLLM(BaseLM):
            def completion(self, messages, temperature=0.0, max_tokens=None):
                self._update_usage(10, 5)
                return "FINAL(test)"

        config = RLMConfig(
            backend="openai", model_name="test",
            max_iterations=2, verbose=False,
        )
        rlm = EnhancedRLM(
            config=config, client=DummyLLM("test"),
            enable_indexing=True, enable_budget=False,
            enable_async=False, enable_tracing=False,
        )
        trace = _make_mock_trace(iterations_data=[
            {
                "blocks": [("snippet = slice_context(0, 200)", "abc", "", False, 0)],
            },
            {
                "blocks": [("matches = find_in_context('verification code')", "[(10, 'verification code')]", "", False, 0)],
            },
        ])

        self.assertTrue(rlm._needs_retrieval_nudge(trace.metadata.iterations, 0))

    def test_prefetched_index_hits_include_offsets(self):
        """Pre-fetched hits should expose chunk ids and char offsets."""
        from rlm.enhancements.enhanced_rlm import EnhancedRLM
        from rlm.core.types import RLMConfig
        from rlm.clients.base_lm import BaseLM

        class DummyLLM(BaseLM):
            def completion(self, messages, temperature=0.0, max_tokens=None):
                self._update_usage(10, 5)
                return "FINAL(test)"

        config = RLMConfig(
            backend="openai", model_name="test",
            max_iterations=10, verbose=False,
        )
        rlm = EnhancedRLM(
            config=config, client=DummyLLM("test"),
            enable_indexing=True, enable_budget=False,
            enable_async=False, enable_tracing=False,
        )
        rlm._indexer.index(
            "Noise. " * 20 + "The secret verification code is HOTEL-8871-SIER. " + "Noise. " * 20
        )
        hits = rlm._build_prefetched_index_hits("What is the verification code?")

        self.assertIsNotNone(hits)
        self.assertIn("chunk_id=", hits)
        self.assertIn("chars=", hits)
        self.assertIn("HOTEL-8871-SIER", hits)

    def test_budget_defaults_to_capped_calls(self):
        """EnhancedRLM should enforce a finite default max_calls budget."""
        from rlm.enhancements.enhanced_rlm import EnhancedRLM
        from rlm.core.types import RLMConfig
        from rlm.clients.base_lm import BaseLM

        class DummyLLM(BaseLM):
            def completion(self, messages, temperature=0.0, max_tokens=None):
                self._update_usage(10, 5)
                return "FINAL(test)"

        config = RLMConfig(
            backend="openai", model_name="test",
            max_iterations=30, verbose=False,
        )
        rlm = EnhancedRLM(
            config=config, client=DummyLLM("test"),
            enable_indexing=False, enable_budget=True,
            enable_async=False, enable_tracing=False,
        )

        self.assertIsNotNone(rlm._budget)
        self.assertEqual(rlm._budget.max_calls, 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
