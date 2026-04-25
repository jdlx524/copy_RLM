"""
Tests for the RLM tracing and replay system.

Tests each component:
1. TraceRecorder - event recording and trace generation
2. ExecutionTrace - save/load roundtrip serialization
3. TraceReplayer - replay with mock trace
4. TraceVisualizer - visualization methods don't crash
"""

import sys
import os
import json
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlm.tracing.recorder import TraceRecorder, TraceEvent, ExecutionTrace
from rlm.tracing.replayer import TraceReplayer, ReplayResult
from rlm.tracing.visualizer import TraceVisualizer
from rlm.core.types import RLMConfig
from rlm.clients.base_lm import BaseLM, ModelUsage
from rlm.core.rlm import RLM


# ─────────────────────────────────────────
# Test TraceRecorder
# ─────────────────────────────────────────

class TestTraceRecorder(unittest.TestCase):

    def test_start_and_finish(self):
        """Recorder should produce a valid trace after start/finish."""
        recorder = TraceRecorder()
        recorder.start("test-001", {"model": "mock"}, "What is 2+2?", "context data")
        trace = recorder.finish("4", total_tokens=100)

        self.assertEqual(trace.session_id, "test-001")
        self.assertEqual(trace.root_prompt, "What is 2+2?")
        self.assertEqual(trace.final_answer, "4")
        self.assertEqual(trace.total_tokens, 100)
        self.assertGreater(trace.context_length, 0)
        self.assertEqual(len(trace.context_hash), 64)  # SHA256 hex length

    def test_record_llm_call(self):
        """record_llm_call should append an llm_call event."""
        recorder = TraceRecorder()
        recorder.start("test-002", {}, "prompt", "ctx")

        recorder.record_llm_call(
            depth=0, iteration=0,
            messages=[{"role": "user", "content": "hello"}],
            response="world",
            usage={"total_tokens": 50},
            duration=0.5,
        )

        trace = recorder.finish(None, total_tokens=50)
        self.assertEqual(len(trace.events), 1)
        self.assertEqual(trace.events[0].event_type, "llm_call")
        self.assertEqual(trace.events[0].depth, 0)
        self.assertEqual(trace.events[0].iteration, 0)
        self.assertAlmostEqual(trace.events[0].duration, 0.5)
        self.assertEqual(trace.events[0].data["response"], "world")

    def test_record_code_exec(self):
        """record_code_exec should append a code_exec event."""
        recorder = TraceRecorder()
        recorder.start("test-003", {}, "prompt", "ctx")

        recorder.record_code_exec(
            depth=0, iteration=1,
            code="print('hello')",
            stdout="hello\n",
            stderr="",
            duration=0.01,
            error=False,
        )

        trace = recorder.finish(None, total_tokens=0)
        self.assertEqual(len(trace.events), 1)
        self.assertEqual(trace.events[0].event_type, "code_exec")
        self.assertEqual(trace.events[0].data["code"], "print('hello')")
        self.assertEqual(trace.events[0].data["stdout"], "hello\n")
        self.assertFalse(trace.events[0].data["error"])

    def test_record_subcall(self):
        """Subcall start/end should be recorded with correct data."""
        recorder = TraceRecorder()
        recorder.start("test-004", {}, "prompt", "ctx")

        recorder.record_subcall_start(0, 2, "Analyze section 1...")
        recorder.record_subcall_end(0, 2, "The answer is X", tokens=200)

        trace = recorder.finish(None, total_tokens=200)
        self.assertEqual(len(trace.events), 2)
        self.assertEqual(trace.events[0].event_type, "subcall_start")
        self.assertEqual(trace.events[1].event_type, "subcall_end")
        self.assertEqual(trace.events[1].data["tokens"], 200)

    def test_record_final_answer(self):
        """record_final_answer should append a final_answer event."""
        recorder = TraceRecorder()
        recorder.start("test-005", {}, "prompt", "ctx")

        recorder.record_final_answer(0, 3, "42")

        trace = recorder.finish("42", total_tokens=100)
        self.assertEqual(len(trace.events), 1)
        self.assertEqual(trace.events[0].event_type, "final_answer")
        self.assertEqual(trace.events[0].data["answer"], "42")

    def test_record_budget_check(self):
        """record_budget_check should append a budget_check event."""
        recorder = TraceRecorder()
        recorder.start("test-006", {}, "prompt", "ctx")

        recorder.record_budget_check(0, 5, "continue", {"tokens": 500, "time": 30.0})

        trace = recorder.finish(None, total_tokens=500)
        self.assertEqual(len(trace.events), 1)
        self.assertEqual(trace.events[0].event_type, "budget_check")
        self.assertEqual(trace.events[0].data["action"], "continue")

    def test_record_span_access(self):
        """record_span_access should append a span_access event."""
        recorder = TraceRecorder()
        recorder.start("test-007", {}, "prompt", "ctx")

        recorder.record_span_access(0, 0, 100, 500)

        trace = recorder.finish(None, total_tokens=0)
        self.assertEqual(len(trace.events), 1)
        self.assertEqual(trace.events[0].event_type, "span_access")
        self.assertEqual(trace.events[0].data["start"], 100)
        self.assertEqual(trace.events[0].data["end"], 500)
        self.assertEqual(trace.events[0].data["length"], 400)

    def test_no_recording_when_not_started(self):
        """Events should not be recorded if start() was never called."""
        recorder = TraceRecorder()
        recorder.record_llm_call(0, 0, [], "resp", {}, 0.1)
        # Should not raise, just silently skip
        self.assertFalse(recorder.is_recording)

    def test_multiple_events_ordering(self):
        """Events should maintain insertion order."""
        recorder = TraceRecorder()
        recorder.start("test-008", {}, "prompt", "ctx")

        recorder.record_llm_call(0, 0, [], "resp1", {}, 0.1)
        recorder.record_code_exec(0, 0, "x=1", "1", "", 0.01)
        recorder.record_llm_call(0, 1, [], "resp2", {}, 0.2)
        recorder.record_final_answer(0, 1, "done")

        trace = recorder.finish("done", total_tokens=150)
        self.assertEqual(len(trace.events), 4)
        types = [e.event_type for e in trace.events]
        self.assertEqual(types, ["llm_call", "code_exec", "llm_call", "final_answer"])

        # Timestamps should be monotonically increasing
        for i in range(1, len(trace.events)):
            self.assertGreaterEqual(
                trace.events[i].timestamp, trace.events[i - 1].timestamp
            )


# ─────────────────────────────────────────
# Test ExecutionTrace save/load
# ─────────────────────────────────────────

class TestExecutionTrace(unittest.TestCase):

    def _make_trace(self) -> ExecutionTrace:
        """Create a sample trace for testing."""
        events = [
            TraceEvent(
                timestamp=0.0, event_type="llm_call", depth=0, iteration=0,
                data={"response": "Let me check.\n```repl\nprint(len(context))\n```",
                      "response_length": 45, "usage": {"total_tokens": 80}},
                duration=0.5,
            ),
            TraceEvent(
                timestamp=0.5, event_type="code_exec", depth=0, iteration=0,
                data={"code": "print(len(context))", "stdout": "1000\n",
                      "stderr": "", "error": False},
                duration=0.01,
            ),
            TraceEvent(
                timestamp=1.0, event_type="llm_call", depth=0, iteration=1,
                data={"response": "FINAL(The context has 1000 characters)",
                      "response_length": 38, "usage": {"total_tokens": 60}},
                duration=0.3,
            ),
            TraceEvent(
                timestamp=1.3, event_type="final_answer", depth=0, iteration=1,
                data={"answer": "The context has 1000 characters"},
            ),
        ]
        return ExecutionTrace(
            session_id="roundtrip-001",
            config={"model": "mock", "max_depth": 1},
            events=events,
            root_prompt="How long is the context?",
            context_hash="abc123def456" * 5 + "abcd",  # 64 chars
            context_length=1000,
            final_answer="The context has 1000 characters",
            total_time=1.5,
            total_tokens=140,
        )

    def test_save_and_load_roundtrip(self):
        """Saving and loading a trace should produce identical data."""
        trace = self._make_trace()

        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            path = f.name

        try:
            trace.save(path)
            loaded = ExecutionTrace.load(path)

            self.assertEqual(loaded.session_id, trace.session_id)
            self.assertEqual(loaded.root_prompt, trace.root_prompt)
            self.assertEqual(loaded.context_hash, trace.context_hash)
            self.assertEqual(loaded.context_length, trace.context_length)
            self.assertEqual(loaded.final_answer, trace.final_answer)
            self.assertAlmostEqual(loaded.total_time, trace.total_time)
            self.assertEqual(loaded.total_tokens, trace.total_tokens)
            self.assertEqual(len(loaded.events), len(trace.events))

            for orig, loaded_evt in zip(trace.events, loaded.events):
                self.assertEqual(loaded_evt.event_type, orig.event_type)
                self.assertEqual(loaded_evt.depth, orig.depth)
                self.assertEqual(loaded_evt.iteration, orig.iteration)
                self.assertAlmostEqual(loaded_evt.timestamp, orig.timestamp)
                self.assertAlmostEqual(loaded_evt.duration, orig.duration)
                self.assertEqual(loaded_evt.data, orig.data)
        finally:
            os.unlink(path)

    def test_save_creates_valid_json(self):
        """Saved file should be valid JSON."""
        trace = self._make_trace()

        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            path = f.name

        try:
            trace.save(path)
            with open(path, 'r') as f:
                data = json.load(f)
            self.assertIn("session_id", data)
            self.assertIn("events", data)
            self.assertIsInstance(data["events"], list)
        finally:
            os.unlink(path)

    def test_get_events_by_type(self):
        """get_events_by_type should filter correctly."""
        trace = self._make_trace()
        llm_events = trace.get_events_by_type("llm_call")
        self.assertEqual(len(llm_events), 2)
        code_events = trace.get_events_by_type("code_exec")
        self.assertEqual(len(code_events), 1)

    def test_get_events_at_depth(self):
        """get_events_at_depth should filter correctly."""
        trace = self._make_trace()
        depth0 = trace.get_events_at_depth(0)
        self.assertEqual(len(depth0), 4)
        depth1 = trace.get_events_at_depth(1)
        self.assertEqual(len(depth1), 0)


# ─────────────────────────────────────────
# Test TraceReplayer
# ─────────────────────────────────────────

class TestTraceReplayer(unittest.TestCase):

    def _make_trace_with_code(self) -> ExecutionTrace:
        """Create a trace that includes code execution for replay."""
        events = [
            TraceEvent(
                timestamp=0.0, event_type="llm_call", depth=0, iteration=0,
                data={"response": "```repl\nprint(len(context))\n```",
                      "response_length": 30, "usage": {"total_tokens": 50}},
                duration=0.5,
            ),
            TraceEvent(
                timestamp=0.5, event_type="code_exec", depth=0, iteration=0,
                data={"code": "print(len(context))", "stdout": "50\n",
                      "stderr": "", "error": False},
                duration=0.01,
            ),
            TraceEvent(
                timestamp=1.0, event_type="llm_call", depth=0, iteration=1,
                data={"response": "FINAL(The context has 50 characters)",
                      "response_length": 35, "usage": {"total_tokens": 40}},
                duration=0.3,
            ),
            TraceEvent(
                timestamp=1.3, event_type="final_answer", depth=0, iteration=1,
                data={"answer": "The context has 50 characters"},
            ),
        ]
        return ExecutionTrace(
            session_id="replay-001",
            config={"model": "mock"},
            events=events,
            root_prompt="How long is the context?",
            context_hash="a" * 64,
            context_length=50,
            final_answer="The context has 50 characters",
            total_time=1.5,
            total_tokens=90,
        )

    def test_replay_basic(self):
        """Replayer should execute code and produce a result."""
        trace = self._make_trace_with_code()
        replayer = TraceReplayer(trace)

        # Use a context of exactly 50 chars so output matches
        context = "A" * 50
        result = replayer.replay(context, verbose=False)

        self.assertIsInstance(result, ReplayResult)
        self.assertGreater(result.events_replayed, 0)
        self.assertGreater(len(result.timeline), 0)

    def test_replay_code_match(self):
        """When context matches, code outputs should match original."""
        trace = self._make_trace_with_code()
        replayer = TraceReplayer(trace)

        # Context of exactly 50 chars => print(len(context)) => "50\n"
        context = "A" * 50
        result = replayer.replay(context, verbose=False)

        self.assertEqual(result.code_outputs_matched, 1)
        self.assertEqual(result.code_outputs_differed, 0)

    def test_replay_code_mismatch(self):
        """When context differs, code outputs should differ."""
        trace = self._make_trace_with_code()
        replayer = TraceReplayer(trace)

        # Different length context => output won't match "50\n"
        context = "A" * 100
        result = replayer.replay(context, verbose=False)

        self.assertEqual(result.code_outputs_differed, 1)

    def test_replay_final_answer(self):
        """Replayer should capture the final answer from events."""
        trace = self._make_trace_with_code()
        replayer = TraceReplayer(trace)

        context = "A" * 50
        result = replayer.replay(context, verbose=False)

        self.assertEqual(result.final_answer, "The context has 50 characters")
        self.assertTrue(result.matches_original)

    def test_get_timeline(self):
        """get_timeline should return structured entries for all events."""
        trace = self._make_trace_with_code()
        replayer = TraceReplayer(trace)
        timeline = replayer.get_timeline()

        self.assertEqual(len(timeline), 4)
        self.assertIn("event_type", timeline[0])
        self.assertIn("summary", timeline[0])
        self.assertIn("timestamp", timeline[0])

    def test_extract_llm_responses(self):
        """Replayer should extract LLM responses from trace."""
        trace = self._make_trace_with_code()
        replayer = TraceReplayer(trace)

        self.assertEqual(len(replayer._llm_responses), 2)
        self.assertIn("repl", replayer._llm_responses[0])

    def test_compare_with_live(self):
        """compare_with_live should produce a comparison dict."""
        trace = self._make_trace_with_code()
        replayer = TraceReplayer(trace)

        # Create a mock live result
        class MockLiveResult:
            response = "The context has 50 characters"
            usage_summary = type('U', (), {
                'total_tokens': 90,
            })()
            execution_time = 1.6
            num_iterations = 2

        comparison = replayer.compare_with_live(MockLiveResult())
        self.assertTrue(comparison["answers_match"])
        self.assertEqual(comparison["trace_tokens"], 90)
        self.assertEqual(comparison["live_tokens"], 90)


# ─────────────────────────────────────────
# Test TraceVisualizer
# ─────────────────────────────────────────

class TestTraceVisualizer(unittest.TestCase):

    def _make_trace(self) -> ExecutionTrace:
        """Create a sample trace for visualization testing."""
        events = [
            TraceEvent(
                timestamp=0.0, event_type="llm_call", depth=0, iteration=0,
                data={"response": "Let me check", "response_length": 12,
                      "usage": {"total_tokens": 80}},
                duration=0.5,
            ),
            TraceEvent(
                timestamp=0.5, event_type="code_exec", depth=0, iteration=0,
                data={"code": "print(len(context))", "stdout": "500\n",
                      "stderr": "", "error": False},
                duration=0.01,
            ),
            TraceEvent(
                timestamp=0.6, event_type="span_access", depth=0, iteration=0,
                data={"start": 0, "end": 100, "length": 100},
            ),
            TraceEvent(
                timestamp=0.7, event_type="span_access", depth=0, iteration=0,
                data={"start": 200, "end": 400, "length": 200},
            ),
            TraceEvent(
                timestamp=1.0, event_type="subcall_start", depth=0, iteration=1,
                data={"prompt_preview": "Analyze section 1..."},
            ),
            TraceEvent(
                timestamp=2.0, event_type="subcall_end", depth=0, iteration=1,
                data={"response_preview": "Section 1 says X", "tokens": 150},
            ),
            TraceEvent(
                timestamp=2.5, event_type="budget_check", depth=0, iteration=2,
                data={"action": "continue", "remaining": {"tokens": 500}},
            ),
            TraceEvent(
                timestamp=3.0, event_type="error", depth=0, iteration=2,
                data={"error_type": "ZeroDivisionError", "error_message": "division by zero"},
            ),
            TraceEvent(
                timestamp=3.5, event_type="final_answer", depth=0, iteration=3,
                data={"answer": "The answer is 42"},
            ),
        ]
        return ExecutionTrace(
            session_id="viz-001",
            config={"model": "mock", "max_depth": 2, "max_iterations": 10},
            events=events,
            root_prompt="What is the answer?",
            context_hash="b" * 64,
            context_length=500,
            final_answer="The answer is 42",
            total_time=3.5,
            total_tokens=300,
        )

    def test_print_timeline_no_crash(self):
        """print_timeline should not raise on a valid trace."""
        trace = self._make_trace()
        # Just verify it doesn't crash
        TraceVisualizer.print_timeline(trace)

    def test_print_token_breakdown_no_crash(self):
        """print_token_breakdown should not raise on a valid trace."""
        trace = self._make_trace()
        TraceVisualizer.print_token_breakdown(trace)

    def test_print_span_map_no_crash(self):
        """print_span_map should not raise on a valid trace."""
        trace = self._make_trace()
        TraceVisualizer.print_span_map(trace, context_length=500)

    def test_print_span_map_no_spans(self):
        """print_span_map should handle traces with no span events."""
        trace = ExecutionTrace(
            session_id="no-spans", config={}, events=[],
            root_prompt="test", context_hash="c" * 64,
            context_length=100,
        )
        TraceVisualizer.print_span_map(trace, context_length=100)

    def test_print_recursion_tree_no_crash(self):
        """print_recursion_tree should not raise on a valid trace."""
        trace = self._make_trace()
        TraceVisualizer.print_recursion_tree(trace)

    def test_print_summary_no_crash(self):
        """print_summary should not raise on a valid trace."""
        trace = self._make_trace()
        TraceVisualizer.print_summary(trace)

    def test_print_summary_empty_trace(self):
        """print_summary should handle an empty trace."""
        trace = ExecutionTrace(
            session_id="empty", config={}, events=[],
            root_prompt="test", context_hash="d" * 64,
            context_length=0,
        )
        TraceVisualizer.print_summary(trace)

    def test_export_html(self):
        """export_html should produce a valid HTML file."""
        trace = self._make_trace()

        with tempfile.NamedTemporaryFile(suffix='.html', delete=False) as f:
            path = f.name

        try:
            TraceVisualizer.export_html(trace, path)

            with open(path, 'r') as f:
                content = f.read()

            self.assertIn("<!DOCTYPE html>", content)
            self.assertIn("viz-001", content)
            self.assertIn("RLM Trace Viewer", content)
            self.assertIn("event_type", content)
            self.assertGreater(len(content), 500)
        finally:
            os.unlink(path)

    def test_export_html_with_special_chars(self):
        """export_html should handle special characters in data."""
        events = [
            TraceEvent(
                timestamp=0.0, event_type="code_exec", depth=0, iteration=0,
                data={"code": 'x = "<script>alert(1)</script>"',
                      "stdout": '<b>bold</b>\n', "stderr": "", "error": False},
                duration=0.01,
            ),
        ]
        trace = ExecutionTrace(
            session_id="special-chars", config={},
            events=events,
            root_prompt='Test with "quotes" & <tags>',
            context_hash="e" * 64,
            context_length=100,
            final_answer='Answer with <html> & "quotes"',
            total_time=0.1,
            total_tokens=10,
        )

        with tempfile.NamedTemporaryFile(suffix='.html', delete=False) as f:
            path = f.name

        try:
            TraceVisualizer.export_html(trace, path)
            with open(path, 'r') as f:
                content = f.read()
            # Should have escaped the HTML in the summary section
            self.assertIn("&amp;", content)
        finally:
            os.unlink(path)


# ─────────────────────────────────────────
# Test RLM Integration with TraceRecorder
# ─────────────────────────────────────────

class MockLLM(BaseLM):
    """Mock LLM client that returns pre-programmed responses."""

    def __init__(self, responses=None):
        super().__init__("mock-model")
        self.responses = responses or []
        self.call_count = 0

    def completion(self, messages, temperature=0.0, max_tokens=None):
        if self.call_count < len(self.responses):
            response = self.responses[self.call_count]
        else:
            response = "FINAL(I don't know)"
        self.call_count += 1
        self._update_usage(100, 50)
        return response


class TestRLMWithTracing(unittest.TestCase):

    def test_tracing_integration(self):
        """RLM with TraceRecorder should produce a valid trace."""
        mock = MockLLM(responses=[
            '''Let me check.
```repl
print(len(context))
```''',
            '''FINAL(test answer)''',
        ])

        recorder = TraceRecorder()
        rlm = RLM(client=mock, max_iterations=5, verbose=False,
                   trace_recorder=recorder)

        result = rlm.completion("Hello world context", "What is this?")

        self.assertTrue(result.success)

        trace = rlm.get_trace()
        self.assertIsNotNone(trace)
        self.assertGreater(len(trace.events), 0)
        self.assertEqual(trace.root_prompt, "What is this?")

        # Should have at least LLM calls and a final answer
        event_types = [e.event_type for e in trace.events]
        self.assertIn("llm_call", event_types)

    def test_tracing_records_code_exec(self):
        """Trace should include code_exec events for REPL blocks."""
        mock = MockLLM(responses=[
            '''```repl
x = 1 + 1
print(x)
```''',
            '''FINAL(done)''',
        ])

        recorder = TraceRecorder()
        rlm = RLM(client=mock, max_iterations=5, verbose=False,
                   trace_recorder=recorder)

        rlm.completion("context", "question")
        trace = rlm.get_trace()

        code_events = trace.get_events_by_type("code_exec")
        self.assertGreater(len(code_events), 0)
        self.assertIn("x = 1 + 1", code_events[0].data["code"])

    def test_no_recorder_backward_compatible(self):
        """RLM without a recorder should work exactly as before."""
        mock = MockLLM(responses=["FINAL(answer)"])
        rlm = RLM(client=mock, max_iterations=5, verbose=False)

        result = rlm.completion("context", "question")
        self.assertTrue(result.success)
        self.assertIsNone(rlm.get_trace())

    def test_trace_save_and_replay(self):
        """Full roundtrip: record, save, load, replay."""
        mock = MockLLM(responses=[
            '''```repl
print(len(context))
```''',
            '''FINAL(19 chars)''',
        ])

        recorder = TraceRecorder()
        rlm = RLM(client=mock, max_iterations=5, verbose=False,
                   trace_recorder=recorder)

        context = "Hello world context"
        rlm.completion(context, "How long?")
        trace = rlm.get_trace()

        # Save and reload
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            path = f.name

        try:
            trace.save(path)
            loaded = ExecutionTrace.load(path)

            self.assertEqual(loaded.session_id, trace.session_id)
            self.assertEqual(len(loaded.events), len(trace.events))

            # Replay
            replayer = TraceReplayer(loaded)
            result = replayer.replay(context, verbose=False)
            self.assertIsInstance(result, ReplayResult)
            self.assertGreater(result.events_replayed, 0)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
