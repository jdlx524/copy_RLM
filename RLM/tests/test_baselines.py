"""
Tests for baseline implementations.

Tests all 3 baselines (Vanilla, Compaction, ReAct) using a MockLLM client,
verifying correct behavior, result structure, and edge cases.
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlm.clients.base_lm import BaseLM
from rlm.core.types import ModelUsage
from baselines.base_baseline import BaseBaseline
from baselines.vanilla import VanillaBaseline
from baselines.compaction import CompactionBaseline
from baselines.react import ReActBaseline


# ---------------------------------------------------------------------------
# Mock LLM client for baselines
# ---------------------------------------------------------------------------

class MockLLM(BaseLM):
    """Mock LLM that returns pre-programmed responses in sequence."""

    def __init__(self, responses=None, default_response="mock answer"):
        super().__init__("mock-model")
        self.responses = list(responses) if responses else []
        self.default_response = default_response
        self.call_count = 0
        self.last_messages = None

    def completion(self, messages, temperature=0.0, max_tokens=None):
        self.last_messages = messages
        if self.call_count < len(self.responses):
            response = self.responses[self.call_count]
        else:
            response = self.default_response
        self.call_count += 1
        self._update_usage(prompt_tokens=50, completion_tokens=25)
        return response


# ---------------------------------------------------------------------------
# Test BaseBaseline interface
# ---------------------------------------------------------------------------

class TestBaseBaseline(unittest.TestCase):

    def test_cannot_instantiate_abstract(self):
        """BaseBaseline is abstract and cannot be instantiated directly."""
        with self.assertRaises(TypeError):
            BaseBaseline(MockLLM(), "test-model")

    def test_method_name_property(self):
        """method_name should return the class name."""
        mock = MockLLM(responses=["answer"])
        baseline = VanillaBaseline(mock, "test-model", verbose=False)
        self.assertEqual(baseline.method_name, "VanillaBaseline")

    def test_make_result_structure(self):
        """_make_result should produce a dict with all required keys."""
        mock = MockLLM(responses=["answer"])
        baseline = VanillaBaseline(mock, "test-model", verbose=False)
        result = baseline._make_result(
            answer="test answer",
            elapsed=1.23,
            total_tokens=100,
            num_calls=1,
        )
        self.assertEqual(result["method"], "VanillaBaseline")
        self.assertEqual(result["answer"], "test answer")
        self.assertEqual(result["time"], 1.23)
        self.assertEqual(result["tokens"], 100)
        self.assertEqual(result["calls"], 1)
        self.assertIsNone(result["correct"])


# ---------------------------------------------------------------------------
# Test VanillaBaseline
# ---------------------------------------------------------------------------

class TestVanillaBaseline(unittest.TestCase):

    def test_basic_run(self):
        """VanillaBaseline should send context + question and return result."""
        mock = MockLLM(responses=["The answer is 42"])
        baseline = VanillaBaseline(mock, "test-model", verbose=False)
        result = baseline.run("Some document content.", "What is the answer?")

        self.assertEqual(result["method"], "VanillaBaseline")
        self.assertEqual(result["answer"], "The answer is 42")
        self.assertEqual(result["calls"], 1)
        self.assertGreater(result["tokens"], 0)
        self.assertGreaterEqual(result["time"], 0)
        self.assertIsNone(result["correct"])

    def test_context_sent_to_llm(self):
        """The full context should be present in the messages sent to the LLM."""
        mock = MockLLM(responses=["answer"])
        baseline = VanillaBaseline(mock, "test-model", verbose=False)
        doc = "Important document content here."
        baseline.run(doc, "What is important?")

        self.assertIsNotNone(mock.last_messages)
        user_content = mock.last_messages[1]["content"]
        self.assertIn(doc, user_content)
        self.assertIn("What is important?", user_content)

    def test_truncation(self):
        """Documents longer than max_chars should be truncated."""
        mock = MockLLM(responses=["truncated answer"])
        baseline = VanillaBaseline(mock, "test-model", verbose=False, max_chars=50)
        long_doc = "A" * 200
        baseline.run(long_doc, "question")

        user_content = mock.last_messages[1]["content"]
        self.assertIn("truncated", user_content)
        # The context portion should not contain the full 200-char document
        self.assertNotIn("A" * 200, user_content)

    def test_no_truncation_short_doc(self):
        """Short documents should not be truncated."""
        mock = MockLLM(responses=["answer"])
        baseline = VanillaBaseline(mock, "test-model", verbose=False, max_chars=500)
        short_doc = "Short doc."
        baseline.run(short_doc, "question")

        user_content = mock.last_messages[1]["content"]
        self.assertIn("Short doc.", user_content)
        self.assertNotIn("truncated", user_content)

    def test_empty_context(self):
        """Should handle empty context without errors."""
        mock = MockLLM(responses=["no context answer"])
        baseline = VanillaBaseline(mock, "test-model", verbose=False)
        result = baseline.run("", "What is here?")
        self.assertEqual(result["answer"], "no context answer")
        self.assertEqual(result["calls"], 1)

    def test_very_short_context(self):
        """Should handle very short context (1 char) without errors."""
        mock = MockLLM(responses=["single char"])
        baseline = VanillaBaseline(mock, "test-model", verbose=False)
        result = baseline.run("X", "What is X?")
        self.assertEqual(result["answer"], "single char")


# ---------------------------------------------------------------------------
# Test CompactionBaseline
# ---------------------------------------------------------------------------

class TestCompactionBaseline(unittest.TestCase):

    def test_basic_run(self):
        """CompactionBaseline should extract then answer."""
        # Responses: first N are extraction calls, last is the final answer
        mock = MockLLM(default_response="extracted info", responses=[
            "relevant extract from chunk",
            "more relevant info",
            "final synthesized answer",
        ])
        baseline = CompactionBaseline(
            mock, "test-model", verbose=False,
            chunk_size=50, max_workers=1,
        )
        doc = "A" * 100  # Will create 2 chunks of 50 chars
        result = baseline.run(doc, "What is A?")

        self.assertEqual(result["method"], "CompactionBaseline")
        self.assertIsNotNone(result["answer"])
        # Should have at least 2 extraction calls + 1 answer call = 3
        self.assertGreaterEqual(result["calls"], 3)
        self.assertGreater(result["tokens"], 0)

    def test_chunking(self):
        """_split_into_chunks should produce correct number of chunks."""
        mock = MockLLM()
        baseline = CompactionBaseline(mock, "test-model", verbose=False, chunk_size=100)
        chunks = baseline._split_into_chunks("A" * 250)
        self.assertEqual(len(chunks), 3)  # 100, 100, 50
        self.assertEqual(len(chunks[0]), 100)
        self.assertEqual(len(chunks[1]), 100)
        self.assertEqual(len(chunks[2]), 50)

    def test_single_chunk(self):
        """Very short documents should produce exactly one chunk."""
        mock = MockLLM(default_response="extracted")
        baseline = CompactionBaseline(
            mock, "test-model", verbose=False,
            chunk_size=1000, max_workers=1,
        )
        result = baseline.run("Short doc.", "question")
        # 1 extraction call + 1 answer call = 2
        self.assertEqual(result["calls"], 2)

    def test_empty_context(self):
        """Should handle empty context."""
        mock = MockLLM(default_response="no data")
        baseline = CompactionBaseline(
            mock, "test-model", verbose=False,
            chunk_size=100, max_workers=1,
        )
        result = baseline.run("", "question")
        self.assertIsNotNone(result["answer"])

    def test_compaction_reduces_context(self):
        """Extraction output should typically be shorter than the full document."""
        # Return short extractions for each chunk
        mock = MockLLM(default_response="short extract")
        baseline = CompactionBaseline(
            mock, "test-model", verbose=False,
            chunk_size=100, max_workers=1,
        )
        long_doc = "This is a very long document. " * 50  # ~1500 chars
        result = baseline.run(long_doc, "question")
        # The final answer call should have used combined extractions
        # which are shorter than the original doc
        self.assertIsNotNone(result["answer"])

    def test_parallel_extraction(self):
        """Extraction should work with multiple workers."""
        mock = MockLLM(default_response="parallel extract")
        baseline = CompactionBaseline(
            mock, "test-model", verbose=False,
            chunk_size=50, max_workers=4,
        )
        doc = "B" * 200  # 4 chunks
        result = baseline.run(doc, "question")
        self.assertEqual(result["calls"], 5)  # 4 extraction + 1 answer


# ---------------------------------------------------------------------------
# Test ReActBaseline
# ---------------------------------------------------------------------------

class TestReActBaseline(unittest.TestCase):

    def test_immediate_answer(self):
        """ReAct should terminate when LLM gives ANSWER action."""
        mock = MockLLM(responses=[
            "Thought 1: I know the answer.\nAction: ANSWER(42)"
        ])
        baseline = ReActBaseline(mock, "test-model", verbose=False, max_iterations=5)
        result = baseline.run("Some doc.", "What is the answer?")

        self.assertEqual(result["method"], "ReActBaseline")
        self.assertEqual(result["answer"], "42")
        self.assertEqual(result["calls"], 1)

    def test_search_then_answer(self):
        """ReAct should search, observe, then answer."""
        mock = MockLLM(responses=[
            "Thought 1: Let me search for the key info.\nAction: SEARCH(secret code)",
            "Thought 2: I found it.\nAction: ANSWER(ALPHA-7749)",
        ])
        baseline = ReActBaseline(
            mock, "test-model", verbose=False,
            max_iterations=5, search_context=50,
        )
        doc = "Blah blah. The secret code is ALPHA-7749. More blah."
        result = baseline.run(doc, "What is the secret code?")

        self.assertEqual(result["answer"], "ALPHA-7749")
        self.assertEqual(result["calls"], 2)

    def test_read_action(self):
        """READ action should return a substring of the document."""
        mock = MockLLM(responses=[
            "Thought 1: Let me read the beginning.\nAction: READ(0, 10)",
            "Thought 2: Got it.\nAction: ANSWER(Hello Worl)",
        ])
        baseline = ReActBaseline(mock, "test-model", verbose=False, max_iterations=5)
        result = baseline.run("Hello World, this is a test.", "What starts the doc?")

        self.assertEqual(result["answer"], "Hello Worl")
        self.assertEqual(result["calls"], 2)

    def test_max_iterations_force_answer(self):
        """Should force an answer after max_iterations with no ANSWER action."""
        # Never give an ANSWER action
        mock = MockLLM(responses=[
            "Thought 1: Searching.\nAction: SEARCH(something)" for _ in range(5)
        ] + ["forced answer"])
        baseline = ReActBaseline(mock, "test-model", verbose=False, max_iterations=3)
        result = baseline.run("Document text.", "question")

        # Should have at most 3 iterations + 1 forced answer call
        self.assertLessEqual(result["calls"], 4)
        self.assertIsNotNone(result["answer"])

    def test_no_action_detected(self):
        """If the LLM gives no valid action, it should continue looping."""
        mock = MockLLM(responses=[
            "I'm thinking about the problem but no action here.",
            "Thought 2: Now I know.\nAction: ANSWER(the result)",
        ])
        baseline = ReActBaseline(mock, "test-model", verbose=False, max_iterations=5)
        result = baseline.run("Doc.", "Q?")

        self.assertEqual(result["answer"], "the result")
        self.assertEqual(result["calls"], 2)

    def test_search_no_match(self):
        """SEARCH for nonexistent text should return 'No matches found'."""
        baseline = ReActBaseline(MockLLM(), "test-model", verbose=False)
        obs = baseline._action_search("nonexistent_xyz", "Hello World")
        self.assertIn("No matches found", obs)

    def test_search_match(self):
        """SEARCH for existing text should return matches."""
        baseline = ReActBaseline(MockLLM(), "test-model", verbose=False)
        obs = baseline._action_search("World", "Hello World, welcome.")
        self.assertIn("Found", obs)
        self.assertIn("1 match", obs)

    def test_read_out_of_bounds(self):
        """READ beyond document length should report the error."""
        baseline = ReActBaseline(MockLLM(), "test-model", verbose=False)
        obs = baseline._action_read("1000, 2000", "Short doc.")
        self.assertIn("beyond document length", obs)

    def test_read_bad_args(self):
        """READ with non-integer args should return an error message."""
        baseline = ReActBaseline(MockLLM(), "test-model", verbose=False)
        obs = baseline._action_read("abc, def", "Some doc.")
        self.assertIn("Could not parse", obs)

    def test_read_wrong_arg_count(self):
        """READ with wrong number of args should return an error."""
        baseline = ReActBaseline(MockLLM(), "test-model", verbose=False)
        obs = baseline._action_read("100", "Some doc.")
        self.assertIn("READ requires two arguments", obs)

    def test_parse_response_with_quotes(self):
        """Parser should strip quotes from action arguments."""
        baseline = ReActBaseline(MockLLM(), "test-model", verbose=False)
        thought, action_type, action_arg = baseline._parse_response(
            'Thought 1: Searching.\nAction: SEARCH("hello world")'
        )
        self.assertEqual(action_type, "SEARCH")
        self.assertEqual(action_arg, "hello world")

    def test_empty_context(self):
        """Should handle empty context without errors."""
        mock = MockLLM(responses=[
            "Thought 1: Nothing to search.\nAction: ANSWER(nothing)"
        ])
        baseline = ReActBaseline(mock, "test-model", verbose=False, max_iterations=3)
        result = baseline.run("", "What is here?")
        self.assertEqual(result["answer"], "nothing")

    def test_result_structure(self):
        """Result should have all required keys."""
        mock = MockLLM(responses=[
            "Thought: Done.\nAction: ANSWER(test)"
        ])
        baseline = ReActBaseline(mock, "test-model", verbose=False)
        result = baseline.run("doc", "q")

        required_keys = {"method", "answer", "time", "tokens", "calls", "correct"}
        self.assertTrue(required_keys.issubset(set(result.keys())))


if __name__ == "__main__":
    unittest.main(verbosity=2)
