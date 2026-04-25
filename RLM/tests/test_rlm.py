"""
Tests for the RLM system.

Tests each component independently:
1. Parsing (code block extraction, final answer detection)
2. REPL sandbox (code execution, safety, variable persistence)
3. RLM engine (integration test with mock LLM)
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlm.utils.parsing import find_code_blocks, find_final_answer, check_for_final_var, format_iteration
from rlm.environments.local_repl import LocalREPL
from rlm.core.types import RLMConfig
from rlm.clients.base_lm import BaseLM, ModelUsage
from rlm.core.rlm import RLM


# ─────────────────────────────────────────
# Test Parsing
# ─────────────────────────────────────────

class TestParsing(unittest.TestCase):

    def test_find_code_blocks_single(self):
        response = '''Let me check the context.

```repl
print(len(context))
```

I'll analyze this.'''
        blocks = find_code_blocks(response)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].strip(), "print(len(context))")

    def test_find_code_blocks_multiple(self):
        response = '''First block:
```repl
x = 1
```
Second block:
```repl
y = 2
print(x + y)
```
Done.'''
        blocks = find_code_blocks(response)
        self.assertEqual(len(blocks), 2)

    def test_find_code_blocks_none(self):
        response = "No code here, just text."
        blocks = find_code_blocks(response)
        self.assertEqual(len(blocks), 0)

    def test_find_code_blocks_wrong_lang(self):
        response = '''```python
print("hello")
```'''
        blocks = find_code_blocks(response)
        self.assertEqual(len(blocks), 0)  # Only ```repl blocks

    def test_find_final_answer(self):
        response = "Based on my analysis, FINAL(The answer is 42)"
        answer = find_final_answer(response)
        self.assertEqual(answer, "The answer is 42")

    def test_find_final_answer_quoted(self):
        response = 'FINAL("hello world")'
        answer = find_final_answer(response)
        self.assertEqual(answer, "hello world")

    def test_find_final_answer_none(self):
        response = "Still working on it..."
        answer = find_final_answer(response)
        self.assertIsNone(answer)

    def test_check_final_var(self):
        response = '''I found the answer.
FINAL_VAR(result)'''
        var_name = check_for_final_var(response)
        self.assertEqual(var_name, "result")

    def test_format_iteration(self):
        code_results = [("print('hello')", "hello\n")]
        messages = format_iteration("I ran some code.", code_results)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "assistant")
        self.assertEqual(messages[1]["role"], "user")

    def test_format_iteration_truncates_history(self):
        response = "A" * 100
        code_results = [("print('x')", "B" * 100), ("print('y')", "C" * 100)]
        messages = format_iteration(response, code_results, max_output_chars=60)

        self.assertIn("truncated", messages[0]["content"])
        self.assertIn("truncated", messages[1]["content"])
        self.assertIn("omitted", messages[1]["content"])


# ─────────────────────────────────────────
# Test REPL Sandbox
# ─────────────────────────────────────────

class TestLocalREPL(unittest.TestCase):

    def setUp(self):
        self.repl = LocalREPL(timeout=5.0)
        self.repl.setup(
            context="Hello, this is a test document with important data.",
            llm_query_fn=lambda p: f"Mock response to: {p[:50]}",
            llm_query_batched_fn=lambda ps: [f"Mock: {p[:30]}" for p in ps],
        )

    def tearDown(self):
        self.repl.cleanup()

    def test_basic_execution(self):
        result = self.repl.execute("x = 1 + 1\nprint(x)")
        self.assertEqual(result.stdout.strip(), "2")
        self.assertFalse(result.error)

    def test_context_access(self):
        result = self.repl.execute("print(len(context))")
        length = int(result.stdout.strip())
        self.assertGreater(length, 40)  # "Hello, this is..." is ~50 chars
        self.assertFalse(result.error)

    def test_last_expression_is_displayed(self):
        """The final expression should be echoed without an explicit print."""
        result = self.repl.execute("x = 1 + 1\nx")
        self.assertEqual(result.stdout.strip(), "2")
        self.assertFalse(result.error)

    def test_variable_persistence(self):
        self.repl.execute("my_var = 42")
        result = self.repl.execute("print(my_var)")
        self.assertEqual(result.stdout.strip(), "42")

    def test_llm_query(self):
        result = self.repl.execute('response = llm_query("What is 2+2?")\nprint(response)')
        self.assertIn("Mock response", result.stdout)

    def test_error_handling(self):
        result = self.repl.execute("x = 1 / 0")
        self.assertTrue(result.error)
        self.assertIn("ZeroDivisionError", result.stderr)

    def test_final_var(self):
        self.repl.execute("answer = 'the answer is 42'")
        result = self.repl.execute("FINAL_VAR('answer')")
        self.assertEqual(result.final_answer, "the answer is 42")

    def test_final_function(self):
        result = self.repl.execute("answer = 'the answer is 42'\nFINAL(answer)")
        self.assertEqual(result.final_answer, "the answer is 42")

    def test_show_vars(self):
        self.repl.execute("a = 1\nb = 'hello'")
        result = self.repl.execute("SHOW_VARS()")
        self.assertIn("a", result.stdout)
        self.assertIn("b", result.stdout)

    def test_blocked_builtins(self):
        result = self.repl.execute("eval('1+1')")
        self.assertTrue(result.error)

    def test_reserved_names_protection(self):
        """User code should not be able to overwrite llm_query."""
        self.repl.execute("llm_query = 'overwritten'")
        # After execution, llm_query should be restored
        result = self.repl.execute('response = llm_query("test")\nprint(response)')
        self.assertIn("Mock response", result.stdout)

    def test_timeout(self):
        repl = LocalREPL(timeout=1.0)
        repl.setup(
            context="test",
            llm_query_fn=lambda p: "mock",
            llm_query_batched_fn=lambda ps: ["mock"] * len(ps),
        )
        result = repl.execute("import time; time.sleep(10)")
        self.assertTrue(result.error or "timed out" in result.stderr.lower())
        repl.cleanup()

    def test_slice_context(self):
        """slice_context should return substrings with bounds checking."""
        result = self.repl.execute("print(slice_context(0, 5))")
        self.assertEqual(result.stdout.strip(), "Hello")
        self.assertFalse(result.error)

        # Bounds checking: negative start, oversized end
        result = self.repl.execute("print(slice_context(-10, 99999))")
        self.assertFalse(result.error)
        self.assertIn("Hello", result.stdout)

    def test_find_in_context(self):
        """find_in_context should find plain text and regex matches."""
        # Case-insensitive plain text search
        result = self.repl.execute("print(find_in_context('test'))")
        self.assertFalse(result.error)
        self.assertIn("test", result.stdout.lower())

        result = self.repl.execute("find_in_context('important')")
        self.assertFalse(result.error)
        self.assertIn("important", result.stdout.lower())

        # Regex search
        result = self.repl.execute("print(find_in_context(r'\\bimportant\\b', regex=True))")
        self.assertFalse(result.error)
        self.assertIn("important", result.stdout)

    def test_split_blocks(self):
        """split_blocks should chunk context by different strategies."""
        # Set up a REPL with multi-paragraph context
        repl = LocalREPL(timeout=5.0)
        repl.setup(
            context="Line one.\nLine two.\n\nParagraph two.\n\nParagraph three.",
            llm_query_fn=lambda p: "mock",
            llm_query_batched_fn=lambda ps: ["mock"] * len(ps),
        )

        # Paragraph strategy
        result = repl.execute("blocks = split_blocks('paragraph')\nprint(len(blocks))\nprint(blocks)")
        self.assertFalse(result.error)
        self.assertIn("3", result.stdout)

        # Line strategy
        result = repl.execute("blocks = split_blocks('line')\nprint(len(blocks))")
        self.assertFalse(result.error)

        # Tokens strategy
        result = repl.execute("blocks = split_blocks('tokens', max_tokens=3)\nprint(len(blocks))")
        self.assertFalse(result.error)

        # Invalid strategy
        result = repl.execute("split_blocks('invalid')")
        self.assertTrue(result.error)
        self.assertIn("Unknown strategy", result.stderr)

        repl.cleanup()


# ─────────────────────────────────────────
# Test RLM Engine (Integration with Mock LLM)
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


class TestRLMEngine(unittest.TestCase):

    def test_simple_completion(self):
        """RLM should find the answer through REPL interaction."""
        mock = MockLLM(responses=[
            # Iteration 0: Explore context
            '''Let me check the context length.
```repl
print(f"Context length: {len(context)} chars")
print(context[:100])
```''',
            # Iteration 1: Find the answer
            '''I can see the document. Let me search for important info.
```repl
result = "Found: " + context[20:40]
print(result)
```

FINAL(test document with important)''',
        ])

        rlm = RLM(client=mock, max_iterations=5, verbose=False)
        result = rlm.completion(
            "Hello, this is a test document with important data.",
            "What does the document contain?",
        )

        self.assertTrue(result.success)
        self.assertIn("test document", result.response)
        self.assertGreater(result.num_iterations, 0)
        self.assertGreater(result.usage_summary.total_tokens, 0)

    def test_completion_error_preserves_usage(self):
        """Error results should still include usage accumulated before failure."""
        class FailingLLM(BaseLM):
            def __init__(self):
                super().__init__("failing-model")

            def completion(self, messages, temperature=0.0, max_tokens=None):
                self._update_usage(123, 45)
                raise RuntimeError("boom")

        rlm = RLM(client=FailingLLM(), max_iterations=1, verbose=False)
        result = rlm.completion("context", "question")

        self.assertFalse(result.success)
        self.assertEqual(result.usage_summary.total_tokens, 168)
        self.assertIn("boom", result.error_message)

    def test_fallback_at_max_depth(self):
        """At max_depth, RLM should fallback to plain LM."""
        mock = MockLLM(responses=["The document is about testing."])

        rlm = RLM(client=mock, max_depth=1, verbose=False)
        result = rlm.completion("Test doc", "What is this?", depth=1)

        self.assertTrue(result.success)
        self.assertEqual(result.num_iterations, 0)  # No REPL loop

    def test_max_iterations_limit(self):
        """RLM should stop after max_iterations."""
        # Always return code but never FINAL
        mock = MockLLM(responses=[
            '```repl\nprint("still working")\n```' for _ in range(20)
        ] + ["FINAL(gave up)"])

        rlm = RLM(client=mock, max_iterations=3, verbose=False)
        result = rlm.completion("test", "question")

        self.assertLessEqual(result.num_iterations, 4)  # 3 iterations + forced answer

    def test_final_var_resolution(self):
        """FINAL_VAR should resolve a REPL variable as the answer."""
        mock = MockLLM(responses=[
            '''```repl
answer = "The secret is 42"
FINAL_VAR("answer")
```''',
        ])

        rlm = RLM(client=mock, max_iterations=5, verbose=False)
        result = rlm.completion("Some context", "What is the secret?")

        self.assertTrue(result.success)
        self.assertEqual(result.response, "The secret is 42")


if __name__ == "__main__":
    unittest.main(verbosity=2)
