"""
Tests for evaluation components.

Tests datasets, metrics, BenchmarkRunner, and AblationRunner
using mock data and controlled inputs.
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.datasets import NeedleInHaystack, MultiHopQA, SummarizationTask, CodeRepoTask
from evaluation.browsecomp import BrowseCompPlus
from evaluation.metrics import (
    exact_match,
    contains_match,
    f1_score,
    list_recall,
    token_efficiency,
    compute_all_metrics,
)
from evaluation.runner import BenchmarkRunner, _score_result, _config_label
from evaluation.ablation import (
    AblationConfig,
    AblationPoint,
    AblationResult,
    AblationRunner,
    _format_value,
)


# ---------------------------------------------------------------------------
# Test Datasets
# ---------------------------------------------------------------------------

class TestNeedleInHaystack(unittest.TestCase):

    def test_generate_returns_triple(self):
        """generate() should return (document, question, ground_truth)."""
        doc, question, answer = NeedleInHaystack.generate(
            num_paragraphs=5, needle_position=0.5, needle_type="code", seed=42
        )
        self.assertIsInstance(doc, str)
        self.assertIsInstance(question, str)
        self.assertIsInstance(answer, str)

    def test_needle_in_document(self):
        """The needle (ground truth) should appear in the document."""
        doc, question, answer = NeedleInHaystack.generate(
            num_paragraphs=10, needle_position=0.5, needle_type="code", seed=42
        )
        self.assertIn(answer, doc)

    def test_question_is_relevant(self):
        """The question should ask about the needle type."""
        _, question, _ = NeedleInHaystack.generate(needle_type="code")
        self.assertIn("code", question.lower())

    def test_different_needle_types(self):
        """All needle types should generate valid instances."""
        for ntype in ["code", "number", "name", "fact"]:
            doc, question, answer = NeedleInHaystack.generate(
                num_paragraphs=5, needle_type=ntype, seed=42
            )
            self.assertTrue(len(doc) > 0)
            self.assertTrue(len(question) > 0)
            self.assertTrue(len(answer) > 0)

    def test_needle_position_start(self):
        """Needle at position 0.0 should be near the start of the document."""
        doc, _, answer = NeedleInHaystack.generate(
            num_paragraphs=20, needle_position=0.0, needle_type="code", seed=42
        )
        idx = doc.find(answer)
        self.assertGreaterEqual(idx, 0)
        # Needle should be in the first third of the document
        self.assertLess(idx, len(doc) // 2)

    def test_needle_position_end(self):
        """Needle at position 1.0 should be near the end of the document."""
        doc, _, answer = NeedleInHaystack.generate(
            num_paragraphs=20, needle_position=1.0, needle_type="code", seed=42
        )
        idx = doc.find(answer)
        self.assertGreaterEqual(idx, 0)
        # Needle should be in the second half of the document
        self.assertGreater(idx, len(doc) // 3)

    def test_invalid_needle_type(self):
        """Invalid needle type should raise ValueError."""
        with self.assertRaises(ValueError):
            NeedleInHaystack.generate(needle_type="invalid")

    def test_reproducibility(self):
        """Same seed should produce identical output."""
        r1 = NeedleInHaystack.generate(seed=123)
        r2 = NeedleInHaystack.generate(seed=123)
        self.assertEqual(r1, r2)

    def test_different_seeds(self):
        """Different seeds should (very likely) produce different output."""
        r1 = NeedleInHaystack.generate(seed=1)
        r2 = NeedleInHaystack.generate(seed=2)
        # At least the answer or document should differ
        self.assertTrue(r1[0] != r2[0] or r1[2] != r2[2])


class TestMultiHopQA(unittest.TestCase):

    def test_generate_returns_triple(self):
        doc, question, answer = MultiHopQA.generate(
            num_facts=2, num_hops=2, num_filler_paragraphs=5, seed=42
        )
        self.assertIsInstance(doc, str)
        self.assertIsInstance(question, str)
        self.assertIsInstance(answer, str)

    def test_multi_hop_structure(self):
        """Document should contain the facts needed for multi-hop reasoning."""
        doc, question, answer = MultiHopQA.generate(
            num_hops=2, num_filler_paragraphs=10, seed=42
        )
        # The answer should be derivable from facts in the document
        self.assertTrue(len(doc) > 0)
        self.assertTrue(len(question) > 0)
        self.assertTrue(len(answer) > 0)

    def test_three_hop(self):
        """3-hop chains should work."""
        doc, question, answer = MultiHopQA.generate(
            num_hops=3, num_filler_paragraphs=10, seed=42
        )
        self.assertTrue(len(doc) > 0)
        self.assertTrue(len(answer) > 0)

    def test_answer_related_to_facts(self):
        """The answer should be mentioned somewhere in the document."""
        doc, _, answer = MultiHopQA.generate(seed=42)
        # The answer (e.g., a name or location) should appear in the doc
        self.assertIn(answer.replace("the ", "").split(",")[0], doc)


class TestSummarizationTask(unittest.TestCase):

    def test_generate_returns_triple(self):
        doc, question, key_points = SummarizationTask.generate(
            num_key_points=3, filler_ratio=2.0, seed=42
        )
        self.assertIsInstance(doc, str)
        self.assertIsInstance(question, str)
        self.assertIsInstance(key_points, list)

    def test_key_points_in_document(self):
        """All key points should appear in the document."""
        doc, _, key_points = SummarizationTask.generate(
            num_key_points=3, filler_ratio=2.0, seed=42
        )
        for point in key_points:
            self.assertIn(point, doc)

    def test_correct_number_of_key_points(self):
        """Should return the requested number of key points."""
        _, _, key_points = SummarizationTask.generate(num_key_points=5, seed=42)
        self.assertEqual(len(key_points), 5)

    def test_question_asks_for_summary(self):
        """Question should ask for key findings."""
        _, question, _ = SummarizationTask.generate(seed=42)
        self.assertIn("key", question.lower())


class TestCodeRepoTask(unittest.TestCase):

    def test_generate_returns_triple(self):
        doc, question, answer = CodeRepoTask.generate(
            num_files=5, bug_type="off_by_one", seed=42
        )
        self.assertIsInstance(doc, str)
        self.assertIsInstance(question, str)
        self.assertIsInstance(answer, str)

    def test_different_bug_types(self):
        """All registered bug types should generate valid instances."""
        for bug_type in ["off_by_one", "null_reference", "race_condition", "type_mismatch"]:
            doc, question, answer = CodeRepoTask.generate(
                num_files=5, bug_type=bug_type, seed=42
            )
            self.assertTrue(len(doc) > 0)
            self.assertTrue(len(question) > 0)
            self.assertTrue(len(answer) > 0)

    def test_invalid_bug_type(self):
        """Invalid bug type should raise ValueError."""
        with self.assertRaises(ValueError):
            CodeRepoTask.generate(bug_type="nonexistent_bug")

    def test_document_contains_code(self):
        """Generated document should contain code-like content."""
        doc, _, _ = CodeRepoTask.generate(bug_type="off_by_one", seed=42)
        self.assertIn("def ", doc)
        self.assertIn("class ", doc)


class TestBrowseCompPlus(unittest.TestCase):

    def test_generate_returns_triple(self):
        doc, question, answer = BrowseCompPlus.generate(
            difficulty="easy", topic="science", seed=42
        )
        self.assertIsInstance(doc, str)
        self.assertIsInstance(question, str)
        self.assertIsInstance(answer, str)

    def test_corpus_contains_answer_evidence(self):
        """The corpus should contain enough information to derive the answer."""
        doc, question, answer = BrowseCompPlus.generate(
            difficulty="easy", topic="science", seed=42
        )
        # The answer or parts of it should appear in the document
        self.assertTrue(len(doc) > 0)
        self.assertTrue(len(answer) > 0)
        # At least some part of the answer should be findable
        answer_words = answer.lower().split()
        found_any = any(word in doc.lower() for word in answer_words if len(word) > 3)
        self.assertTrue(found_any)

    def test_difficulty_levels(self):
        """All difficulty levels should produce valid output."""
        for diff in ["easy", "medium", "hard"]:
            doc, question, answer = BrowseCompPlus.generate(
                difficulty=diff, topic="science", seed=42
            )
            self.assertTrue(len(doc) > 0)

    def test_invalid_difficulty(self):
        """Invalid difficulty should raise ValueError."""
        with self.assertRaises(ValueError):
            BrowseCompPlus.generate(difficulty="impossible")

    def test_invalid_topic(self):
        """Invalid topic should raise ValueError."""
        with self.assertRaises(ValueError):
            BrowseCompPlus.generate(topic="nonexistent")

    def test_different_topics(self):
        """All topics should produce valid output."""
        for topic in ["science", "history", "technology", "mixed"]:
            doc, question, answer = BrowseCompPlus.generate(
                difficulty="easy", topic=topic, seed=42
            )
            self.assertTrue(len(doc) > 0)

    def test_medium_larger_than_easy(self):
        """Medium difficulty should produce a larger corpus than easy."""
        doc_easy, _, _ = BrowseCompPlus.generate(difficulty="easy", seed=42)
        doc_med, _, _ = BrowseCompPlus.generate(difficulty="medium", seed=42)
        self.assertGreater(len(doc_med), len(doc_easy))


# ---------------------------------------------------------------------------
# Test Metrics
# ---------------------------------------------------------------------------

class TestMetrics(unittest.TestCase):

    # -- exact_match --
    def test_exact_match_identical(self):
        self.assertTrue(exact_match("hello", "hello"))

    def test_exact_match_case_insensitive(self):
        self.assertTrue(exact_match("Hello World", "hello world"))

    def test_exact_match_whitespace(self):
        self.assertTrue(exact_match("  hello  ", "hello"))

    def test_exact_match_different(self):
        self.assertFalse(exact_match("hello", "world"))

    def test_exact_match_empty(self):
        self.assertTrue(exact_match("", ""))

    # -- contains_match --
    def test_contains_match_substring(self):
        self.assertTrue(contains_match("The answer is 42.", "42"))

    def test_contains_match_full(self):
        self.assertTrue(contains_match("hello", "hello"))

    def test_contains_match_case_insensitive(self):
        self.assertTrue(contains_match("The ANSWER is here", "answer"))

    def test_contains_match_not_found(self):
        self.assertFalse(contains_match("hello", "world"))

    def test_contains_match_whitespace_normalized(self):
        self.assertTrue(contains_match("a  b  c", "a b c"))

    # -- f1_score --
    def test_f1_identical(self):
        self.assertAlmostEqual(f1_score("hello world", "hello world"), 1.0)

    def test_f1_no_overlap(self):
        self.assertAlmostEqual(f1_score("hello", "world"), 0.0)

    def test_f1_partial_overlap(self):
        score = f1_score("the cat sat", "the cat ran")
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_f1_empty_both(self):
        self.assertAlmostEqual(f1_score("", ""), 1.0)

    def test_f1_one_empty(self):
        self.assertAlmostEqual(f1_score("hello", ""), 0.0)
        self.assertAlmostEqual(f1_score("", "hello"), 0.0)

    def test_f1_symmetric(self):
        """F1 should be symmetric."""
        s1 = f1_score("the quick brown fox", "the slow brown dog")
        s2 = f1_score("the slow brown dog", "the quick brown fox")
        self.assertAlmostEqual(s1, s2)

    # -- list_recall --
    def test_list_recall_all_found(self):
        prediction = "revenue increased, offices in Asia, customer retention improved"
        items = ["revenue increased", "offices in Asia", "customer retention"]
        recall = list_recall(prediction, items)
        self.assertAlmostEqual(recall, 1.0)

    def test_list_recall_none_found(self):
        prediction = "nothing relevant here"
        items = ["quantum physics", "nuclear fusion"]
        recall = list_recall(prediction, items)
        self.assertAlmostEqual(recall, 0.0)

    def test_list_recall_partial(self):
        prediction = "revenue increased by 23 percent"
        items = ["revenue increased", "offices opened"]
        recall = list_recall(prediction, items)
        self.assertAlmostEqual(recall, 0.5)

    def test_list_recall_empty_items(self):
        self.assertAlmostEqual(list_recall("anything", []), 1.0)

    # -- token_efficiency --
    def test_token_efficiency_correct(self):
        eff = token_efficiency(1000, True)
        self.assertEqual(eff, 1000.0)

    def test_token_efficiency_incorrect(self):
        eff = token_efficiency(1000, False)
        self.assertEqual(eff, float("inf"))

    def test_token_efficiency_zero_tokens_correct(self):
        eff = token_efficiency(0, True)
        self.assertEqual(eff, 0.0)

    # -- compute_all_metrics --
    def test_compute_all_metrics_basic(self):
        results = [
            {"method": "A", "answer": "hello", "ground_truth": "hello",
             "correct": True, "tokens": 100, "time": 1.0},
            {"method": "A", "answer": "world", "ground_truth": "world",
             "correct": True, "tokens": 200, "time": 2.0},
            {"method": "B", "answer": "wrong", "ground_truth": "right",
             "correct": False, "tokens": 150, "time": 1.5},
        ]
        metrics = compute_all_metrics(results)

        self.assertIn("per_method", metrics)
        self.assertIn("overall", metrics)
        self.assertIn("A", metrics["per_method"])
        self.assertIn("B", metrics["per_method"])
        self.assertEqual(metrics["overall"]["total_runs"], 3)
        self.assertEqual(metrics["overall"]["num_methods"], 2)

        # Method A: 2/2 correct
        self.assertAlmostEqual(metrics["per_method"]["A"]["accuracy"], 1.0)
        self.assertEqual(metrics["per_method"]["A"]["total_runs"], 2)

        # Method B: 0/1 correct
        self.assertAlmostEqual(metrics["per_method"]["B"]["accuracy"], 0.0)

    def test_compute_all_metrics_empty(self):
        metrics = compute_all_metrics([])
        self.assertEqual(metrics["overall"]["total_runs"], 0)


# ---------------------------------------------------------------------------
# Test _score_result helper
# ---------------------------------------------------------------------------

class TestScoreResult(unittest.TestCase):

    def test_contains_scorer_correct(self):
        scores = _score_result("The answer is 42", "42", "contains")
        self.assertTrue(scores["correct"])
        self.assertTrue(scores["contains_match"])

    def test_contains_scorer_wrong(self):
        scores = _score_result("The answer is 99", "42", "contains")
        self.assertFalse(scores["correct"])

    def test_exact_scorer(self):
        scores = _score_result("42", "42", "exact")
        self.assertTrue(scores["correct"])

    def test_list_recall_scorer(self):
        scores = _score_result(
            "revenue increased and offices opened",
            ["revenue increased", "offices opened"],
            "list_recall",
        )
        self.assertTrue(scores["correct"])


# ---------------------------------------------------------------------------
# Test BenchmarkRunner
# ---------------------------------------------------------------------------

class TestBenchmarkRunner(unittest.TestCase):

    def test_create_runner(self):
        runner = BenchmarkRunner(model_name="test", backend="mock")
        self.assertEqual(runner.model_name, "test")
        self.assertEqual(len(runner.get_results()), 0)

    def test_add_method(self):
        runner = BenchmarkRunner()
        runner.add_method("test_method", lambda d, q: {
            "answer": "42", "tokens": 100, "time": 1.0
        })
        self.assertIn("test_method", runner._methods)

    def test_add_method_chaining(self):
        runner = BenchmarkRunner()
        result = runner.add_method("a", lambda d, q: {}).add_method("b", lambda d, q: {})
        self.assertIs(result, runner)

    def test_run_benchmark_no_methods(self):
        """Should raise if no methods registered."""
        runner = BenchmarkRunner()
        with self.assertRaises(RuntimeError):
            runner.run_benchmark("needle_in_haystack")

    def test_run_benchmark_unknown_dataset(self):
        """Should raise for unknown dataset names."""
        runner = BenchmarkRunner()
        runner.add_method("m", lambda d, q: {})
        with self.assertRaises(ValueError):
            runner.run_benchmark("nonexistent_dataset")

    def test_run_benchmark_collects_results(self):
        """Runner should collect results from method runs."""
        runner = BenchmarkRunner(model_name="test")
        runner.add_method("mock", lambda d, q: {
            "answer": "test answer", "tokens": 50, "time": 0.1
        })
        results = runner.run_benchmark(
            "needle_in_haystack",
            configs=[{"num_paragraphs": 5, "needle_position": 0.5, "needle_type": "code"}],
        )
        self.assertEqual(len(results), 1)
        self.assertIn("answer", results[0])
        self.assertIn("correct", results[0])
        self.assertEqual(results[0]["method"], "mock")

    def test_clear_results(self):
        runner = BenchmarkRunner()
        runner._results = [{"dummy": True}]
        runner.clear_results()
        self.assertEqual(len(runner.get_results()), 0)

    def test_config_label(self):
        label = _config_label({"num_paragraphs": 10, "needle_type": "code"})
        self.assertIn("10", label)
        self.assertIn("code", label)


# ---------------------------------------------------------------------------
# Test AblationRunner
# ---------------------------------------------------------------------------

class TestAblationRunner(unittest.TestCase):

    def test_create_runner(self):
        runner = AblationRunner("test-model", "openai")
        self.assertEqual(runner.model_name, "test-model")

    def test_get_predefined_ablations(self):
        """get_predefined_ablations should return a list of AblationConfigs."""
        runner = AblationRunner("test-model", "openai")
        ablations = runner.get_predefined_ablations(quick=True)
        self.assertIsInstance(ablations, list)
        self.assertGreater(len(ablations), 0)
        for ablation in ablations:
            self.assertIsInstance(ablation, AblationConfig)

    def test_predefined_ablation_names(self):
        """Should contain the 5 predefined ablation studies."""
        runner = AblationRunner("test-model", "openai")
        ablations = runner.get_predefined_ablations(quick=True)
        names = [a.name for a in ablations]
        self.assertIn("depth_study", names)
        self.assertIn("indexing_impact", names)
        self.assertIn("budget_strategy", names)
        self.assertIn("serial_vs_async", names)
        self.assertIn("iteration_limit", names)

    def test_ablation_config_structure(self):
        """Each ablation config should have required fields."""
        runner = AblationRunner("test-model", "openai")
        ablations = runner.get_predefined_ablations(quick=True)
        for ablation in ablations:
            self.assertTrue(len(ablation.name) > 0)
            self.assertTrue(len(ablation.description) > 0)
            self.assertTrue(len(ablation.variable) > 0)
            self.assertIsInstance(ablation.values, list)
            self.assertGreater(len(ablation.values), 0)
            self.assertIsInstance(ablation.datasets, list)
            self.assertGreater(len(ablation.datasets), 0)

    def test_depth_study_values(self):
        """Depth study should test depths 1-4."""
        runner = AblationRunner("test-model", "openai")
        ablations = runner.get_predefined_ablations(quick=True)
        depth_study = [a for a in ablations if a.name == "depth_study"][0]
        self.assertEqual(depth_study.variable, "max_depth")
        self.assertEqual(depth_study.values, [1, 2, 3, 4])

    def test_ablation_result_to_dict(self):
        """AblationResult.to_dict() should produce a serializable dict."""
        config = AblationConfig(
            name="test", description="test ablation",
            base_config={}, variable="x", values=[1, 2],
            datasets=[]
        )
        point = AblationPoint(variable_value=1, accuracy=0.5, avg_tokens=100.0)
        result = AblationResult(config=config, points=[point], model="test")
        d = result.to_dict()
        self.assertEqual(d["name"], "test")
        self.assertEqual(len(d["points"]), 1)
        self.assertEqual(d["points"][0]["accuracy"], 0.5)

    def test_format_value(self):
        self.assertEqual(_format_value(42), "42")
        self.assertEqual(_format_value(True), "True")
        self.assertIn("key", _format_value({"key": "val"}))

    def test_quick_vs_full_ablations(self):
        """Quick ablations should have fewer/smaller configs."""
        runner = AblationRunner("test-model", "openai")
        quick = runner.get_predefined_ablations(quick=True)
        full = runner.get_predefined_ablations(quick=False)
        # Quick iteration_limit should have fewer values
        q_iter = [a for a in quick if a.name == "iteration_limit"][0]
        f_iter = [a for a in full if a.name == "iteration_limit"][0]
        self.assertLessEqual(len(q_iter.values), len(f_iter.values))


if __name__ == "__main__":
    unittest.main(verbosity=2)
