#!/usr/bin/env python3
"""
End-to-end integration demo of the RLM system.

Demonstrates the complete pipeline using a mock LLM (no API keys needed):
1. Dataset generation (needle-in-haystack, multi-hop QA, BrowseComp-Plus)
2. RLM execution with tracing
3. Baseline comparison (Vanilla, Compaction, ReAct)
4. Metrics computation
5. Trace visualization
6. Systems enhancements (prompt indexing, budget control)

Run: python examples/integration_demo.py
"""

import re
import sys
import os
import time

# Ensure the project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rlm.clients.base_lm import BaseLM
from rlm.core.types import RLMConfig, ModelUsage
from rlm.core.rlm import RLM
from rlm.enhancements import EnhancedRLM, PromptIndexer
from rlm.tracing import TraceRecorder, TraceVisualizer
from evaluation.datasets import NeedleInHaystack, MultiHopQA
from evaluation.browsecomp import BrowseCompPlus
from evaluation.metrics import exact_match, contains_match, f1_score


# ---------------------------------------------------------------------------
# MockLLM -- deterministic LLM for testing without API keys
# ---------------------------------------------------------------------------

class MockLLM(BaseLM):
    """
    A deterministic mock LLM that produces plausible answers for each task
    type without making any real API calls.

    Behaviour:
    - If the system prompt contains "REPL" (RLM mode): generates Python code
      that searches the context variable and returns FINAL(answer).
    - Otherwise (vanilla/compaction/react baselines): returns a plausible
      answer extracted from the prompt context.

    Tracks token usage based on character counts (4 chars ~ 1 token).
    """

    def __init__(self, model_name: str = "mock-llm", **kwargs):
        super().__init__(model_name, **kwargs)
        self._call_count = 0

    def completion(
        self,
        messages: list,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        self._call_count += 1

        # Estimate tokens from message content
        all_text = " ".join(m.get("content", "") for m in messages)
        prompt_tokens = max(1, len(all_text) // 4)

        system_content = ""
        user_content = ""
        for m in messages:
            if m["role"] == "system":
                system_content += m["content"]
            elif m["role"] == "user":
                user_content += m["content"]

        # Determine if this is an RLM REPL call or a vanilla call
        is_rlm = "REPL" in system_content or "repl" in system_content

        if is_rlm:
            response = self._rlm_response(user_content, all_text)
        else:
            response = self._vanilla_response(user_content, all_text)

        completion_tokens = max(1, len(response) // 4)
        self._update_usage(prompt_tokens, completion_tokens)
        return response

    def _rlm_response(self, user_content: str, all_text: str) -> str:
        """Generate an RLM-style response with REPL code blocks."""
        # On the first iteration (no prior output), generate code to search
        if "REPL output" not in all_text and "Output:" not in all_text:
            return (
                'I\'ll search the context for the answer.\n\n'
                '```repl\n'
                '# Search the context for relevant information\n'
                'lines = context.split("\\n")\n'
                'relevant = []\n'
                'for line in lines:\n'
                '    # Look for key terms from the question\n'
                '    if any(kw in line.lower() for kw in [\n'
                '        "secret", "code", "hidden", "key finding",\n'
                '        "agent", "name", "founded", "merger",\n'
                '        "invented", "award", "year", "city",\n'
                '        "verification", "number", "audit"\n'
                '    ]):\n'
                '        relevant.append(line.strip())\n'
                'print("Found", len(relevant), "relevant lines")\n'
                'for r in relevant[:5]:\n'
                '    print(r)\n'
                '```\n'
            )
        else:
            # Second iteration: extract an answer from the context
            # Try to find something that looks like an answer in the text
            answer = self._extract_answer_from_text(all_text)
            return f'Based on the context, the answer is:\n\nFINAL({answer})'

    def _vanilla_response(self, user_content: str, all_text: str) -> str:
        """Generate a vanilla (non-REPL) response."""
        answer = self._extract_answer_from_text(all_text)
        return answer

    def _extract_answer_from_text(self, text: str) -> str:
        """Extract a plausible answer from the combined text."""
        # Try to find a secret code pattern
        code_match = re.search(r'secret verification code is ([A-Z]+-\d+-[A-Z]+)', text)
        if code_match:
            return code_match.group(1)

        # Try hidden number
        num_match = re.search(r'hidden number[^0-9]*(\d{7})', text)
        if num_match:
            return num_match.group(1)

        # Try undercover agent name
        agent_match = re.search(r"agent's real name is ([A-Z][a-z]+ [A-Z][a-z]+)", text)
        if agent_match:
            return agent_match.group(1)

        # Try key finding
        finding_match = re.search(r'Researchers discovered that (.+?)\.', text)
        if finding_match:
            return finding_match.group(1)

        # Try award year
        award_match = re.search(r'In (\d{4}), [^,]+ received', text)
        if award_match:
            return award_match.group(1)

        # Try merger city
        merger_match = re.search(r'merger[^,]*took place in (\w+)', text)
        if merger_match:
            return merger_match.group(1)

        # Try multi-hop answers
        multi_match = re.search(r'headquartered in ([^,\.]+)', text)
        if multi_match:
            return multi_match.group(1)

        # Try to find a person name pattern after "leads" or "led"
        leader_match = re.search(r'(Dr\. \w+ \w+) leads', text)
        if leader_match:
            return leader_match.group(1)

        # Fallback
        return "Unable to determine"

    @property
    def call_count(self) -> int:
        return self._call_count

    def reset_call_count(self):
        self._call_count = 0


# ---------------------------------------------------------------------------
# Baseline implementations (Vanilla, Compaction, ReAct)
# ---------------------------------------------------------------------------

def run_vanilla(llm: MockLLM, document: str, question: str) -> dict:
    """Vanilla baseline: send the entire context + question in one call."""
    start = time.time()
    llm.reset_call_count()
    messages = [
        {"role": "system", "content": "Answer the question based on the provided context. Be concise."},
        {"role": "user", "content": f"Context:\n{document[:50000]}\n\nQuestion: {question}"},
    ]
    answer = llm.completion(messages, temperature=0.0)
    usage = llm.get_total_usage()
    return {
        "answer": answer,
        "tokens": usage.total_tokens,
        "time": time.time() - start,
        "calls": llm.call_count,
        "method": "Vanilla",
    }


def run_compaction(llm: MockLLM, document: str, question: str) -> dict:
    """Compaction baseline: chunk the document, summarize, then answer."""
    start = time.time()
    llm.reset_call_count()
    chunk_size = 10000
    chunks = [document[i:i + chunk_size] for i in range(0, len(document), chunk_size)]

    # Summarize each chunk
    summaries = []
    for chunk in chunks[:5]:  # limit for demo speed
        messages = [
            {"role": "system", "content": "Summarize the key facts from this text."},
            {"role": "user", "content": chunk},
        ]
        summary = llm.completion(messages)
        summaries.append(summary)

    # Answer from summaries
    combined = "\n\n".join(summaries)
    messages = [
        {"role": "system", "content": "Answer the question based on these summaries."},
        {"role": "user", "content": f"Summaries:\n{combined}\n\nQuestion: {question}"},
    ]
    answer = llm.completion(messages)
    usage = llm.get_total_usage()
    return {
        "answer": answer,
        "tokens": usage.total_tokens,
        "time": time.time() - start,
        "calls": llm.call_count,
        "method": "Compaction",
    }


def run_react(llm: MockLLM, document: str, question: str) -> dict:
    """ReAct baseline: think-act-observe loop without REPL."""
    start = time.time()
    llm.reset_call_count()

    messages = [
        {"role": "system", "content": (
            "You are an agent that answers questions using a think-act-observe loop. "
            "Think about what to do, take an action, and observe the result."
        )},
        {"role": "user", "content": (
            f"Document (first 20000 chars):\n{document[:20000]}\n\n"
            f"Question: {question}\n\n"
            "Think step by step and provide your answer."
        )},
    ]
    answer = llm.completion(messages)
    usage = llm.get_total_usage()
    return {
        "answer": answer,
        "tokens": usage.total_tokens,
        "time": time.time() - start,
        "calls": llm.call_count,
        "method": "ReAct",
    }


# ---------------------------------------------------------------------------
# Demo sections
# ---------------------------------------------------------------------------

def section_header(title: str):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}\n")


def demo_dataset_generation():
    """Demonstrate dataset generation for all three types."""
    section_header("1. DATASET GENERATION")
    datasets = {}

    # Needle-in-haystack
    print("  [Needle-in-Haystack] Generating with 10 paragraphs, code needle...")
    doc, question, answer = NeedleInHaystack.generate(
        num_paragraphs=10, needle_position=0.5, needle_type="code", seed=42
    )
    datasets["needle"] = (doc, question, answer)
    print(f"    Document length: {len(doc):,} chars")
    print(f"    Question: {question}")
    print(f"    Ground truth: {answer}")

    # Multi-hop QA
    print("\n  [Multi-Hop QA] Generating with 2 hops, 10 fillers...")
    doc, question, answer = MultiHopQA.generate(
        num_facts=2, num_hops=2, num_filler_paragraphs=10, seed=42
    )
    datasets["multihop"] = (doc, question, answer)
    print(f"    Document length: {len(doc):,} chars")
    print(f"    Question: {question}")
    print(f"    Ground truth: {answer}")

    # BrowseComp-Plus
    print("\n  [BrowseComp-Plus] Generating easy/science task...")
    doc, question, answer = BrowseCompPlus.generate(
        difficulty="easy", topic="science", seed=42, template_index=0
    )
    datasets["browsecomp"] = (doc, question, answer)
    print(f"    Document length: {len(doc):,} chars")
    print(f"    Question: {question}")
    print(f"    Ground truth: {answer}")

    print(f"\n  Generated {len(datasets)} datasets successfully.")
    return datasets


def demo_rlm_execution(datasets: dict, llm: MockLLM):
    """Demonstrate RLM execution with tracing on the needle-in-haystack task."""
    section_header("2. RLM EXECUTION WITH TRACING")

    doc, question, answer = datasets["needle"]
    print(f"  Task: Needle-in-Haystack")
    print(f"  Question: {question}")
    print(f"  Expected: {answer}")
    print()

    # Create a trace recorder
    recorder = TraceRecorder()

    # Create RLM with our mock LLM
    rlm = RLM(
        config=RLMConfig(
            backend="openai",
            model_name="mock-llm",
            max_depth=1,
            max_iterations=5,
            verbose=False,
        ),
        client=llm,
        trace_recorder=recorder,
    )

    # Run RLM
    result = rlm.completion(doc, root_prompt=question)
    print(f"  RLM Answer: {result.response[:100]}")
    print(f"  Iterations: {result.num_iterations}")
    print(f"  Total tokens: {result.usage_summary.total_tokens}")
    print(f"  Time: {result.execution_time:.3f}s")
    print(f"  Success: {result.success}")

    # Check correctness
    is_correct = contains_match(result.response, answer)
    print(f"  Correct (contains match): {is_correct}")

    return result, rlm.get_trace()


def demo_baseline_comparison(datasets: dict, llm: MockLLM):
    """Run baselines and compare results."""
    section_header("3. BASELINE COMPARISON")

    results_table = []

    for ds_name, (doc, question, answer) in datasets.items():
        print(f"\n  --- Dataset: {ds_name} ---")
        print(f"  Question: {question[:80]}...")
        print(f"  Ground truth: {answer}")
        print()

        # Run each baseline
        for baseline_name, baseline_fn in [
            ("Vanilla", run_vanilla),
            ("Compaction", run_compaction),
            ("ReAct", run_react),
        ]:
            # Reset LLM usage for fair comparison
            llm._total_usage = ModelUsage()
            result = baseline_fn(llm, doc, question)
            is_correct = contains_match(result["answer"], answer)
            f1 = f1_score(result["answer"], answer)
            results_table.append({
                "dataset": ds_name,
                "method": baseline_name,
                "correct": is_correct,
                "f1": f1,
                "tokens": result["tokens"],
                "time": result["time"],
                "calls": result["calls"],
            })
            status = "CORRECT" if is_correct else "WRONG"
            print(f"    {baseline_name:<12} {status:<8} f1={f1:.3f}  "
                  f"tokens={result['tokens']:>6}  calls={result['calls']}")

        # Also run RLM
        llm._total_usage = ModelUsage()
        recorder = TraceRecorder()
        rlm = RLM(
            config=RLMConfig(
                backend="openai",
                model_name="mock-llm",
                max_depth=1,
                max_iterations=5,
                verbose=False,
            ),
            client=llm,
            trace_recorder=recorder,
        )
        rlm_result = rlm.completion(doc, root_prompt=question)
        is_correct = contains_match(rlm_result.response, answer)
        f1 = f1_score(rlm_result.response, answer)
        results_table.append({
            "dataset": ds_name,
            "method": "RLM",
            "correct": is_correct,
            "f1": f1,
            "tokens": rlm_result.usage_summary.total_tokens,
            "time": rlm_result.execution_time,
            "calls": rlm_result.usage_summary.num_calls,
        })
        status = "CORRECT" if is_correct else "WRONG"
        print(f"    {'RLM':<12} {status:<8} f1={f1:.3f}  "
              f"tokens={rlm_result.usage_summary.total_tokens:>6}  "
              f"calls={rlm_result.usage_summary.num_calls}")

    # Print accuracy summary table
    print(f"\n\n  {'=' * 60}")
    print(f"  ACCURACY SUMMARY")
    print(f"  {'=' * 60}")
    print(f"\n  {'Method':<14} {'Dataset':<14} {'Correct':<10} {'F1':>6} {'Tokens':>8}")
    print(f"  {'-' * 14} {'-' * 14} {'-' * 10} {'-' * 6} {'-' * 8}")
    for r in results_table:
        correct_str = "Yes" if r["correct"] else "No"
        print(f"  {r['method']:<14} {r['dataset']:<14} {correct_str:<10} "
              f"{r['f1']:>6.3f} {r['tokens']:>8}")

    return results_table


def demo_trace_visualization(trace):
    """Show trace visualization capabilities."""
    section_header("4. TRACE VISUALIZATION")

    if trace is None:
        print("  No trace available (trace recording may not have completed).")
        print("  Skipping trace visualization.")
        return

    print("  Printing trace summary:\n")
    TraceVisualizer.print_summary(trace)

    print("\n  Printing trace timeline:\n")
    TraceVisualizer.print_timeline(trace)

    print("\n  Printing token breakdown:\n")
    TraceVisualizer.print_token_breakdown(trace)


def demo_prompt_indexer(datasets: dict):
    """Demonstrate the prompt indexer (TF-IDF search)."""
    section_header("5. PROMPT INDEXER (TF-IDF Search)")

    doc, question, answer = datasets["browsecomp"]

    print(f"  Indexing BrowseComp-Plus document ({len(doc):,} chars)...")
    indexer = PromptIndexer(chunk_size=2000, overlap=200)
    indexer.index(doc)

    stats = indexer.stats()
    print(f"  Index stats:")
    print(f"    Chunks: {stats['num_chunks']}")
    print(f"    Avg chunk size: {stats['avg_chunk_size']:.0f} chars")
    print(f"    Vocabulary size: {stats['vocabulary_size']}")
    print(f"    Build time: {stats['index_build_time']:.4f}s")

    print(f"\n  Searching for: '{question[:60]}...'")
    results = indexer.search(question, top_k=3)
    print(f"  Found {len(results)} relevant chunks:\n")
    for i, (chunk, score) in enumerate(results):
        preview = chunk[:120].replace("\n", " ")
        print(f"    [{i+1}] Score: {score:.4f}")
        print(f"        {preview}...")
        print()

    # Verify the answer can be found in the top results
    found_answer = any(answer.lower() in chunk.lower() for chunk, _ in results)
    print(f"  Answer '{answer}' found in top chunks: {found_answer}")


def demo_enhanced_rlm(datasets: dict, llm: MockLLM):
    """Demonstrate EnhancedRLM with budget control and indexing."""
    section_header("6. ENHANCED RLM (Budget Control + Indexing)")

    doc, question, answer = datasets["needle"]

    print(f"  Running EnhancedRLM with all enhancements enabled...")
    print(f"  Task: Needle-in-Haystack")
    print(f"  Question: {question}")
    print()

    # Reset LLM usage
    llm._total_usage = ModelUsage()

    enhanced = EnhancedRLM(
        config=RLMConfig(
            backend="openai",
            model_name="mock-llm",
            max_depth=1,
            max_iterations=5,
            max_timeout=60.0,
            max_tokens=100000,
            verbose=False,
        ),
        client=llm,
        enable_indexing=True,
        enable_budget=True,
        enable_async=True,
        enable_tracing=True,
        index_chunk_size=1000,
        index_overlap=100,
        budget_max_tokens=100000,
        budget_max_time=60.0,
    )

    result = enhanced.completion(doc, root_prompt=question)

    print(f"  Answer: {result.response[:100]}")
    print(f"  Iterations: {result.num_iterations}")
    print(f"  Tokens: {result.usage_summary.total_tokens}")
    print(f"  Time: {result.execution_time:.3f}s")

    # Print enhancement report
    report = enhanced.get_enhancement_report()
    print(f"\n  Enhancements enabled: {report['enhancements_enabled']}")

    if "index_stats" in report:
        idx = report["index_stats"]
        print(f"\n  Index stats:")
        print(f"    Chunks indexed: {idx['num_chunks']}")
        print(f"    Build time: {idx['index_build_time']:.4f}s")

    if "budget_report" in report:
        budget = report["budget_report"]
        print(f"\n  Budget report:")
        for key, val in budget.items():
            if isinstance(val, float):
                print(f"    {key}: {val:.3f}")
            else:
                print(f"    {key}: {val}")

    if "trace_report" in report:
        tr = report["trace_report"]
        print(f"\n  Trace report:")
        print(f"    Total iterations: {tr['total_iterations']}")
        print(f"    Productive ratio: {tr['productive_ratio']:.1%}")
        print(f"    Answer found: {tr['answer_found']}")

    is_correct = contains_match(result.response, answer)
    print(f"\n  Correct (contains match): {is_correct}")


def print_final_summary(results_table: list):
    """Print a final summary of everything that ran."""
    section_header("FINAL SUMMARY")

    print("  Components demonstrated:")
    print("    1. Dataset Generation")
    print("       - NeedleInHaystack (synthetic retrieval)")
    print("       - MultiHopQA (multi-hop reasoning)")
    print("       - BrowseCompPlus (cross-reference synthesis)")
    print("    2. RLM Execution with REPL loop and tracing")
    print("    3. Baseline Comparison")
    print("       - Vanilla (direct prompting)")
    print("       - Compaction (chunk + summarize + answer)")
    print("       - ReAct (think-act-observe loop)")
    print("    4. Trace Visualization (timeline, tokens, summary)")
    print("    5. Prompt Indexer (TF-IDF chunk retrieval)")
    print("    6. EnhancedRLM (budget control, indexing, async, tracing)")

    # Overall stats
    total_runs = len(results_table)
    correct_runs = sum(1 for r in results_table if r["correct"])
    total_tokens = sum(r["tokens"] for r in results_table)

    print(f"\n  Overall stats:")
    print(f"    Total method-dataset runs: {total_runs}")
    print(f"    Correct answers: {correct_runs}/{total_runs} ({100*correct_runs/max(total_runs,1):.0f}%)")
    print(f"    Total tokens consumed: {total_tokens:,}")

    # Per-method accuracy
    methods = sorted(set(r["method"] for r in results_table))
    print(f"\n  Per-method accuracy:")
    for method in methods:
        method_results = [r for r in results_table if r["method"] == method]
        method_correct = sum(1 for r in method_results if r["correct"])
        method_total = len(method_results)
        print(f"    {method:<14} {method_correct}/{method_total} "
              f"({100*method_correct/max(method_total,1):.0f}%)")

    print(f"\n  All demos completed successfully. No API keys were needed.")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print()
    print("=" * 70)
    print("  RLM INTEGRATION DEMO")
    print("  End-to-end pipeline using MockLLM (no API keys needed)")
    print("=" * 70)

    # Create the shared mock LLM
    llm = MockLLM(model_name="mock-llm")

    # 1. Generate datasets
    datasets = demo_dataset_generation()

    # 2. Run RLM with tracing
    rlm_result, trace = demo_rlm_execution(datasets, llm)

    # 3. Run baselines and compare
    results_table = demo_baseline_comparison(datasets, llm)

    # 4. Trace visualization
    demo_trace_visualization(trace)

    # 5. Prompt indexer
    demo_prompt_indexer(datasets)

    # 6. Enhanced RLM
    demo_enhanced_rlm(datasets, llm)

    # Final summary
    print_final_summary(results_table)


if __name__ == "__main__":
    main()
