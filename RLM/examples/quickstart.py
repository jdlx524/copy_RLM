"""
RLM Quickstart Example

Demonstrates the basic RLM usage: needle-in-a-haystack search
over a long synthetic document.

Usage:
    # With OpenAI API key set:
    export OPENAI_API_KEY="your-key"
    python examples/quickstart.py

    # With local model via Ollama:
    python examples/quickstart.py --backend openai --base-url http://localhost:11434/v1 --model llama3.1
"""

import sys
import os
import argparse
import random

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlm import RLM
from rlm.core.types import RLMConfig


def generate_haystack(num_paragraphs: int = 200, needle: str = "The secret code is ALPHA-7749.") -> str:
    """Generate a long document with a hidden needle."""
    topics = [
        "The history of ancient civilizations spans thousands of years, encompassing the rise and fall of great empires.",
        "Modern technology has transformed the way we communicate, work, and live our daily lives.",
        "Climate change represents one of the most significant challenges facing humanity in the 21st century.",
        "The study of quantum mechanics has revealed fundamental truths about the nature of reality.",
        "Economic theories have evolved significantly since the works of Adam Smith and David Ricardo.",
        "The human genome project opened new frontiers in medicine and our understanding of biology.",
        "Artificial intelligence continues to advance rapidly, raising both opportunities and concerns.",
        "Space exploration has captured human imagination since the early days of the space race.",
        "The Renaissance period marked a profound cultural transformation in European history.",
        "Ocean ecosystems are among the most complex and least understood environments on Earth.",
    ]

    paragraphs = []
    for i in range(num_paragraphs):
        topic = random.choice(topics)
        # Generate a paragraph with some variation
        para = f"[Paragraph {i+1}] {topic} "
        para += " ".join([
            f"This relates to various aspects of {'science' if i % 3 == 0 else 'society' if i % 3 == 1 else 'culture'}."
            for _ in range(random.randint(3, 8))
        ])
        paragraphs.append(para)

    # Insert needle at a random position in the second half
    insert_pos = random.randint(num_paragraphs // 2, num_paragraphs - 1)
    paragraphs[insert_pos] = f"[Paragraph {insert_pos+1}] {needle} This information is critically important."

    return "\n\n".join(paragraphs)


def main():
    parser = argparse.ArgumentParser(description="RLM Quickstart")
    parser.add_argument("--backend", default="openai", choices=["openai", "huggingface"])
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--base-url", default=None, help="Custom API base URL (e.g., for Ollama)")
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=15)
    parser.add_argument("--num-paragraphs", type=int, default=200)
    args = parser.parse_args()

    # Generate test document
    print("Generating haystack document...")
    document = generate_haystack(num_paragraphs=args.num_paragraphs)
    print(f"Document: {len(document)} chars, ~{len(document)//4} tokens")

    # Build config
    backend_kwargs = {}
    if args.base_url:
        backend_kwargs["base_url"] = args.base_url

    config = RLMConfig(
        backend=args.backend,
        model_name=args.model,
        max_depth=args.max_depth,
        max_iterations=args.max_iterations,
        verbose=True,
        backend_kwargs=backend_kwargs,
    )

    # Create RLM and run
    rlm = RLM(config=config)
    result = rlm.completion(
        prompt=document,
        root_prompt="Find the secret code hidden in this document. Return ONLY the code.",
    )

    print(f"\n{'='*60}")
    print(f"Answer: {result.response}")
    print(f"Success: {result.success}")
    print(f"Iterations: {result.num_iterations}")
    print(f"Time: {result.execution_time:.1f}s")
    print(f"Total tokens: {result.usage_summary.total_tokens}")
    print(f"LLM calls: {result.usage_summary.num_calls}")
    if result.usage_summary.total_cost_usd > 0:
        print(f"Cost: ${result.usage_summary.total_cost_usd:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
