"""
Vanilla (direct-prompting) baseline.

Truncates the document to fit the model's context window, sends the
question together with the (possibly truncated) document as a single
prompt, and returns the answer verbatim.
"""

import time
from typing import Dict

from rlm.clients.base_lm import BaseLM
from .base_baseline import BaseBaseline


class VanillaBaseline(BaseBaseline):
    """Single-shot prompting baseline."""

    def __init__(
        self,
        client: BaseLM,
        model_name: str,
        verbose: bool = True,
        max_chars: int = 500_000,
    ):
        """
        Args:
            client: LLM client implementing ``BaseLM``.
            model_name: Model identifier string.
            verbose: Print progress.
            max_chars: Maximum characters to keep from the document.
                       Characters beyond this limit are truncated.
        """
        super().__init__(client, model_name, verbose=verbose)
        self.max_chars = max_chars

    # ------------------------------------------------------------------ #
    # BaseBaseline interface
    # ------------------------------------------------------------------ #

    def run(self, document: str, question: str) -> Dict:
        if self.verbose:
            print(f"[VanillaBaseline] Answering with up to {self.max_chars} chars of context ...")

        start = time.time()

        # Truncate
        truncated = document[: self.max_chars]
        if len(document) > self.max_chars:
            truncated += (
                f"\n\n[... document truncated at {self.max_chars} chars; "
                f"full length is {len(document)} chars ...]"
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the question based on the provided context. "
                    "Be concise and accurate."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{truncated}\n\nQuestion: {question}",
            },
        ]

        answer = self._call_llm(messages)
        usage = self._get_usage()
        elapsed = time.time() - start

        if self.verbose:
            print(f"[VanillaBaseline] Done in {elapsed:.2f}s, {usage.total_tokens} tokens")

        return self._make_result(
            answer=answer,
            elapsed=elapsed,
            total_tokens=usage.total_tokens,
            num_calls=1,
        )
