"""
Abstract base class for all baselines.

Every baseline shares the same ``run`` interface so that the evaluation
harness can treat them interchangeably with each other and with RLM.
"""

from abc import ABC, abstractmethod
import time
from typing import Dict

from rlm.clients.base_lm import BaseLM
from rlm.core.types import ModelUsage


class BaseBaseline(ABC):
    """Common interface that every baseline must implement."""

    def __init__(self, client: BaseLM, model_name: str, verbose: bool = True):
        """
        Args:
            client: An LLM client that implements ``BaseLM``.
            model_name: Human-readable model identifier (e.g. "gpt-4o-mini").
            verbose: Whether to print progress information.
        """
        self.client = client
        self.model_name = model_name
        self.verbose = verbose

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @abstractmethod
    def run(self, document: str, question: str) -> Dict:
        """
        Run the baseline on a document/question pair.

        Returns a dict with at least the following keys:
            method   (str)   - name of the baseline
            answer   (str)   - the generated answer
            time     (float) - wall-clock seconds
            tokens   (int)   - total tokens consumed
            calls    (int)   - number of LLM calls made
            correct  (bool|None) - to be filled in later by the evaluator
        """
        ...

    # ------------------------------------------------------------------ #
    # Helpers available to all subclasses
    # ------------------------------------------------------------------ #

    @property
    def method_name(self) -> str:
        return self.__class__.__name__

    def _call_llm(self, messages, temperature: float = 0.0) -> str:
        """Make a single LLM call and return the response text."""
        return self.client.completion(messages, temperature=temperature)

    def _get_usage(self) -> ModelUsage:
        """Retrieve token usage from the most recent LLM call."""
        return self.client.get_last_usage()

    def _make_result(
        self,
        answer: str,
        elapsed: float,
        total_tokens: int,
        num_calls: int,
    ) -> Dict:
        """Build the standardised result dict."""
        return {
            "method": self.method_name,
            "answer": answer,
            "time": round(elapsed, 4),
            "tokens": total_tokens,
            "calls": num_calls,
            "correct": None,  # filled by evaluator
        }
