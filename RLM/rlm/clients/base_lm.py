"""
Base LLM client interface.

All LLM backends (OpenAI, HuggingFace, MiniTorch) implement this interface.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from ..core.types import ModelUsage


class BaseLM(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, model_name: str, **kwargs):
        self.model_name = model_name
        self._total_usage = ModelUsage()
        self._last_usage = ModelUsage()

    @abstractmethod
    def completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Send a chat completion request.

        Args:
            messages: List of {"role": "system"|"user"|"assistant", "content": "..."}
            temperature: Sampling temperature
            max_tokens: Max tokens to generate

        Returns:
            The assistant's response text
        """
        pass

    def get_last_usage(self) -> ModelUsage:
        """Get token usage from the last call."""
        return self._last_usage

    def get_total_usage(self) -> ModelUsage:
        """Get cumulative token usage."""
        return self._total_usage

    def _update_usage(self, prompt_tokens: int, completion_tokens: int, cost: float = 0.0):
        """Update usage tracking after a call."""
        self._last_usage = ModelUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=cost,
        )
        self._total_usage.prompt_tokens += prompt_tokens
        self._total_usage.completion_tokens += completion_tokens
        self._total_usage.total_tokens += prompt_tokens + completion_tokens
        self._total_usage.cost_usd += cost
