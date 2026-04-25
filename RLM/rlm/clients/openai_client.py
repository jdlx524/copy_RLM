"""
OpenAI API client for RLM.

Supports OpenAI, Azure OpenAI, and any OpenAI-compatible API
(vLLM, Ollama, LiteLLM, etc.) via base_url override.
"""

from typing import Dict, List, Optional
from .base_lm import BaseLM
from ..utils.token_utils import estimate_cost


class OpenAIClient(BaseLM):
    """OpenAI API client."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        organization: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(model_name)
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai package required. Install with: pip install openai"
            )

        client_kwargs = {}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url
        if organization:
            client_kwargs["organization"] = organization

        self.client = OpenAI(**client_kwargs)

    def completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Send a chat completion request to OpenAI."""
        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens:
            kwargs["max_tokens"] = max_tokens

        response = self.client.chat.completions.create(**kwargs)

        # Extract response text
        text = response.choices[0].message.content or ""

        # Update usage
        if response.usage:
            cost = estimate_cost(
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
                self.model_name,
            )
            self._update_usage(
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
                cost,
            )
        else:
            # Estimate if usage not provided
            from ..utils.token_utils import count_tokens
            prompt_text = " ".join(m["content"] for m in messages)
            self._update_usage(
                count_tokens(prompt_text, self.model_name),
                count_tokens(text, self.model_name),
            )

        return text
