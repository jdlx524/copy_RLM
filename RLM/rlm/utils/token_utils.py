"""
Token counting utilities.

Provides approximate token counting for budget management.
"""

from typing import Optional


# Approximate context limits for common models
MODEL_CONTEXT_LIMITS = {
    # OpenAI
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-4-turbo": 128000,
    "gpt-4": 8192,
    "gpt-3.5-turbo": 16384,
    "o1": 200000,
    "o1-mini": 128000,
    "o3-mini": 200000,
    # Anthropic
    "claude-3-opus": 200000,
    "claude-3-sonnet": 200000,
    "claude-3-haiku": 200000,
    "claude-3.5-sonnet": 200000,
    "claude-4-sonnet": 200000,
    # Open source
    "llama-3-8b": 8192,
    "llama-3-70b": 8192,
    "llama-3.1-8b": 131072,
    "llama-3.1-70b": 131072,
    "mistral-7b": 32768,
    "mixtral-8x7b": 32768,
    "qwen2.5-7b": 131072,
    "qwen2.5-72b": 131072,
}

# Approximate cost per 1M tokens (input, output) in USD
MODEL_COSTS = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-3.5-turbo": (0.50, 1.50),
}


def count_tokens(text: str, model: Optional[str] = None) -> int:
    """
    Approximate token count for a string.

    Uses tiktoken if available, otherwise falls back to word-based estimate.

    Args:
        text: The text to count tokens for
        model: Optional model name for model-specific tokenization

    Returns:
        Approximate token count
    """
    try:
        import tiktoken
        encoding = tiktoken.encoding_for_model(model or "gpt-4o")
        return len(encoding.encode(text))
    except (ImportError, KeyError):
        # Fallback: ~4 characters per token (rough approximation)
        return len(text) // 4


def get_context_limit(model: str) -> int:
    """Get the context window size for a model."""
    # Check exact match
    if model in MODEL_CONTEXT_LIMITS:
        return MODEL_CONTEXT_LIMITS[model]

    # Check partial match
    for key, limit in MODEL_CONTEXT_LIMITS.items():
        if key in model.lower():
            return limit

    # Default
    return 128000


def estimate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    model: str,
) -> float:
    """Estimate cost in USD for a set of tokens."""
    if model in MODEL_COSTS:
        input_rate, output_rate = MODEL_COSTS[model]
        return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000
    return 0.0
