from .base_lm import BaseLM
from .openai_client import OpenAIClient
from .huggingface_client import HuggingFaceClient


def get_client(backend: str, **kwargs) -> BaseLM:
    """Factory function to get the appropriate LLM client."""
    if backend == "openai":
        return OpenAIClient(**kwargs)
    elif backend == "huggingface":
        return HuggingFaceClient(**kwargs)
    else:
        raise ValueError(f"Unknown backend: {backend}. Supported: 'openai', 'huggingface'")
