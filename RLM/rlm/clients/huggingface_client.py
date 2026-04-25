"""
HuggingFace Transformers client for RLM.

Runs models locally using the HuggingFace transformers library.
Supports any causal LM model (GPT-2, LLaMA, Mistral, Qwen, etc.).
"""

from typing import Dict, List, Optional
from .base_lm import BaseLM


class HuggingFaceClient(BaseLM):
    """HuggingFace local inference client."""

    def __init__(
        self,
        model_name: str = "gpt2",
        device: str = "auto",
        torch_dtype: str = "float16",
        max_new_tokens: int = 2048,
        **kwargs,
    ):
        super().__init__(model_name)
        self.max_new_tokens = max_new_tokens

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError(
                "transformers and torch required. Install with: "
                "pip install transformers torch"
            )

        # Map dtype string to torch dtype
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        dtype = dtype_map.get(torch_dtype, torch.float16)

        print(f"Loading model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device,
            **kwargs,
        )
        self.model.eval()

        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.device = self.model.device
        print(f"Model loaded on {self.device}")

    def completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate completion using local HuggingFace model."""
        import torch

        # Format messages into a single prompt
        # Use chat template if available, otherwise concatenate
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            # Fallback: simple concatenation
            prompt = self._format_messages_simple(messages)

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_length = inputs["input_ids"].shape[1]

        # Generate
        max_new = max_tokens or self.max_new_tokens
        gen_kwargs = {
            "max_new_tokens": max_new,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        # Decode only the generated tokens
        generated_ids = outputs[0][input_length:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Update usage
        completion_tokens = len(generated_ids)
        self._update_usage(input_length, completion_tokens)

        return text

    def _format_messages_simple(self, messages: List[Dict[str, str]]) -> str:
        """Simple message formatting fallback."""
        parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                parts.append(f"System: {content}\n")
            elif role == "user":
                parts.append(f"User: {content}\n")
            elif role == "assistant":
                parts.append(f"Assistant: {content}\n")
        parts.append("Assistant: ")
        return "\n".join(parts)
