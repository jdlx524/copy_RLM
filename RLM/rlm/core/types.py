"""
Type definitions for the RLM system.
Mirrors the reference implementation's type system (rlm/core/types.py).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import time


@dataclass
class RLMConfig:
    """Configuration for an RLM instance."""
    # LLM backend
    backend: str = "openai"                  # "openai", "huggingface"
    model_name: str = "gpt-4o-mini"          # Model identifier
    recursive_model_name: Optional[str] = None  # Model for subcalls (defaults to model_name)

    # Environment
    environment: str = "local"               # "local" only for now

    # Recursion limits
    max_iterations: int = 30                 # Max REPL iterations per call
    max_depth: int = 1                       # Max recursion depth (0-indexed; depth >= max_depth => plain LM)
    max_errors: int = 3                      # Max consecutive errors before abort

    # Budget limits
    max_budget: Optional[float] = None       # USD limit
    max_timeout: Optional[float] = None      # Seconds limit
    max_tokens: Optional[int] = None         # Total token limit

    # Output control
    max_output_chars: int = 20000            # Max chars per code execution output
    verbose: bool = True                     # Print progress

    # Backend kwargs
    backend_kwargs: Dict[str, Any] = field(default_factory=dict)

    # Custom tools to inject into REPL
    custom_tools: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.recursive_model_name is None:
            self.recursive_model_name = self.model_name


@dataclass
class ModelUsage:
    """Token usage for a single LLM call."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class UsageSummary:
    """Aggregate usage across all LLM calls in an RLM session."""
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    num_calls: int = 0

    def add(self, usage: ModelUsage):
        self.total_prompt_tokens += usage.prompt_tokens
        self.total_completion_tokens += usage.completion_tokens
        self.total_tokens += usage.total_tokens
        self.total_cost_usd += usage.cost_usd
        self.num_calls += 1


@dataclass
class REPLResult:
    """Result of executing code in the REPL."""
    stdout: str = ""
    stderr: str = ""
    locals_snapshot: Dict[str, str] = field(default_factory=dict)  # var_name -> repr
    execution_time: float = 0.0
    rlm_calls: int = 0                       # Number of llm_query/rlm_query calls made
    final_answer: Optional[str] = None       # If FINAL_VAR was called
    error: bool = False


@dataclass
class CodeBlock:
    """A code block extracted from LLM response + its execution result."""
    code: str
    result: Optional[REPLResult] = None


@dataclass
class RLMIteration:
    """One iteration of the RLM loop."""
    iteration: int
    prompt_messages: List[Dict[str, str]]
    response: str
    code_blocks: List[CodeBlock]
    final_answer: Optional[str] = None
    iteration_time: float = 0.0
    usage: Optional[ModelUsage] = None


@dataclass
class RLMMetadata:
    """Full metadata for an RLM execution (the trace)."""
    iterations: List[RLMIteration] = field(default_factory=list)
    depth: int = 0
    total_time: float = 0.0
    model: str = ""
    config: Optional[Dict[str, Any]] = None

    # Trace data for analysis / distillation
    accessed_spans: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class RLMChatCompletion:
    """Final result returned by RLM.completion()."""
    prompt: str
    root_prompt: str
    response: str                            # The final answer
    usage_summary: UsageSummary = field(default_factory=UsageSummary)
    execution_time: float = 0.0
    metadata: Optional[RLMMetadata] = None
    model: str = ""
    depth: int = 0
    num_iterations: int = 0
    success: bool = True
    error_message: Optional[str] = None
