"""
Base environment interface for RLM.

Defines the abstract interface that all execution environments must implement.
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional
from ..core.types import REPLResult


class BaseEnv(ABC):
    """Abstract base class for RLM execution environments."""

    @abstractmethod
    def setup(
        self,
        context: str,
        llm_query_fn: Callable,
        llm_query_batched_fn: Callable,
        rlm_query_fn: Optional[Callable] = None,
        rlm_query_batched_fn: Optional[Callable] = None,
        custom_tools: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the environment with context and callable functions.

        Args:
            context: The full input text to store as `context` variable
            llm_query_fn: Function for single LLM queries
            llm_query_batched_fn: Function for batched LLM queries
            rlm_query_fn: Function for recursive RLM queries
            rlm_query_batched_fn: Function for batched recursive RLM queries
            custom_tools: Additional functions to inject into the REPL namespace
        """
        pass

    @abstractmethod
    def execute(self, code: str) -> REPLResult:
        """
        Execute a code block in the environment.

        Args:
            code: Python code string to execute

        Returns:
            REPLResult with stdout, stderr, variable snapshots, etc.
        """
        pass

    @abstractmethod
    def get_variable(self, name: str) -> Any:
        """Get a variable's value from the environment."""
        pass

    @abstractmethod
    def cleanup(self):
        """Clean up temporary resources."""
        pass
