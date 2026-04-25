"""
RLM - Recursive Language Models

A reimplementation of Recursive Language Models (Zhang et al., 2025)
with MiniTorch integration for the CMU 11-868 LLM Systems course.

Core idea: Instead of feeding an entire long document into the LLM's context,
RLM stores it as an external variable in a Python REPL. The LLM generates code
to inspect, decompose, and recursively process the document.
"""

from .core.rlm import RLM
from .core.types import RLMChatCompletion, RLMConfig
from .enhancements import EnhancedRLM
from .tracing import TraceRecorder, TraceEvent, ExecutionTrace, TraceReplayer, ReplayResult, TraceVisualizer

__version__ = "0.1.0"
__all__ = [
    "RLM",
    "RLMChatCompletion",
    "RLMConfig",
    "EnhancedRLM",
    "TraceRecorder",
    "TraceEvent",
    "ExecutionTrace",
    "TraceReplayer",
    "ReplayResult",
    "TraceVisualizer",
]
