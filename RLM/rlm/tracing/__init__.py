"""
RLM Tracing - Deterministic replay and debugging for RLM executions.

Logs every REPL action (executed code, accessed spans, subcall prompts/outputs,
budgets) for deterministic replay and debugging.
"""

from .recorder import TraceRecorder, TraceEvent, ExecutionTrace
from .replayer import TraceReplayer, ReplayResult
from .visualizer import TraceVisualizer

__all__ = [
    "TraceRecorder",
    "TraceEvent",
    "ExecutionTrace",
    "TraceReplayer",
    "ReplayResult",
    "TraceVisualizer",
]
