"""
TraceRecorder - Records every action in an RLM execution for later replay.

Captures LLM calls, code executions, subcall boundaries, budget checks,
span accesses, and final answers into a structured ExecutionTrace that
can be serialized to JSON and replayed deterministically.
"""

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class TraceEvent:
    """A single recorded event in an RLM execution trace."""
    timestamp: float
    event_type: str  # "llm_call", "code_exec", "repl_output", "subcall_start",
                     # "subcall_end", "final_answer", "budget_check", "error",
                     # "span_access"
    depth: int
    iteration: int
    data: Dict[str, Any]
    duration: float = 0.0

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "depth": self.depth,
            "iteration": self.iteration,
            "data": self.data,
            "duration": self.duration,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'TraceEvent':
        return cls(
            timestamp=d["timestamp"],
            event_type=d["event_type"],
            depth=d["depth"],
            iteration=d["iteration"],
            data=d["data"],
            duration=d.get("duration", 0.0),
        )


@dataclass
class ExecutionTrace:
    """
    Complete trace of an RLM execution session.

    Contains all events plus metadata needed to replay
    or analyze the execution.
    """
    session_id: str
    config: dict
    events: List[TraceEvent]
    root_prompt: str
    context_hash: str       # SHA256 of context (don't store full context)
    context_length: int
    final_answer: Optional[str] = None
    total_time: float = 0.0
    total_tokens: int = 0

    def save(self, path: str):
        """Save the trace to a JSON file."""
        data = {
            "session_id": self.session_id,
            "config": self.config,
            "events": [e.to_dict() for e in self.events],
            "root_prompt": self.root_prompt,
            "context_hash": self.context_hash,
            "context_length": self.context_length,
            "final_answer": self.final_answer,
            "total_time": self.total_time,
            "total_tokens": self.total_tokens,
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> 'ExecutionTrace':
        """Load a trace from a JSON file."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(
            session_id=data["session_id"],
            config=data["config"],
            events=[TraceEvent.from_dict(e) for e in data["events"]],
            root_prompt=data["root_prompt"],
            context_hash=data["context_hash"],
            context_length=data["context_length"],
            final_answer=data.get("final_answer"),
            total_time=data.get("total_time", 0.0),
            total_tokens=data.get("total_tokens", 0),
        )

    def get_events_by_type(self, event_type: str) -> List[TraceEvent]:
        """Filter events by type."""
        return [e for e in self.events if e.event_type == event_type]

    def get_events_at_depth(self, depth: int) -> List[TraceEvent]:
        """Filter events by depth level."""
        return [e for e in self.events if e.depth == depth]


class TraceRecorder:
    """
    Records every action in an RLM execution for later replay.

    Usage:
        recorder = TraceRecorder()
        recorder.start(session_id, config, root_prompt, context)
        # ... record events during execution ...
        trace = recorder.finish(final_answer, total_tokens)
        trace.save("my_trace.json")
    """

    def __init__(self):
        self._events: List[TraceEvent] = []
        self._start_time: Optional[float] = None
        self._session_id: str = ""
        self._config: dict = {}
        self._root_prompt: str = ""
        self._context_hash: str = ""
        self._context_length: int = 0
        self._recording: bool = False

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start(self, session_id: str, config: dict, root_prompt: str, context: str):
        """Start recording a new trace."""
        self._session_id = session_id
        self._config = config
        self._root_prompt = root_prompt
        self._context_hash = hashlib.sha256(context.encode('utf-8')).hexdigest()
        self._context_length = len(context)
        self._start_time = time.time()
        self._events = []
        self._recording = True

    def _record(self, event_type: str, depth: int, iteration: int,
                data: dict, duration: float = 0.0):
        """Internal: append a TraceEvent."""
        if not self._recording:
            return
        elapsed = time.time() - self._start_time if self._start_time else 0.0
        self._events.append(TraceEvent(
            timestamp=elapsed,
            event_type=event_type,
            depth=depth,
            iteration=iteration,
            data=data,
            duration=duration,
        ))

    def record_llm_call(self, depth: int, iteration: int,
                        messages: list, response: str,
                        usage: dict, duration: float):
        """Record an LLM API call."""
        # Store a summary of messages to keep trace size reasonable
        msg_summary = []
        for m in messages:
            content = m.get("content", "")
            msg_summary.append({
                "role": m.get("role", "unknown"),
                "content_length": len(content),
                "content_preview": content[:200],
            })
        self._record("llm_call", depth, iteration, {
            "messages_summary": msg_summary,
            "response": response,
            "response_length": len(response),
            "usage": usage,
        }, duration=duration)

    def record_code_exec(self, depth: int, iteration: int,
                         code: str, stdout: str, stderr: str,
                         duration: float, error: bool = False):
        """Record a REPL code execution."""
        self._record("code_exec", depth, iteration, {
            "code": code,
            "stdout": stdout[:5000],   # Truncate long outputs
            "stderr": stderr[:2000],
            "error": error,
        }, duration=duration)

    def record_subcall_start(self, depth: int, iteration: int,
                             prompt_preview: str):
        """Record start of a recursive subcall."""
        self._record("subcall_start", depth, iteration, {
            "prompt_preview": prompt_preview[:500],
        })

    def record_subcall_end(self, depth: int, iteration: int,
                           response_preview: str, tokens: int):
        """Record end of a recursive subcall."""
        self._record("subcall_end", depth, iteration, {
            "response_preview": response_preview[:500],
            "tokens": tokens,
        })

    def record_final_answer(self, depth: int, iteration: int, answer: str):
        """Record that a final answer was found."""
        self._record("final_answer", depth, iteration, {
            "answer": answer,
        })

    def record_budget_check(self, depth: int, iteration: int,
                            action: str, remaining: dict):
        """Record a budget controller decision."""
        self._record("budget_check", depth, iteration, {
            "action": action,
            "remaining": remaining,
        })

    def record_span_access(self, depth: int, iteration: int,
                           start: int, end: int):
        """Record a context span access (for analysis)."""
        self._record("span_access", depth, iteration, {
            "start": start,
            "end": end,
            "length": end - start,
        })

    def record_error(self, depth: int, iteration: int,
                     error_type: str, error_msg: str):
        """Record an error event."""
        self._record("error", depth, iteration, {
            "error_type": error_type,
            "error_message": error_msg,
        })

    def finish(self, final_answer: Optional[str],
               total_tokens: int) -> ExecutionTrace:
        """Finish recording and return the complete trace."""
        total_time = time.time() - self._start_time if self._start_time else 0.0
        self._recording = False
        return ExecutionTrace(
            session_id=self._session_id,
            config=self._config,
            events=list(self._events),
            root_prompt=self._root_prompt,
            context_hash=self._context_hash,
            context_length=self._context_length,
            final_answer=final_answer,
            total_time=total_time,
            total_tokens=total_tokens,
        )
