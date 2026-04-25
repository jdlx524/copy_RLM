"""
TraceReplayer - Replays a recorded trace without making actual LLM calls.

Uses the recorded LLM responses from the trace to drive execution,
while running code blocks in a real REPL. This enables:
- Deterministic replay for debugging
- Comparison between original and replayed outputs
- Offline analysis of execution behavior
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .recorder import ExecutionTrace, TraceEvent
from ..environments.local_repl import LocalREPL


@dataclass
class ReplayResult:
    """Result of replaying an execution trace."""
    final_answer: str
    matches_original: bool
    events_replayed: int
    code_outputs_matched: int     # how many code outputs matched original
    code_outputs_differed: int    # how many differed
    timeline: List[dict] = field(default_factory=list)


class TraceReplayer:
    """
    Replays a recorded execution trace deterministically.

    Uses cached LLM responses from the trace instead of making real API calls.
    Code blocks are executed in a real REPL to verify determinism.

    Usage:
        trace = ExecutionTrace.load("my_trace.json")
        replayer = TraceReplayer(trace)
        result = replayer.replay(context)
    """

    def __init__(self, trace: ExecutionTrace):
        self.trace = trace
        self._llm_responses: List[str] = self._extract_llm_responses()

    def _extract_llm_responses(self) -> List[str]:
        """Extract LLM responses from trace events in order."""
        responses = []
        for event in self.trace.events:
            if event.event_type == "llm_call":
                responses.append(event.data.get("response", ""))
        return responses

    def replay(self, context: str, verbose: bool = True) -> ReplayResult:
        """
        Replay the trace using recorded LLM responses.

        Executes code blocks in a real REPL but uses cached LLM outputs.
        Returns a ReplayResult with comparison data.

        Args:
            context: The original context document (needed for REPL setup).
            verbose: Print progress during replay.
        """
        if verbose:
            print(f"Replaying trace {self.trace.session_id} "
                  f"({len(self.trace.events)} events)")

        # Set up REPL with a mock llm_query that returns recorded responses
        llm_call_idx = [0]

        def mock_llm_query(prompt: str) -> str:
            # Return from subcall responses if available
            if llm_call_idx[0] < len(self._llm_responses):
                resp = self._llm_responses[llm_call_idx[0]]
                llm_call_idx[0] += 1
                return resp
            return "FINAL(replay exhausted recorded responses)"

        repl = LocalREPL(timeout=30.0)
        repl.setup(
            context=context,
            llm_query_fn=mock_llm_query,
            llm_query_batched_fn=lambda ps: [mock_llm_query(p) for p in ps],
        )

        timeline = []
        code_outputs_matched = 0
        code_outputs_differed = 0
        replay_answer = None
        events_replayed = 0

        try:
            for event in self.trace.events:
                events_replayed += 1

                if event.event_type == "code_exec":
                    code = event.data.get("code", "")
                    original_stdout = event.data.get("stdout", "")
                    original_error = event.data.get("error", False)

                    # Execute in real REPL
                    result = repl.execute(code)

                    # Compare outputs
                    replay_stdout = result.stdout
                    matched = (replay_stdout.strip() == original_stdout.strip()
                               and result.error == original_error)

                    if matched:
                        code_outputs_matched += 1
                    else:
                        code_outputs_differed += 1

                    timeline.append({
                        "event_type": "code_exec",
                        "depth": event.depth,
                        "iteration": event.iteration,
                        "code_preview": code[:100],
                        "original_stdout": original_stdout[:200],
                        "replay_stdout": replay_stdout[:200],
                        "matched": matched,
                    })

                    if verbose and not matched:
                        print(f"  DIFF at iter {event.iteration}: "
                              f"original={original_stdout[:60]!r} "
                              f"replay={replay_stdout[:60]!r}")

                    # Check for final answer from REPL
                    if result.final_answer is not None:
                        replay_answer = result.final_answer

                elif event.event_type == "llm_call":
                    timeline.append({
                        "event_type": "llm_call",
                        "depth": event.depth,
                        "iteration": event.iteration,
                        "response_length": event.data.get("response_length", 0),
                        "duration": event.duration,
                    })

                elif event.event_type == "final_answer":
                    if replay_answer is None:
                        replay_answer = event.data.get("answer", "")
                    timeline.append({
                        "event_type": "final_answer",
                        "depth": event.depth,
                        "iteration": event.iteration,
                        "answer": event.data.get("answer", ""),
                    })

                elif event.event_type in ("subcall_start", "subcall_end",
                                           "budget_check", "span_access", "error"):
                    timeline.append({
                        "event_type": event.event_type,
                        "depth": event.depth,
                        "iteration": event.iteration,
                        "data": event.data,
                    })

        finally:
            repl.cleanup()

        if replay_answer is None:
            replay_answer = ""

        matches_original = (
            replay_answer.strip() == (self.trace.final_answer or "").strip()
        )

        if verbose:
            status = "MATCH" if matches_original else "MISMATCH"
            print(f"Replay complete: {events_replayed} events, "
                  f"{code_outputs_matched} matched, "
                  f"{code_outputs_differed} differed [{status}]")

        return ReplayResult(
            final_answer=replay_answer,
            matches_original=matches_original,
            events_replayed=events_replayed,
            code_outputs_matched=code_outputs_matched,
            code_outputs_differed=code_outputs_differed,
            timeline=timeline,
        )

    def get_timeline(self) -> List[dict]:
        """Get a structured timeline of events for visualization."""
        timeline = []
        for event in self.trace.events:
            entry = {
                "timestamp": event.timestamp,
                "event_type": event.event_type,
                "depth": event.depth,
                "iteration": event.iteration,
                "duration": event.duration,
            }
            # Add summary based on event type
            if event.event_type == "llm_call":
                entry["summary"] = (
                    f"LLM response ({event.data.get('response_length', 0)} chars)"
                )
            elif event.event_type == "code_exec":
                code = event.data.get("code", "")
                entry["summary"] = f"Execute: {code[:80]}..."
            elif event.event_type == "final_answer":
                ans = event.data.get("answer", "")
                entry["summary"] = f"FINAL: {ans[:80]}"
            elif event.event_type == "subcall_start":
                entry["summary"] = (
                    f"Subcall: {event.data.get('prompt_preview', '')[:80]}"
                )
            elif event.event_type == "subcall_end":
                entry["summary"] = (
                    f"Subcall done ({event.data.get('tokens', 0)} tokens)"
                )
            elif event.event_type == "budget_check":
                entry["summary"] = (
                    f"Budget: {event.data.get('action', '')} "
                    f"remaining={event.data.get('remaining', {})}"
                )
            elif event.event_type == "span_access":
                entry["summary"] = (
                    f"Span [{event.data.get('start', 0)}:"
                    f"{event.data.get('end', 0)}]"
                )
            elif event.event_type == "error":
                entry["summary"] = (
                    f"Error: {event.data.get('error_type', '')}: "
                    f"{event.data.get('error_message', '')[:80]}"
                )
            else:
                entry["summary"] = str(event.data)[:80]
            timeline.append(entry)
        return timeline

    def compare_with_live(self, live_result) -> dict:
        """
        Compare a replay with a live execution result.

        Args:
            live_result: An RLMChatCompletion from a live execution.

        Returns:
            A dict with comparison details.
        """
        trace_answer = (self.trace.final_answer or "").strip()
        live_answer = (live_result.response or "").strip()

        return {
            "trace_answer": trace_answer,
            "live_answer": live_answer,
            "answers_match": trace_answer == live_answer,
            "trace_tokens": self.trace.total_tokens,
            "live_tokens": live_result.usage_summary.total_tokens,
            "trace_time": self.trace.total_time,
            "live_time": live_result.execution_time,
            "trace_events": len(self.trace.events),
            "live_iterations": live_result.num_iterations,
        }
