"""
RLM Logger for trace capture and analysis.

Logs every iteration, code execution, and LLM call for:
- Debugging and replay
- Distillation (training data for direct models)
- Evaluation (measuring cost, quality, accessed spans)
"""

import json
import os
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from ..core.types import RLMIteration, RLMMetadata, CodeBlock, REPLResult


class RLMLogger:
    """
    In-memory + optional file-based trajectory logger.

    Captures the full trace of an RLM execution for analysis.
    """

    def __init__(self, log_dir: Optional[str] = None, verbose: bool = True):
        """
        Args:
            log_dir: Directory to save trace files. None for in-memory only.
            verbose: Whether to print progress to console.
        """
        self.log_dir = log_dir
        self.verbose = verbose

        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        # Current session
        self._iterations: List[Dict[str, Any]] = []
        self._session_start: float = 0
        self._session_id: str = ""

    def start_session(self, session_id: str, config: Dict[str, Any]):
        """Start a new logging session."""
        self._session_id = session_id
        self._session_start = time.time()
        self._iterations = []

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"RLM Session: {session_id}")
            print(f"Model: {config.get('model_name', 'unknown')}")
            print(f"Max depth: {config.get('max_depth', 1)}")
            print(f"{'='*60}")

    def log_iteration(self, iteration: RLMIteration):
        """Log a single iteration."""
        iter_dict = {
            "iteration": iteration.iteration,
            "response_length": len(iteration.response),
            "num_code_blocks": len(iteration.code_blocks),
            "final_answer": iteration.final_answer,
            "iteration_time": iteration.iteration_time,
            "code_blocks": [],
        }

        for cb in iteration.code_blocks:
            cb_dict = {
                "code": cb.code,
                "stdout": cb.result.stdout[:500] if cb.result else "",
                "stderr": cb.result.stderr[:500] if cb.result else "",
                "error": cb.result.error if cb.result else False,
                "exec_time": cb.result.execution_time if cb.result else 0,
                "rlm_calls": cb.result.rlm_calls if cb.result else 0,
            }
            iter_dict["code_blocks"].append(cb_dict)

        self._iterations.append(iter_dict)

        if self.verbose:
            status = "ANSWER" if iteration.final_answer else "CONTINUE"
            n_blocks = len(iteration.code_blocks)
            errors = sum(1 for cb in iteration.code_blocks if cb.result and cb.result.error)
            print(f"  Iter {iteration.iteration}: {n_blocks} code blocks, "
                  f"{errors} errors, {iteration.iteration_time:.1f}s [{status}]")

    def end_session(self, result: str, success: bool = True):
        """End the current logging session and optionally save to file."""
        total_time = time.time() - self._session_start

        session_data = {
            "session_id": self._session_id,
            "total_time": total_time,
            "num_iterations": len(self._iterations),
            "success": success,
            "answer": result[:500] if result else None,
            "iterations": self._iterations,
        }

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Session complete: {len(self._iterations)} iterations, "
                  f"{total_time:.1f}s, {'SUCCESS' if success else 'FAILED'}")
            if result:
                print(f"Answer: {result[:200]}...")
            print(f"{'='*60}\n")

        # Save to file
        if self.log_dir:
            filepath = os.path.join(self.log_dir, f"{self._session_id}.jsonl")
            with open(filepath, 'a') as f:
                f.write(json.dumps(session_data, default=str) + '\n')

        return session_data

    def get_trace(self) -> List[Dict[str, Any]]:
        """Get the current session's trace data."""
        return self._iterations
