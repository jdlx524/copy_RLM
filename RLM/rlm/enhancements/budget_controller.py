"""
Budget Controller for RLM.

Smart budget management that decides when to continue iterating, recurse
to a different approach, or terminate early. Tracks token usage, wall-clock
time, monetary cost, and call count against configurable budgets.

Systems contribution: demonstrates resource-aware scheduling and adaptive
termination policies that prevent runaway resource consumption while
maximizing answer quality within constraints.
"""

import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class IterationRecord:
    """Record of a single RLM iteration for budget tracking."""
    iteration: int
    tokens: int
    time_s: float
    cost: float
    depth: int
    timestamp: float = field(default_factory=time.time)


class BudgetController:
    """
    Manages resource budgets for RLM execution and provides adaptive
    recommendations on whether to continue, recurse, or terminate.

    The controller tracks four independent budgets (tokens, time, cost,
    calls) and uses the tightest constraint for decision-making. It also
    detects diminishing returns by analyzing iteration productivity over
    a sliding window.

    Decision logic:
        - If <10% of any budget remaining -> "force_answer"
        - If <25% of any budget remaining -> "terminate"
        - If last N iterations show diminishing returns -> "recurse"
        - Otherwise -> "continue"

    Usage:
        controller = BudgetController(max_tokens=100000, max_time=300)
        controller.record_iteration(tokens=1500, time_s=2.3, cost=0.01, depth=0)
        action = controller.should_continue(current_depth=0)
        # action in {"continue", "recurse", "terminate", "force_answer"}
    """

    # Thresholds for decision-making
    FORCE_ANSWER_THRESHOLD = 0.10   # <10% budget -> force answer
    TERMINATE_THRESHOLD = 0.25      # <25% budget -> terminate
    DIMINISHING_WINDOW = 3          # Check last N iterations for progress

    def __init__(
        self,
        max_tokens: Optional[int] = None,
        max_time: Optional[float] = None,
        max_cost: Optional[float] = None,
        max_calls: Optional[int] = None,
    ):
        """
        Args:
            max_tokens: Maximum total tokens to consume (None = unlimited).
            max_time: Maximum wall-clock seconds (None = unlimited).
            max_cost: Maximum cost in USD (None = unlimited).
            max_calls: Maximum number of LLM/RLM calls (None = unlimited).
        """
        self.max_tokens = max_tokens
        self.max_time = max_time
        self.max_cost = max_cost
        self.max_calls = max_calls

        self._start_time = time.time()
        self._records: List[IterationRecord] = []
        self._total_tokens = 0
        self._total_cost = 0.0
        self._total_calls = 0

        # Track per-depth iteration outputs for diminishing-returns detection
        self._depth_outputs: Dict[int, List[int]] = {}  # depth -> [tokens_per_iter]

    def record_iteration(
        self,
        tokens: int,
        time_s: float,
        cost: float,
        depth: int,
    ):
        """
        Record resource usage for one iteration.

        Args:
            tokens: Tokens consumed in this iteration.
            time_s: Wall-clock time for this iteration.
            cost: Cost in USD for this iteration.
            depth: Recursion depth of this iteration.
        """
        record = IterationRecord(
            iteration=len(self._records),
            tokens=tokens,
            time_s=time_s,
            cost=cost,
            depth=depth,
        )
        self._records.append(record)
        self._total_tokens += tokens
        self._total_cost += cost
        self._total_calls += 1

        if depth not in self._depth_outputs:
            self._depth_outputs[depth] = []
        self._depth_outputs[depth].append(tokens)

    def should_continue(self, current_depth: int = 0) -> str:
        """
        Decide whether to continue, recurse, terminate, or force an answer.

        Args:
            current_depth: Current recursion depth.

        Returns:
            One of: "continue", "recurse", "terminate", "force_answer"
        """
        fraction = self.remaining_fraction()

        # Critical: almost out of budget
        if fraction <= self.FORCE_ANSWER_THRESHOLD:
            return "force_answer"

        # Low budget: stop starting new expensive operations
        if fraction <= self.TERMINATE_THRESHOLD:
            return "terminate"

        # Check for diminishing returns at current depth
        if self._has_diminishing_returns(current_depth):
            return "recurse"

        return "continue"

    def estimate_remaining_iterations(self) -> int:
        """
        Estimate how many more iterations can fit in the remaining budget.

        Uses the average resource consumption per iteration to project
        remaining capacity. Returns the minimum across all active budgets.

        Returns:
            Estimated number of remaining iterations (0 if budget exhausted).
        """
        if not self._records:
            # No data yet; assume we can do at least one
            return max(1, (self.max_calls or 30))

        avg_tokens = self._total_tokens / len(self._records) if self._records else 1
        avg_cost = self._total_cost / len(self._records) if self._records else 0
        avg_time = (time.time() - self._start_time) / len(self._records) if self._records else 1

        estimates = []

        if self.max_tokens is not None and avg_tokens > 0:
            remaining_tokens = self.max_tokens - self._total_tokens
            estimates.append(max(0, int(remaining_tokens / avg_tokens)))

        if self.max_time is not None and avg_time > 0:
            elapsed = time.time() - self._start_time
            remaining_time = self.max_time - elapsed
            estimates.append(max(0, int(remaining_time / avg_time)))

        if self.max_cost is not None and avg_cost > 0:
            remaining_cost = self.max_cost - self._total_cost
            estimates.append(max(0, int(remaining_cost / avg_cost)))

        if self.max_calls is not None:
            estimates.append(max(0, self.max_calls - self._total_calls))

        return min(estimates) if estimates else 999

    def remaining_fraction(self) -> float:
        """
        Compute the fraction of budget remaining (0.0 to 1.0).

        Returns the minimum remaining fraction across all active budgets.
        If no budgets are set, returns 1.0 (unlimited).

        Returns:
            Float between 0.0 (exhausted) and 1.0 (full budget remaining).
        """
        fractions = []

        if self.max_tokens is not None and self.max_tokens > 0:
            fractions.append(
                max(0.0, (self.max_tokens - self._total_tokens) / self.max_tokens)
            )

        if self.max_time is not None and self.max_time > 0:
            elapsed = time.time() - self._start_time
            fractions.append(max(0.0, (self.max_time - elapsed) / self.max_time))

        if self.max_cost is not None and self.max_cost > 0:
            fractions.append(
                max(0.0, (self.max_cost - self._total_cost) / self.max_cost)
            )

        if self.max_calls is not None and self.max_calls > 0:
            fractions.append(
                max(0.0, (self.max_calls - self._total_calls) / self.max_calls)
            )

        return min(fractions) if fractions else 1.0

    def get_budget_report(self) -> dict:
        """
        Get a detailed budget usage report.

        Returns:
            Dictionary with budget status, per-iteration averages, and
            projections for remaining capacity.
        """
        elapsed = time.time() - self._start_time
        num_iters = len(self._records)

        report = {
            "elapsed_time_s": round(elapsed, 2),
            "total_tokens": self._total_tokens,
            "total_cost_usd": round(self._total_cost, 6),
            "total_calls": self._total_calls,
            "num_iterations": num_iters,
            "remaining_fraction": round(self.remaining_fraction(), 4),
            "estimated_remaining_iterations": self.estimate_remaining_iterations(),
        }

        # Per-iteration averages
        if num_iters > 0:
            report["avg_tokens_per_iteration"] = round(
                self._total_tokens / num_iters, 1
            )
            report["avg_time_per_iteration_s"] = round(elapsed / num_iters, 3)
            report["avg_cost_per_iteration_usd"] = round(
                self._total_cost / num_iters, 6
            )

        # Budget utilization per dimension
        budgets = {}
        if self.max_tokens is not None:
            budgets["tokens"] = {
                "used": self._total_tokens,
                "limit": self.max_tokens,
                "remaining_pct": round(
                    100 * max(0, self.max_tokens - self._total_tokens) / self.max_tokens, 1
                ),
            }
        if self.max_time is not None:
            budgets["time_s"] = {
                "used": round(elapsed, 2),
                "limit": self.max_time,
                "remaining_pct": round(
                    100 * max(0, self.max_time - elapsed) / self.max_time, 1
                ),
            }
        if self.max_cost is not None:
            budgets["cost_usd"] = {
                "used": round(self._total_cost, 6),
                "limit": self.max_cost,
                "remaining_pct": round(
                    100 * max(0, self.max_cost - self._total_cost) / self.max_cost, 1
                ),
            }
        if self.max_calls is not None:
            budgets["calls"] = {
                "used": self._total_calls,
                "limit": self.max_calls,
                "remaining_pct": round(
                    100 * max(0, self.max_calls - self._total_calls) / self.max_calls, 1
                ),
            }

        report["budgets"] = budgets
        return report

    def _has_diminishing_returns(self, depth: int) -> bool:
        """
        Check if the last DIMINISHING_WINDOW iterations at the given depth
        show diminishing returns (decreasing token output, suggesting the
        model is repeating itself or stuck).

        Args:
            depth: The recursion depth to check.

        Returns:
            True if diminishing returns detected.
        """
        outputs = self._depth_outputs.get(depth, [])
        window = self.DIMINISHING_WINDOW

        if len(outputs) < window:
            return False

        recent = outputs[-window:]

        # Check if outputs are consistently declining or near-zero
        # (suggests repeated failures or empty iterations)
        avg_recent = sum(recent) / len(recent)
        if len(outputs) > window:
            avg_earlier = sum(outputs[:-window]) / len(outputs[:-window])
            # If recent average is less than 30% of earlier average,
            # the model is producing diminishing output
            if avg_earlier > 0 and avg_recent / avg_earlier < 0.3:
                return True

        # Check for near-identical consecutive outputs (stuck in a loop)
        if len(set(recent)) == 1 and recent[0] < 100:
            return True

        return False

    def reset(self):
        """Reset all budget tracking state."""
        self._start_time = time.time()
        self._records.clear()
        self._total_tokens = 0
        self._total_cost = 0.0
        self._total_calls = 0
        self._depth_outputs.clear()
