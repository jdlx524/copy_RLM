"""
ReAct baseline (Yao et al., 2023).

Implements the iterative Thought -> Action -> Observation loop.

Available actions:
  SEARCH(text)        -- find occurrences of *text* in the document and
                         return surrounding context.
  READ(start, end)    -- read document characters from *start* to *end*.
  ANSWER(text)        -- provide the final answer (terminates the loop).

The LLM receives the full history of previous thoughts, actions, and
observations so it can reason incrementally.
"""

import re
import time
from typing import Dict, List, Optional, Tuple

from rlm.clients.base_lm import BaseLM
from .base_baseline import BaseBaseline

# Maximum characters of context to show around a SEARCH hit
_SEARCH_CONTEXT_CHARS = 300
# Maximum characters returned by a single READ action
_MAX_READ_CHARS = 5000


class ReActBaseline(BaseBaseline):
    """ReAct-style reasoning baseline with document interaction."""

    def __init__(
        self,
        client: BaseLM,
        model_name: str,
        verbose: bool = True,
        max_iterations: int = 10,
        search_context: int = _SEARCH_CONTEXT_CHARS,
    ):
        """
        Args:
            client: LLM client implementing ``BaseLM``.
            model_name: Model identifier.
            verbose: Print progress.
            max_iterations: Maximum thought-action-observation cycles.
            search_context: Characters of context to show around search hits.
        """
        super().__init__(client, model_name, verbose=verbose)
        self.max_iterations = max_iterations
        self.search_context = search_context

    # ------------------------------------------------------------------ #
    # BaseBaseline interface
    # ------------------------------------------------------------------ #

    def run(self, document: str, question: str) -> Dict:
        start = time.time()
        total_tokens = 0
        num_calls = 0

        history: List[str] = []
        answer: Optional[str] = None

        for step in range(1, self.max_iterations + 1):
            if self.verbose:
                print(f"[ReActBaseline] Step {step}/{self.max_iterations}")

            messages = self._build_messages(document, question, history)
            response = self._call_llm(messages)
            usage = self._get_usage()
            total_tokens += usage.total_tokens
            num_calls += 1

            # Parse the response into thought + action
            thought, action_type, action_arg = self._parse_response(response)

            if thought:
                history.append(f"Thought {step}: {thought}")

            if action_type is None:
                # LLM did not emit a recognisable action -- record raw
                # response and keep going so it can self-correct.
                history.append(
                    f"Action {step}: (none detected)\n"
                    f"Observation {step}: Could not parse an action from your "
                    "response. Please use one of: SEARCH(text), "
                    "READ(start, end), or ANSWER(text)."
                )
                continue

            if action_type == "ANSWER":
                answer = action_arg
                history.append(f"Action {step}: ANSWER({action_arg})")
                if self.verbose:
                    print(f"[ReActBaseline] Answer found at step {step}")
                break

            # Execute the action and record the observation
            observation = self._execute_action(action_type, action_arg, document)
            history.append(f"Action {step}: {action_type}({action_arg})")
            history.append(f"Observation {step}: {observation}")

        # If we exhausted iterations without an ANSWER, force one
        if answer is None:
            if self.verbose:
                print("[ReActBaseline] Max iterations reached, forcing answer ...")
            answer, tokens = self._force_answer(document, question, history)
            total_tokens += tokens
            num_calls += 1

        elapsed = time.time() - start

        if self.verbose:
            print(
                f"[ReActBaseline] Done in {elapsed:.2f}s, "
                f"{total_tokens} tokens, {num_calls} LLM calls"
            )

        return self._make_result(
            answer=answer,
            elapsed=elapsed,
            total_tokens=total_tokens,
            num_calls=num_calls,
        )

    # ------------------------------------------------------------------ #
    # Prompt construction
    # ------------------------------------------------------------------ #

    _SYSTEM_PROMPT = (
        "You are a reasoning agent that answers questions about a document.\n"
        "You operate in a loop of: Thought, Action, Observation.\n\n"
        "Available actions:\n"
        "  SEARCH(text)       - Search for text in the document. Returns "
        "matching passages with surrounding context.\n"
        "  READ(start, end)   - Read characters from position start to end "
        "in the document (0-indexed).\n"
        "  ANSWER(text)       - Provide your final answer. This ends the loop.\n\n"
        "On each turn, output exactly:\n"
        "  Thought: <your reasoning>\n"
        "  Action: <ACTION(argument)>\n\n"
        "Important:\n"
        "- Always start with a Thought before taking an Action.\n"
        "- Use SEARCH and READ to gather evidence before answering.\n"
        "- When you have enough information, use ANSWER to respond.\n"
    )

    def _build_messages(
        self,
        document: str,
        question: str,
        history: List[str],
    ) -> List[Dict[str, str]]:
        """Assemble the message list for the current step."""
        doc_summary = (
            f"You have access to a document of {len(document)} characters. "
            f"Use SEARCH and READ to explore it."
        )

        user_parts = [doc_summary, f"\nQuestion: {question}"]
        if history:
            user_parts.append("\n" + "\n".join(history))
        user_parts.append(
            "\nProvide your next Thought and Action."
        )

        return [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(user_parts)},
        ]

    # ------------------------------------------------------------------ #
    # Response parsing
    # ------------------------------------------------------------------ #

    # Patterns for the three actions
    _ACTION_RE = re.compile(
        r"Action\s*\d*\s*:\s*"
        r"(SEARCH|READ|ANSWER)"
        r"\((.+?)\)\s*$",
        re.MULTILINE | re.DOTALL,
    )
    _THOUGHT_RE = re.compile(
        r"Thought\s*\d*\s*:\s*(.+?)(?=\nAction|\Z)",
        re.DOTALL,
    )

    def _parse_response(
        self, response: str
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Extract thought, action type, and action argument from LLM output.

        Returns:
            (thought, action_type, action_arg)
            action_type is one of "SEARCH", "READ", "ANSWER", or None.
        """
        thought_match = self._THOUGHT_RE.search(response)
        thought = thought_match.group(1).strip() if thought_match else None

        action_match = self._ACTION_RE.search(response)
        if action_match is None:
            return thought, None, None

        action_type = action_match.group(1)
        action_arg = action_match.group(2).strip()

        # Strip surrounding quotes from the argument if present
        if (
            len(action_arg) >= 2
            and action_arg[0] in ('"', "'")
            and action_arg[-1] == action_arg[0]
        ):
            action_arg = action_arg[1:-1]

        return thought, action_type, action_arg

    # ------------------------------------------------------------------ #
    # Action execution
    # ------------------------------------------------------------------ #

    def _execute_action(
        self, action_type: str, action_arg: str, document: str
    ) -> str:
        """Execute an action and return the observation string."""
        if action_type == "SEARCH":
            return self._action_search(action_arg, document)
        elif action_type == "READ":
            return self._action_read(action_arg, document)
        return f"Unknown action: {action_type}"

    def _action_search(self, query: str, document: str) -> str:
        """Find all occurrences of *query* in the document (case-insensitive)."""
        doc_lower = document.lower()
        query_lower = query.lower()

        matches: List[str] = []
        search_start = 0
        while True:
            idx = doc_lower.find(query_lower, search_start)
            if idx == -1:
                break
            ctx_start = max(0, idx - self.search_context)
            ctx_end = min(len(document), idx + len(query) + self.search_context)
            snippet = document[ctx_start:ctx_end]
            matches.append(f"[pos {idx}]: ...{snippet}...")
            search_start = idx + len(query)
            if len(matches) >= 5:
                break  # limit to avoid huge observations

        if not matches:
            return f"No matches found for '{query}'."
        return f"Found {len(matches)} match(es):\n" + "\n".join(matches)

    def _action_read(self, arg: str, document: str) -> str:
        """Read a character range from the document.

        *arg* should be of the form ``start, end``.
        """
        try:
            parts = [p.strip() for p in arg.split(",")]
            if len(parts) != 2:
                return (
                    "READ requires two arguments: READ(start, end). "
                    f"Got: {arg}"
                )
            s, e = int(parts[0]), int(parts[1])
        except ValueError:
            return f"Could not parse READ arguments as integers: {arg}"

        s = max(0, s)
        e = min(len(document), e)
        if e - s > _MAX_READ_CHARS:
            e = s + _MAX_READ_CHARS

        if s >= len(document):
            return f"Start position {s} is beyond document length ({len(document)})."

        return document[s:e]

    # ------------------------------------------------------------------ #
    # Fallback answer
    # ------------------------------------------------------------------ #

    def _force_answer(
        self,
        document: str,
        question: str,
        history: List[str],
    ) -> Tuple[str, int]:
        """Ask the LLM for its best guess after exhausting iterations.

        Returns (answer_text, tokens_used).
        """
        history_text = "\n".join(history) if history else "(no history)"
        messages = [
            {
                "role": "system",
                "content": (
                    "You have been researching a document to answer a question. "
                    "You ran out of steps. Based on everything you have learned, "
                    "give your best concise answer now."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Research history:\n{history_text}\n\n"
                    "Your best answer:"
                ),
            },
        ]
        answer = self._call_llm(messages)
        usage = self._get_usage()
        return answer, usage.total_tokens
