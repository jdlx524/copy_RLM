"""
Parsing utilities for RLM.

Extracts code blocks and final answers from LLM responses.
Mirrors rlm/utils/parsing.py from the reference implementation.
"""

import re
from typing import List, Optional, Tuple, Dict


def _truncate_text(text: str, limit: int) -> str:
    """Truncate text with a small, explicit suffix."""
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text)} total chars]"


def find_code_blocks(response: str) -> List[str]:
    """
    Extract code blocks marked with ```repl from the LLM response.

    The LLM is instructed to write Python code inside ```repl blocks.
    This function extracts all such blocks.

    Args:
        response: The full LLM response text

    Returns:
        List of code strings (without the ```repl markers)
    """
    pattern = r'```repl\s*\n(.*?)\n```'
    matches = re.findall(pattern, response, re.DOTALL)
    return matches


def find_final_answer(response: str) -> Optional[str]:
    """
    Check if the LLM has provided a final answer.

    The LLM terminates by writing:
    - FINAL(your answer here) — inline answer
    - FINAL_VAR(variable_name) — reference a REPL variable (handled separately)

    Args:
        response: The full LLM response text

    Returns:
        The final answer string, or None if not found
    """
    # Check for FINAL_VAR first (handled by REPL execution)
    final_var_pattern = r'^\s*FINAL_VAR\((.*?)\)'
    match = re.search(final_var_pattern, response, re.MULTILINE)
    if match:
        return None  # FINAL_VAR is resolved by the REPL, not here

    # Check for FINAL()
    final_pattern = r'FINAL\((.*)\)'
    match = re.search(final_pattern, response, re.DOTALL)
    if match:
        answer = match.group(1).strip()
        # Remove surrounding quotes if present
        if (answer.startswith('"') and answer.endswith('"')) or \
           (answer.startswith("'") and answer.endswith("'")):
            answer = answer[1:-1]
        return answer

    return None


def format_iteration(
    response: str,
    code_results: List[Tuple[str, str]],
    max_output_chars: int = 20000,
) -> List[Dict[str, str]]:
    """
    Format an iteration's results as messages to append to the conversation history.

    Args:
        response: The LLM's response text
        code_results: List of (code, output) pairs from REPL execution
        max_output_chars: Max chars to include from code output

    Returns:
        List of message dicts [{"role": "assistant", "content": ...}, {"role": "user", "content": ...}]
    """
    messages = []

    # Add assistant's response
    assistant_limit = max(50, max_output_chars // 2)
    messages.append({
        "role": "assistant",
        "content": _truncate_text(response, assistant_limit),
    })

    # Format code execution results
    if code_results:
        results_text = ""
        remaining_chars = max_output_chars
        for i, (code, output) in enumerate(code_results):
            if remaining_chars <= 0:
                results_text += "... [additional code output omitted]\n"
                break

            output = _truncate_text(output, remaining_chars)
            remaining_chars -= len(output)

            results_text += f"Code block {i+1} output:\n"
            if output.strip():
                results_text += f"```\n{output}\n```\n"
            else:
                results_text += "(no output)\n"

        user_msg = f"REPL execution results:\n{results_text}\nContinue. What is your next action?"
        messages.append({"role": "user", "content": user_msg})

    return messages


def check_for_final_var(response: str) -> Optional[str]:
    """
    Check if FINAL_VAR(variable_name) appears in the response.

    Returns the variable name if found, None otherwise.
    """
    pattern = r'FINAL_VAR\(\s*["\']?(\w+)["\']?\s*\)'
    match = re.search(pattern, response)
    if match:
        return match.group(1)
    return None
