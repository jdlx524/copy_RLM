"""
System and user prompts for RLM.

These prompts instruct the LLM on how to interact with the REPL environment,
use llm_query/rlm_query for recursive calls, and signal completion via FINAL().

Mirrors rlm/utils/prompts.py from the reference implementation.
"""

from typing import Dict, List, Optional


RLM_SYSTEM_PROMPT = """You are a reasoning agent with access to a Python REPL environment. Your task is to answer questions about data stored in a `context` variable.

## Environment

You have a persistent Python REPL. Variables and state persist across iterations. The following are pre-loaded:

### Variables
- `context` — The full input data (string). This may be very large. Do NOT try to print the entire context.

### Functions
- `llm_query(prompt: str) -> str` — Send a prompt to an LLM and get a response. Use this to analyze text chunks, summarize, or answer sub-questions. The prompt can be up to ~500K characters.
- `llm_query_batched(prompts: list[str]) -> list[str]` — Send multiple prompts concurrently. More efficient than sequential llm_query calls.
- `rlm_query(prompt: str) -> str` — Recursively invoke RLM on a sub-prompt. The sub-call gets its own REPL with its own `context`. Use this for complex sub-tasks that benefit from iterative exploration.
- `rlm_query_batched(prompts: list[str]) -> list[str]` — Batch recursive RLM calls.
- `FINAL_VAR(variable_name: str)` — Return the value of a REPL variable as the final answer.
- `SHOW_VARS()` — List all user-created variables in the REPL.
- `slice_context(i, j)` — Return context[i:j] with bounds checking. Equivalent to context[i:j] but safer.
- `find_in_context(pattern, regex=False)` — Find all occurrences of pattern in context. Returns list of (position, matched_text). Set regex=True for regex patterns.
- `split_blocks(strategy, max_tokens=500)` — Split context into blocks. strategy: 'line', 'paragraph', 'sentence', or 'tokens'. Returns list of strings.

### How to write code
Write Python code inside ```repl blocks:
```repl
# Your code here
x = context[:1000]
print(x)
```

### How to finish
When you have the answer, write FINAL(your answer) in your response text (outside code blocks).
Alternatively, store the answer in a variable and call FINAL_VAR(variable_name) in a code block.

## Strategy for Long Contexts

1. **Never print the entire context.** It may be millions of characters long.
2. **Explore first:** Check `len(context)`, look at the first/last few hundred characters.
3. **Prefer deterministic search first:** Use `find_in_context()`, `slice_context()`, `split_blocks()`, `context.find()`, or regex before asking another model.
4. **Use string operations:** `context.find()`, `context[start:end]`, splitting by newlines/paragraphs.
5. **Chunk and search:** If deterministic search is insufficient, split the context into manageable chunks and use `llm_query` to analyze each.
6. **Recursive decomposition:** For very long contexts, split into chunks, use `llm_query` or `rlm_query` on each, then aggregate results.

## Strategy for Retrieval Questions

If the question asks for an exact string, code, name, number, identifier, or quoted fact:

1. Search the context directly for anchor phrases from the question.
2. Read the surrounding span with `slice_context()` or direct indexing.
3. Extract the exact answer from the original context.
4. Verify the extracted answer appears verbatim in `context`.

For short contexts, do NOT start with `llm_query()` or `rlm_query()` unless direct search fails.

## Example: Needle in a Haystack

```repl
# Step 1: Check size
print(f"Context length: {len(context)} chars")
```

```repl
# Step 2: Split into chunks and search
chunk_size = 50000
chunks = [context[i:i+chunk_size] for i in range(0, len(context), chunk_size)]
print(f"Split into {len(chunks)} chunks")

# Search each chunk for the needle
results = llm_query_batched([
    f"Search this text for the secret number. If found, return ONLY the number. If not found, say 'NOT FOUND'.\\n\\n{chunk}"
    for chunk in chunks
])

for i, r in enumerate(results):
    if 'NOT FOUND' not in r.upper():
        print(f"Chunk {i}: {r}")
```

Then: FINAL(42)

## Example: Exact Retrieval

If the question asks for a secret code, prefer direct search:

```repl
matches = find_in_context("verification code")
print(matches[:5])
```

```repl
pos = matches[0][0]
snippet = slice_context(max(0, pos - 120), pos + 200)
print(snippet)
```

Then extract the exact code from the snippet and verify it appears in `context` before calling `FINAL(...)`.

## Important Rules
- Think step-by-step about how to approach the problem.
- Be efficient with LLM calls — batch when possible.
- Prefer direct search over model-based search when the task is exact retrieval.
- Do not output `FINAL(NOT FOUND)` or equivalent unless you directly verified that the answer is absent from the context.
- Always verify your answer against the original context before calling FINAL.
- If you encounter an error, debug it and try again.
"""


def build_rlm_system_prompt(
    context_metadata: Optional[Dict] = None,
    custom_tools: Optional[Dict] = None,
    depth: int = 0,
) -> str:
    """
    Build the full system prompt with optional context metadata and custom tools.

    Args:
        context_metadata: Info about the context (length, type, etc.)
        custom_tools: Dict of {name: description} for custom REPL functions
        depth: Current recursion depth

    Returns:
        Complete system prompt string
    """
    prompt = RLM_SYSTEM_PROMPT

    # Add context metadata
    if context_metadata:
        meta_section = "\n## Context Metadata\n"
        for key, value in context_metadata.items():
            meta_section += f"- {key}: {value}\n"
        prompt += meta_section

    # Add custom tools documentation
    if custom_tools:
        tools_section = "\n## Additional Tools\n"
        tools_section += "The following additional functions are available in the REPL:\n"
        for name, description in custom_tools.items():
            if isinstance(description, str):
                tools_section += f"- `{name}` — {description}\n"
            else:
                tools_section += f"- `{name}` — Custom function\n"
        prompt += tools_section

    # Add depth info for recursive calls
    if depth > 0:
        prompt += f"\n## Recursion Info\nYou are at recursion depth {depth}. Be concise and focused.\n"

    return prompt


def build_user_prompt(
    root_prompt: str,
    iteration: int,
    has_interacted: bool = False,
    context_length: Optional[int] = None,
) -> str:
    """
    Build the user prompt for each iteration.

    Args:
        root_prompt: The user's original question
        iteration: Current iteration number (0-indexed)
        has_interacted: Whether the LLM has already run code in the REPL
        context_length: Character length of the context, if known

    Returns:
        User prompt string
    """
    short_context_hint = ""
    if context_length is not None and context_length <= 10000:
        short_context_hint = (
            f" The context is only {context_length} characters long, so prefer direct "
            "search and local span inspection over chunking or recursive/model-based search."
        )

    if iteration == 0:
        return (
            f"Question: {root_prompt}\n\n"
            "You have not interacted with the REPL environment or seen your context yet. "
            "Your next action should be to inspect the context and choose the cheapest reliable "
            "retrieval strategy. If this is an exact retrieval question, search for anchor phrases "
            "or patterns in the context before using llm_query() or rlm_query(). Check the context "
            f"length, then search/read relevant spans before attempting to answer.{short_context_hint}\n\n"
            "Think step-by-step about your approach, then write code in ```repl blocks."
        )
    else:
        return (
            "Think step-by-step about what you've learned so far and what you still need to do. "
            "Continue using the REPL environment to work toward answering the question. Prefer "
            "verifying candidate answers in the original context instead of relying on an earlier "
            f"model guess.{short_context_hint}\n\n"
            "Your next action:"
        )
