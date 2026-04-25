"""
Local REPL environment for RLM.

Implements a sandboxed Python REPL using exec() with:
- Persistent namespace across iterations
- Safe builtins (blocks eval, exec, input, compile, etc.)
- Output capture via StringIO
- Context loaded via temp file (avoids large strings in exec)
- Reserved name protection (llm_query, context, etc.)

Mirrors rlm/environments/local_repl.py from the reference implementation.
"""

import ast
import io
import os
import sys
import time
import tempfile
import threading
from typing import Any, Callable, Dict, Optional

from .base_env import BaseEnv
from ..core.types import REPLResult


# Builtins that are blocked for safety
_BLOCKED_BUILTINS = {
    'eval', 'exec', 'input', 'compile', 'globals', 'locals',
    '__import__',  # We'll provide a safe version
}

# Names that cannot be overwritten by user code
_RESERVED_NAMES = {
    'llm_query', 'llm_query_batched',
    'rlm_query', 'rlm_query_batched',
    'FINAL', 'FINAL_VAR', 'SHOW_VARS',
    'context', 'history',
    'slice_context', 'find_in_context', 'split_blocks',
}


def _make_safe_builtins() -> dict:
    """Create a builtins dict with dangerous functions removed."""
    import builtins
    safe = {k: v for k, v in vars(builtins).items() if k not in _BLOCKED_BUILTINS}

    # Provide a restricted __import__ that only allows safe modules
    _SAFE_MODULES = {
        'math', 'random', 'string', 'json', 're', 'collections',
        'itertools', 'functools', 'operator', 'statistics',
        'datetime', 'time', 'copy', 'textwrap', 'difflib',
        'hashlib', 'base64', 'urllib', 'csv', 'io',
        'os.path',  # Allow path operations but not os itself
        'typing', 'dataclasses', 'enum', 'abc',
        'numpy', 'np',
    }

    def safe_import(name, *args, **kwargs):
        # Allow top-level module
        top_module = name.split('.')[0]
        if top_module in _SAFE_MODULES or name in _SAFE_MODULES:
            return __builtins__['__import__'](name, *args, **kwargs) if isinstance(__builtins__, dict) else __import__(name, *args, **kwargs)
        raise ImportError(f"Import of '{name}' is not allowed in the RLM sandbox.")

    safe['__import__'] = safe_import
    return safe


class LocalREPL(BaseEnv):
    """
    Local sandboxed Python REPL environment.

    The context is stored as a variable and the LLM generates code
    to interact with it. Functions like llm_query() are injected
    into the namespace so generated code can call them.
    """

    def __init__(self, timeout: float = 60.0):
        """
        Args:
            timeout: Max execution time per code block in seconds
        """
        self.timeout = timeout
        self._temp_dir = None
        self._globals: Dict[str, Any] = {}
        self._locals: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._rlm_call_count = 0

        # Store references to injected functions for restoration
        self._reserved_values: Dict[str, Any] = {}

    def setup(
        self,
        context: str,
        llm_query_fn: Callable,
        llm_query_batched_fn: Callable,
        rlm_query_fn: Optional[Callable] = None,
        rlm_query_batched_fn: Optional[Callable] = None,
        custom_tools: Optional[Dict[str, Any]] = None,
    ):
        """Initialize the REPL environment."""
        # Create temp directory for context storage
        self._temp_dir = tempfile.mkdtemp(prefix="rlm_repl_")

        # Write context to a temp file (avoids huge strings in exec)
        context_path = os.path.join(self._temp_dir, "context.txt")
        with open(context_path, 'w', encoding='utf-8') as f:
            f.write(context)

        # Create safe builtins
        safe_builtins = _make_safe_builtins()

        # Build the namespace
        self._globals = {"__builtins__": safe_builtins}

        # Load context from file into namespace
        load_code = f'''
with open("{context_path}", "r", encoding="utf-8") as _f:
    context = _f.read()
del _f
'''
        exec(load_code, self._globals)

        # Track RLM calls
        def tracked_llm_query(prompt: str) -> str:
            self._rlm_call_count += 1
            return llm_query_fn(prompt)

        def tracked_llm_query_batched(prompts: list) -> list:
            self._rlm_call_count += len(prompts)
            return llm_query_batched_fn(prompts)

        # Inject functions
        self._globals['llm_query'] = tracked_llm_query
        self._globals['llm_query_batched'] = tracked_llm_query_batched

        if rlm_query_fn:
            def tracked_rlm_query(prompt: str) -> str:
                self._rlm_call_count += 1
                return rlm_query_fn(prompt)
            self._globals['rlm_query'] = tracked_rlm_query
        else:
            # If no rlm_query, fall back to llm_query
            self._globals['rlm_query'] = tracked_llm_query

        if rlm_query_batched_fn:
            def tracked_rlm_query_batched(prompts: list) -> list:
                self._rlm_call_count += len(prompts)
                return rlm_query_batched_fn(prompts)
            self._globals['rlm_query_batched'] = tracked_rlm_query_batched
        else:
            self._globals['rlm_query_batched'] = tracked_llm_query_batched

        # FINAL / FINAL_VAR functions
        self._final_var_result = None

        def final(value):
            self._final_var_result = str(value)

        def final_var(var_name: str):
            if var_name in self._globals:
                self._final_var_result = str(self._globals[var_name])
            elif var_name in self._locals:
                self._final_var_result = str(self._locals[var_name])
            else:
                raise NameError(f"Variable '{var_name}' not found in REPL namespace")

        self._globals['FINAL'] = final
        self._globals['FINAL_VAR'] = final_var

        # SHOW_VARS function
        def show_vars():
            user_vars = {
                k: type(v).__name__
                for k, v in {**self._globals, **self._locals}.items()
                if not k.startswith('_') and k not in _RESERVED_NAMES
                and k != '__builtins__'
                and not callable(v)
            }
            for name, vtype in sorted(user_vars.items()):
                print(f"  {name}: {vtype}")

        self._globals['SHOW_VARS'] = show_vars

        # Sandbox helper primitives for context manipulation
        def slice_context(i, j):
            """Return context[i:j] with bounds checking."""
            ctx = self._globals.get('context', '')
            i = max(0, i)
            j = min(len(ctx), j)
            return ctx[i:j]

        def find_in_context(pattern, regex=False):
            """Find all occurrences of pattern in context.
            Returns list of (position, matched_text) tuples.
            If regex=True, treats pattern as a regex."""
            import re as _re
            ctx = self._globals.get('context', '')
            results = []
            if regex:
                for m in _re.finditer(pattern, ctx):
                    results.append((m.start(), m.group()))
            else:
                start = 0
                pattern_lower = pattern.lower()
                ctx_lower = ctx.lower()
                while True:
                    idx = ctx_lower.find(pattern_lower, start)
                    if idx == -1:
                        break
                    results.append((idx, ctx[idx:idx + len(pattern)]))
                    start = idx + 1
            return results

        def split_blocks(strategy='paragraph', max_tokens=500):
            """Split context into blocks.
            strategy: 'line', 'paragraph', 'sentence', or 'tokens'
            Returns list of strings."""
            ctx = self._globals.get('context', '')
            if strategy == 'line':
                return ctx.split('\n')
            elif strategy == 'paragraph':
                return [p.strip() for p in ctx.split('\n\n') if p.strip()]
            elif strategy == 'sentence':
                import re as _re
                return [s.strip() for s in _re.split(r'(?<=[.!?])\s+', ctx) if s.strip()]
            elif strategy == 'tokens':
                words = ctx.split()
                blocks = []
                for i in range(0, len(words), max_tokens):
                    blocks.append(' '.join(words[i:i + max_tokens]))
                return blocks
            else:
                raise ValueError(f"Unknown strategy '{strategy}'. Use: line, paragraph, sentence, tokens")

        self._globals['slice_context'] = slice_context
        self._globals['find_in_context'] = find_in_context
        self._globals['split_blocks'] = split_blocks

        # Inject custom tools
        if custom_tools:
            for name, func in custom_tools.items():
                self._globals[name] = func

        # Save reserved values for restoration after each exec
        self._reserved_values = {
            name: self._globals[name]
            for name in _RESERVED_NAMES
            if name in self._globals
        }

    def execute(self, code: str) -> REPLResult:
        """
        Execute a code block in the sandboxed REPL.

        Captures stdout/stderr, enforces timeout, and restores
        reserved names after execution.
        """
        start_time = time.time()
        self._final_var_result = None
        self._rlm_call_count = 0

        # Capture stdout and stderr
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        captured_stdout = io.StringIO()
        captured_stderr = io.StringIO()

        result = REPLResult()

        try:
            with self._lock:
                sys.stdout = captured_stdout
                sys.stderr = captured_stderr

                try:
                    # Execute with timeout via threading
                    exec_error = [None]
                    exec_complete = threading.Event()

                    def run_exec():
                        try:
                            self._execute_with_display(code)
                            # Merge locals back into globals for persistence
                            self._globals.update(self._locals)
                        except Exception as e:
                            exec_error[0] = e
                        finally:
                            exec_complete.set()

                    thread = threading.Thread(target=run_exec, daemon=True)
                    thread.start()
                    completed = exec_complete.wait(timeout=self.timeout)

                    if not completed:
                        result.stderr = f"Execution timed out after {self.timeout}s"
                        result.error = True
                    elif exec_error[0]:
                        raise exec_error[0]

                except Exception as e:
                    error_msg = f"{type(e).__name__}: {str(e)}"
                    captured_stderr.write(error_msg)
                    result.error = True

                finally:
                    sys.stdout = old_stdout
                    sys.stderr = old_stderr

        except Exception as e:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            result.stderr = f"Critical error: {str(e)}"
            result.error = True

        # Restore reserved names (in case user code overwrote them)
        for name, value in self._reserved_values.items():
            self._globals[name] = value
            # Also clean from locals to prevent shadowing
            if name in self._locals:
                del self._locals[name]

        # Populate result
        result.stdout = captured_stdout.getvalue()
        if not result.stderr:
            result.stderr = captured_stderr.getvalue()
        result.execution_time = time.time() - start_time
        result.rlm_calls = self._rlm_call_count
        result.final_answer = self._final_var_result

        # Snapshot user variables (for tracing)
        result.locals_snapshot = {
            k: repr(v)[:200]  # Truncate long reprs
            for k, v in self._globals.items()
            if not k.startswith('_') and k not in _RESERVED_NAMES
            and k != '__builtins__' and not callable(v)
        }

        return result

    def _execute_with_display(self, code: str):
        """
        Execute code and echo the value of the final expression, if any.

        This makes the REPL behave more like a notebook / interactive Python
        session, which is what the model implicitly expects when it ends a
        code block with an expression such as ``matches`` or ``len(blocks)``.
        """
        parsed = ast.parse(code, mode="exec")
        if not parsed.body:
            return

        last_stmt = parsed.body[-1]
        if not isinstance(last_stmt, ast.Expr):
            exec(compile(parsed, "<rlm_repl>", "exec"), self._globals, self._locals)
            return

        exec_body = parsed.body[:-1]
        if exec_body:
            exec_module = ast.Module(body=exec_body, type_ignores=[])
            ast.fix_missing_locations(exec_module)
            exec(compile(exec_module, "<rlm_repl>", "exec"), self._globals, self._locals)

        expr = ast.Expression(last_stmt.value)
        ast.fix_missing_locations(expr)
        value = eval(compile(expr, "<rlm_repl>", "eval"), self._globals, self._locals)
        if value is not None:
            print(repr(value))

    def get_variable(self, name: str) -> Any:
        """Get a variable's value from the REPL namespace."""
        if name in self._globals:
            return self._globals[name]
        if name in self._locals:
            return self._locals[name]
        raise NameError(f"Variable '{name}' not found")

    def cleanup(self):
        """Clean up temporary directory."""
        if self._temp_dir and os.path.exists(self._temp_dir):
            import shutil
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None
