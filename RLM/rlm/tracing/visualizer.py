"""
TraceVisualizer - Text-based and HTML trace visualization.

Provides multiple views into an execution trace:
- Timeline: chronological event listing with ANSI colors
- Token breakdown: usage by iteration and event type
- Span map: ASCII visualization of context access patterns
- Recursion tree: depth-based subcall structure
- Summary: one-page overview
- HTML export: self-contained interactive trace viewer
"""

import html as html_module
from typing import List, Optional

from .recorder import ExecutionTrace, TraceEvent


# ANSI color codes for terminal output
class _Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"


# Map event types to colors
_EVENT_COLORS = {
    "llm_call": _Colors.BLUE,
    "code_exec": _Colors.GREEN,
    "repl_output": _Colors.WHITE,
    "subcall_start": _Colors.MAGENTA,
    "subcall_end": _Colors.MAGENTA,
    "final_answer": _Colors.CYAN,
    "budget_check": _Colors.YELLOW,
    "error": _Colors.RED,
    "span_access": _Colors.DIM,
}


class TraceVisualizer:
    """
    Text-based and HTML visualization for RLM execution traces.

    All methods are static so they can be used without instantiation:
        TraceVisualizer.print_timeline(trace)
        TraceVisualizer.export_html(trace, "output.html")
    """

    @staticmethod
    def print_timeline(trace: ExecutionTrace):
        """
        Print a formatted timeline of all events.

        Shows: timestamp | depth | event_type | summary
        Color-coded by event type using ANSI codes.
        """
        print(f"\n{_Colors.BOLD}{'='*80}")
        print(f"  TRACE TIMELINE: {trace.session_id}")
        print(f"{'='*80}{_Colors.RESET}\n")

        header = f"  {'Time':>8s}  {'Depth':>5s}  {'Iter':>4s}  {'Type':<16s}  {'Summary'}"
        print(header)
        print(f"  {'-'*8}  {'-'*5}  {'-'*4}  {'-'*16}  {'-'*40}")

        for event in trace.events:
            color = _EVENT_COLORS.get(event.event_type, _Colors.WHITE)
            summary = _event_summary(event)
            dur_str = f" ({event.duration:.2f}s)" if event.duration > 0.01 else ""

            print(
                f"  {event.timestamp:8.3f}  "
                f"{'  ' * event.depth}D{event.depth:<3d}  "
                f"{event.iteration:4d}  "
                f"{color}{event.event_type:<16s}{_Colors.RESET}  "
                f"{summary}{dur_str}"
            )

        print()

    @staticmethod
    def print_token_breakdown(trace: ExecutionTrace):
        """Print token usage breakdown by iteration and event type."""
        print(f"\n{_Colors.BOLD}TOKEN BREAKDOWN{_Colors.RESET}")
        print(f"  Total tokens: {trace.total_tokens}\n")

        # Gather per-iteration token counts from llm_call events
        iter_tokens = {}
        for event in trace.events:
            if event.event_type == "llm_call":
                usage = event.data.get("usage", {})
                tokens = usage.get("total_tokens", 0)
                key = (event.depth, event.iteration)
                iter_tokens[key] = iter_tokens.get(key, 0) + tokens

        if not iter_tokens:
            print("  No LLM call data found in trace.")
            return

        max_tokens = max(iter_tokens.values()) if iter_tokens else 1

        print(f"  {'Depth':>5s}  {'Iter':>4s}  {'Tokens':>8s}  Bar")
        print(f"  {'-'*5}  {'-'*4}  {'-'*8}  {'-'*40}")

        for (depth, iteration), tokens in sorted(iter_tokens.items()):
            bar_len = int(40 * tokens / max_tokens) if max_tokens > 0 else 0
            bar = "#" * bar_len
            print(f"  {depth:5d}  {iteration:4d}  {tokens:8d}  {_Colors.BLUE}{bar}{_Colors.RESET}")

        print()

    @staticmethod
    def print_span_map(trace: ExecutionTrace, context_length: int):
        """
        Print an ASCII visualization of which context spans were accessed.

        Shows a density bar chart across the context length, divided into bins.
        """
        print(f"\n{_Colors.BOLD}SPAN ACCESS MAP{_Colors.RESET}")
        print(f"  Context length: {context_length} chars\n")

        span_events = trace.get_events_by_type("span_access")
        if not span_events:
            print("  No span access events recorded.")
            print("  (Span tracking requires instrumented context access.)")
            return

        # Create bins
        num_bins = 60
        bin_size = max(1, context_length // num_bins)
        bins = [0] * num_bins

        for event in span_events:
            start = event.data.get("start", 0)
            end = event.data.get("end", 0)
            for i in range(num_bins):
                bin_start = i * bin_size
                bin_end = (i + 1) * bin_size
                # Check overlap between span and bin
                overlap = max(0, min(end, bin_end) - max(start, bin_start))
                if overlap > 0:
                    bins[i] += 1

        max_count = max(bins) if bins else 1
        density_chars = " .:-=+*#@"

        # Print the map
        print("  Position: ", end="")
        for i in range(0, num_bins, 10):
            label = str(i * bin_size)
            print(f"{label:<10s}", end="")
        print()

        print("  Density:  ", end="")
        for count in bins:
            idx = int((len(density_chars) - 1) * count / max_count) if max_count > 0 else 0
            char = density_chars[idx]
            if count > 0:
                print(f"{_Colors.GREEN}{char}{_Colors.RESET}", end="")
            else:
                print(" ", end="")
        print()

        print(f"\n  Legend: ' '=none  '.'=low  '#'=medium  '@'=high")
        print(f"  Total span accesses: {len(span_events)}")
        print()

    @staticmethod
    def print_recursion_tree(trace: ExecutionTrace):
        """
        Print the recursion tree structure.

        Shows depth levels with subcall relationships.
        """
        print(f"\n{_Colors.BOLD}RECURSION TREE{_Colors.RESET}\n")

        subcall_stack = []
        tree_lines = []

        for event in trace.events:
            indent = "  " * (event.depth + 1)

            if event.event_type == "subcall_start":
                preview = event.data.get("prompt_preview", "")[:60]
                tree_lines.append(
                    f"{indent}{_Colors.MAGENTA}+--> Subcall D{event.depth + 1} "
                    f"(iter {event.iteration}): {preview}...{_Colors.RESET}"
                )
                subcall_stack.append(event)

            elif event.event_type == "subcall_end":
                tokens = event.data.get("tokens", 0)
                resp = event.data.get("response_preview", "")[:60]
                tree_lines.append(
                    f"{indent}{_Colors.MAGENTA}<-- Return D{event.depth + 1} "
                    f"({tokens} tokens): {resp}...{_Colors.RESET}"
                )
                if subcall_stack:
                    subcall_stack.pop()

            elif event.event_type == "llm_call" and event.depth == 0:
                tree_lines.append(
                    f"{indent}{_Colors.BLUE}[LLM] iter {event.iteration} "
                    f"({event.data.get('response_length', 0)} chars, "
                    f"{event.duration:.2f}s){_Colors.RESET}"
                )

            elif event.event_type == "final_answer":
                ans = event.data.get("answer", "")[:60]
                tree_lines.append(
                    f"{indent}{_Colors.CYAN}*** FINAL: {ans}{_Colors.RESET}"
                )

        if not tree_lines:
            print("  (No subcall or structural events found)")
        else:
            print(f"  Root (D0) - {trace.root_prompt[:60]}")
            for line in tree_lines:
                print(line)

        print()

    @staticmethod
    def print_summary(trace: ExecutionTrace):
        """Print a one-page summary of the trace."""
        print(f"\n{_Colors.BOLD}{'='*60}")
        print(f"  TRACE SUMMARY")
        print(f"{'='*60}{_Colors.RESET}\n")

        print(f"  Session ID:     {trace.session_id}")
        print(f"  Root Prompt:    {trace.root_prompt[:80]}")
        print(f"  Context:        {trace.context_length} chars (SHA256: {trace.context_hash[:16]}...)")
        print(f"  Final Answer:   {(trace.final_answer or 'None')[:80]}")
        print(f"  Total Time:     {trace.total_time:.2f}s")
        print(f"  Total Tokens:   {trace.total_tokens}")
        print()

        # Config summary
        print(f"  {_Colors.BOLD}Config:{_Colors.RESET}")
        for key, value in trace.config.items():
            print(f"    {key}: {value}")
        print()

        # Event counts
        event_counts = {}
        for event in trace.events:
            event_counts[event.event_type] = event_counts.get(event.event_type, 0) + 1

        print(f"  {_Colors.BOLD}Events ({len(trace.events)} total):{_Colors.RESET}")
        for etype, count in sorted(event_counts.items()):
            color = _EVENT_COLORS.get(etype, _Colors.WHITE)
            print(f"    {color}{etype:<20s}{_Colors.RESET} {count}")
        print()

        # Depth stats
        max_depth = max((e.depth for e in trace.events), default=0)
        max_iter = max((e.iteration for e in trace.events), default=0)
        print(f"  Max Depth:      {max_depth}")
        print(f"  Max Iteration:  {max_iter}")

        # Error count
        error_events = trace.get_events_by_type("error")
        code_errors = sum(
            1 for e in trace.events
            if e.event_type == "code_exec" and e.data.get("error", False)
        )
        print(f"  Errors:         {len(error_events)} error events, {code_errors} code errors")
        print(f"\n{'='*60}\n")

    @staticmethod
    def export_html(trace: ExecutionTrace, output_path: str):
        """
        Export trace as a self-contained HTML file with interactive timeline.

        Generates a single HTML file with embedded CSS and JavaScript.
        Shows: timeline, code blocks with outputs, token usage chart.
        """
        events_json = []
        for event in trace.events:
            events_json.append({
                "timestamp": round(event.timestamp, 4),
                "event_type": event.event_type,
                "depth": event.depth,
                "iteration": event.iteration,
                "duration": round(event.duration, 4),
                "summary": _event_summary(event),
                "data": _sanitize_data(event.data),
            })

        import json
        events_str = json.dumps(events_json, indent=2, default=str)

        html_content = _HTML_TEMPLATE.format(
            session_id=html_module.escape(trace.session_id),
            root_prompt=html_module.escape(trace.root_prompt[:200]),
            context_length=trace.context_length,
            context_hash=trace.context_hash[:16],
            final_answer=html_module.escape((trace.final_answer or "None")[:200]),
            total_time=f"{trace.total_time:.2f}",
            total_tokens=trace.total_tokens,
            num_events=len(trace.events),
            events_json=events_str,
        )

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)


# ──────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────

def _event_summary(event: TraceEvent) -> str:
    """Generate a short summary string for a trace event."""
    data = event.data
    if event.event_type == "llm_call":
        return f"LLM response ({data.get('response_length', 0)} chars)"
    elif event.event_type == "code_exec":
        code = data.get("code", "")
        first_line = code.split('\n')[0][:60]
        err = " [ERROR]" if data.get("error") else ""
        return f"{first_line}{err}"
    elif event.event_type == "final_answer":
        return f"FINAL: {data.get('answer', '')[:60]}"
    elif event.event_type == "subcall_start":
        return f"-> subcall: {data.get('prompt_preview', '')[:60]}"
    elif event.event_type == "subcall_end":
        return f"<- subcall ({data.get('tokens', 0)} tokens)"
    elif event.event_type == "budget_check":
        return f"{data.get('action', '')}: {data.get('remaining', {})}"
    elif event.event_type == "span_access":
        return f"span [{data.get('start', 0)}:{data.get('end', 0)}]"
    elif event.event_type == "error":
        return f"{data.get('error_type', '')}: {data.get('error_message', '')[:60]}"
    return str(data)[:60]


def _sanitize_data(data: dict) -> dict:
    """Sanitize event data for HTML embedding (escape strings, truncate)."""
    result = {}
    for key, value in data.items():
        if isinstance(value, str):
            result[key] = value[:2000]
        elif isinstance(value, (int, float, bool)):
            result[key] = value
        elif isinstance(value, dict):
            result[key] = _sanitize_data(value)
        elif isinstance(value, list):
            result[key] = [
                _sanitize_data(v) if isinstance(v, dict)
                else str(v)[:500] if isinstance(v, str)
                else v
                for v in value[:50]  # Limit list length
            ]
        else:
            result[key] = str(value)[:500]
    return result


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RLM Trace: {session_id}</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', monospace; background: #1a1a2e; color: #e0e0e0; padding: 20px; }}
  h1 {{ color: #00d4ff; margin-bottom: 10px; }}
  h2 {{ color: #7b68ee; margin: 20px 0 10px; }}
  .summary {{ background: #16213e; padding: 15px; border-radius: 8px; margin-bottom: 20px; display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; }}
  .summary div {{ padding: 5px; }}
  .summary .label {{ color: #888; font-size: 0.85em; }}
  .summary .value {{ color: #00d4ff; font-size: 1.1em; font-weight: bold; }}
  .timeline {{ width: 100%; border-collapse: collapse; }}
  .timeline th {{ background: #16213e; color: #7b68ee; text-align: left; padding: 8px 12px; position: sticky; top: 0; }}
  .timeline td {{ padding: 6px 12px; border-bottom: 1px solid #222; font-size: 0.9em; }}
  .timeline tr:hover {{ background: #16213e; }}
  .timeline tr.expanded td {{ background: #1a1a3e; }}
  .event-llm_call {{ color: #6495ed; }}
  .event-code_exec {{ color: #98fb98; }}
  .event-final_answer {{ color: #00d4ff; font-weight: bold; }}
  .event-subcall_start, .event-subcall_end {{ color: #da70d6; }}
  .event-budget_check {{ color: #ffd700; }}
  .event-error {{ color: #ff6b6b; }}
  .event-span_access {{ color: #888; }}
  .detail {{ display: none; padding: 10px; background: #0f0f23; border-radius: 4px; margin: 5px 0; white-space: pre-wrap; font-size: 0.85em; max-height: 300px; overflow-y: auto; }}
  .detail.show {{ display: block; }}
  .clickable {{ cursor: pointer; }}
  .depth-indent {{ display: inline-block; }}
  .token-bar {{ display: inline-block; background: #6495ed; height: 12px; border-radius: 2px; }}
</style>
</head>
<body>
<h1>RLM Trace Viewer</h1>

<div class="summary">
  <div><span class="label">Session</span><br><span class="value">{session_id}</span></div>
  <div><span class="label">Prompt</span><br><span class="value">{root_prompt}</span></div>
  <div><span class="label">Context</span><br><span class="value">{context_length} chars</span></div>
  <div><span class="label">Answer</span><br><span class="value">{final_answer}</span></div>
  <div><span class="label">Time</span><br><span class="value">{total_time}s</span></div>
  <div><span class="label">Tokens</span><br><span class="value">{total_tokens}</span></div>
  <div><span class="label">Events</span><br><span class="value">{num_events}</span></div>
</div>

<h2>Event Timeline</h2>
<table class="timeline" id="timeline">
  <thead>
    <tr>
      <th>Time</th>
      <th>Depth</th>
      <th>Iter</th>
      <th>Type</th>
      <th>Summary</th>
      <th>Duration</th>
    </tr>
  </thead>
  <tbody id="timeline-body"></tbody>
</table>

<script>
const events = {events_json};

const tbody = document.getElementById('timeline-body');
events.forEach((evt, idx) => {{
  const tr = document.createElement('tr');
  tr.className = 'clickable';
  const indent = '&nbsp;&nbsp;'.repeat(evt.depth);
  tr.innerHTML = `
    <td>${{evt.timestamp.toFixed(3)}}</td>
    <td>${{indent}}D${{evt.depth}}</td>
    <td>${{evt.iteration}}</td>
    <td class="event-${{evt.event_type}}">${{evt.event_type}}</td>
    <td>${{escapeHtml(evt.summary)}}</td>
    <td>${{evt.duration > 0.01 ? evt.duration.toFixed(3) + 's' : ''}}</td>
  `;

  const detailRow = document.createElement('tr');
  detailRow.style.display = 'none';
  detailRow.innerHTML = `<td colspan="6"><div class="detail show"><pre>${{escapeHtml(JSON.stringify(evt.data, null, 2))}}</pre></div></td>`;

  tr.addEventListener('click', () => {{
    const isVisible = detailRow.style.display !== 'none';
    detailRow.style.display = isVisible ? 'none' : 'table-row';
    tr.classList.toggle('expanded', !isVisible);
  }});

  tbody.appendChild(tr);
  tbody.appendChild(detailRow);
}});

function escapeHtml(text) {{
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}}
</script>
</body>
</html>"""
