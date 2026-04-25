# RLM: Recursive Language Models with Systems Optimisation

**CMU 11-868 Large Language Model Systems — Course Project**

Team: Bhuvan, Qiyue, Linyu

Reimplementation of [Recursive Language Models](https://arxiv.org/abs/2512.24601) (Zhang et al., 2024) — an inference-time scaffold that lets an LLM programmatically decompose long-context tasks by writing and executing code in a sandboxed REPL.

---

## What is RLM?

Standard LLMs struggle with long documents because they try to process everything in a single forward pass. RLM takes a different approach:

1. The full document is stored in a variable called `context`
2. The LLM writes Python code in ` ```repl ` blocks to inspect, slice, and search the context
3. Code executes in a sandboxed REPL — the LLM sees the output
4. The LLM can recursively call itself (`rlm_query()`) on sub-problems
5. When ready, the LLM writes `FINAL(answer)` to return the result

This turns a single monolithic LLM call into an iterative, programmatic exploration — similar to how a human would work through a long document.

```
┌─────────────────────────────────────────────┐
│  User Question + Long Document (context)    │
└──────────────────┬──────────────────────────┘
                   │
        ┌──────────▼──────────┐
        │   RLM Core Loop     │
        │                     │
        │  1. LLM generates   │◄──────────────┐
        │     ```repl code    │               │
        │  2. Sandbox executes│               │
        │  3. LLM sees output │               │
        │  4. Check FINAL()   │──── no ───────┘
        │                     │
        └──────────┬──────────┘
                   │ yes
                   ▼
            ┌──────────┐
            │  Answer  │
            └──────────┘
```

---

## Repository Structure

```
.
├── proposal.pdf                 # Project proposal submitted for CMU 11-868
├── upgrade_ideas_plan.md        # 6 deep-dived extension ideas with implementations
│
├── RLM/                         # Main implementation
│   ├── rlm/                     # Core RLM library
│   │   ├── core/
│   │   │   ├── rlm.py           # Main RLM engine (iterative loop)
│   │   │   └── types.py         # All data types (RLMConfig, RLMChatCompletion, etc.)
│   │   ├── clients/
│   │   │   ├── base_lm.py       # Abstract LLM client interface
│   │   │   ├── openai_client.py # OpenAI/vLLM/Ollama client
│   │   │   └── huggingface_client.py  # Local HuggingFace inference
│   │   ├── environments/
│   │   │   ├── base_env.py      # Abstract REPL environment
│   │   │   └── local_repl.py    # Sandboxed Python exec() environment
│   │   ├── enhancements/
│   │   │   ├── async_subcalls.py    # Parallel subcall execution
│   │   │   ├── budget_controller.py # Adaptive resource budgeting
│   │   │   ├── prompt_indexer.py    # TF-IDF context search
│   │   │   ├── trace_analyzer.py    # Post-hoc execution analysis
│   │   │   └── enhanced_rlm.py     # RLM subclass with all enhancements
│   │   ├── tracing/
│   │   │   ├── recorder.py      # Full execution trace recording
│   │   │   ├── replayer.py      # Replay traces without API calls
│   │   │   └── visualizer.py    # Timeline, token charts, HTML export
│   │   ├── logger/
│   │   │   └── rlm_logger.py    # Session-based JSONL logging
│   │   └── utils/
│   │       ├── parsing.py       # Code block extraction, FINAL() detection
│   │       ├── prompts.py       # System prompt and prompt construction
│   │       └── token_utils.py   # Token counting and cost estimation
│   │
│   ├── baselines/               # Comparison methods
│   │   ├── vanilla.py           # Direct prompting (full context in one call)
│   │   ├── compaction.py        # Chunk → extract → answer (two-stage)
│   │   └── react.py             # ReAct: think → act → observe loop
│   │
│   ├── evaluation/              # Benchmarking pipeline
│   │   ├── datasets.py          # NeedleInHaystack, MultiHopQA, Summarization, CodeRepo
│   │   ├── browsecomp.py        # BrowseComp-Plus (multi-hop cross-reference)
│   │   ├── metrics.py           # exact_match, contains_match, f1, list_recall
│   │   ├── runner.py            # BenchmarkRunner orchestration
│   │   ├── ablation.py          # Ablation study harness (5 predefined studies)
│   │   ├── visualize.py         # Accuracy/token/method comparison charts
│   │   └── ablation_visualize.py # Ablation result tables and plots
│   │
│   ├── minitorch/               # Custom deep learning framework (from HW1-5)
│   │   ├── autodiff.py          # Automatic differentiation engine
│   │   ├── tensor.py            # Tensor implementation
│   │   ├── module.py            # Neural network module system
│   │   ├── modules_basic.py     # Embedding, Linear, LayerNorm, Dropout
│   │   ├── modules_transfomer.py # MultiHeadAttention, TransformerLayer, DecoderLM
│   │   ├── nn.py                # Softmax, GELU, loss functions
│   │   ├── cuda_ops.py          # CUDA operations
│   │   ├── cuda_kernel_ops.py   # Custom CUDA kernels
│   │   ├── fast_ops.py          # Optimized CPU operations
│   │   └── ...                  # Tensor data, functions, ops, optimizer
│   │
│   ├── examples/
│   │   ├── quickstart.py        # Basic RLM demo (needs API key)
│   │   ├── needle_in_haystack_benchmark.py  # Parameterized benchmark
│   │   └── integration_demo.py  # Full pipeline demo (no API key needed)
│   │
│   ├── tests/                   # 206 unit tests
│   │   ├── test_rlm.py          # Core engine + REPL sandbox tests
│   │   ├── test_tracing.py      # Trace recording/replay/visualization
│   │   ├── test_baselines.py    # All baseline methods
│   │   ├── test_evaluation.py   # Datasets, metrics, runner, ablation
│   │   └── test_enhancements.py # All systems enhancements
│   │
│   ├── run_benchmark.py         # CLI: run full benchmark suite
│   ├── run_ablations.py         # CLI: run ablation studies
│   ├── setup.py
│   └── requirements.txt
```

---

## Setup

```bash
cd RLM

# Install with OpenAI backend (most common)
pip install -e ".[openai]"

# Or install everything
pip install -e ".[all]"

# Or just the basics (for local models only)
pip install -e .
```

**Dependencies:**
- **Required:** `numpy>=1.24.0`
- **OpenAI backend:** `openai>=1.0.0`
- **HuggingFace backend:** `transformers>=4.35.0`, `torch>=2.0.0`
- **Token counting:** `tiktoken>=0.5.0` (optional, falls back to estimation)
- **Visualization:** `matplotlib` (optional, falls back to text tables)

---

## Quick Start

### 1. Run the integration demo (no API key needed)

```bash
cd RLM
python examples/integration_demo.py
```

This uses a MockLLM to demonstrate the full pipeline: dataset generation, RLM execution, baseline comparison, metrics, and tracing — all without any API calls.

### 2. Run with a real model

```bash
export OPENAI_API_KEY=sk-...

# Basic usage
python examples/quickstart.py

# With a local model (Ollama)
ollama serve  # in another terminal
python examples/quickstart.py --backend openai --base-url http://localhost:11434/v1 --model llama3.1
```

### 3. Use RLM in your own code

```python
from rlm import RLM, RLMConfig
from rlm.clients import get_client

client = get_client("openai", model_name="gpt-4o-mini")
config = RLMConfig(max_depth=2, max_iterations=15)
engine = RLM(config=config, client=client)

result = engine.completion("Your long document here... Question: What is X?")
print(result.response)        # The answer
print(result.num_iterations)  # How many REPL iterations it took
print(result.usage_summary)   # Token usage
```

---

## Running Benchmarks

### Full benchmark (RLM vs baselines across all datasets)

```bash
cd RLM

# With OpenAI
python run_benchmark.py --model gpt-4o-mini

# Quick smoke test (smaller configs)
python run_benchmark.py --model gpt-4o-mini --quick

# Specific dataset only
python run_benchmark.py --model gpt-4o-mini --dataset needle_in_haystack

# With enhanced RLM (prompt indexing + budget control)
python run_benchmark.py --model gpt-4o-mini --enhanced

# With a local model via vLLM
python run_benchmark.py --model llama3 --backend openai --base-url http://localhost:8000/v1
```

**CLI flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `gpt-4o-mini` | Model name |
| `--backend` | `openai` | `openai` or `huggingface` |
| `--base-url` | — | API URL for local models (vLLM, Ollama) |
| `--api-key` | env var | API key |
| `--dataset` | all | Run specific dataset only |
| `--enhanced` | off | Include EnhancedRLM in comparison |
| `--quick` | off | Smaller configs for faster runs |
| `--max-depth` | 2 | Max RLM recursion depth to test |
| `--trials` | 1 | Repetitions per config |
| `--no-baselines` | off | Skip baselines, RLM only |
| `--output` | `benchmark_results.json` | Results output path |
| `--report-dir` | `benchmark_report/` | Report + plots directory |

### Ablation studies

```bash
# All ablations
python run_ablations.py --model gpt-4o-mini

# Specific ablation
python run_ablations.py --model gpt-4o-mini --ablation depth_study
```

**Predefined ablation studies:**

| Name | What it varies | Values tested |
|------|---------------|---------------|
| `depth_study` | `max_depth` | 1, 2, 3, 4 |
| `indexing_impact` | `enable_indexing` | True, False |
| `budget_strategy` | `max_tokens` | None, 50K, 100K, 200K |
| `serial_vs_async` | `enable_async` | False, True |
| `iteration_limit` | `max_iterations` | 10, 15, 20, 30 |

---

## Evaluation Datasets

All datasets are **synthetically generated** — no external data needed.

| Dataset | Description | Key Parameters |
|---------|-------------|----------------|
| **NeedleInHaystack** | Find a hidden fact in filler text | `num_paragraphs`, `needle_position` (0.0-1.0), `needle_type` (code/number/name/fact) |
| **MultiHopQA** | Answer requires chaining facts across multiple paragraphs | `num_facts`, `num_hops`, `num_filler_paragraphs` |
| **SummarizationTask** | Extract all key points from a document with filler | `num_key_points`, `filler_ratio` |
| **CodeRepoTask** | Find a bug in a synthetic codebase | `num_files`, `bug_type` (off_by_one/null_reference/race_condition/type_mismatch) |
| **BrowseCompPlus** | Cross-reference synthesis across multiple articles with distractors | `difficulty` (easy/medium/hard), `topic` (science/history/technology/mixed) |

---

## REPL Primitives

When the LLM runs inside RLM, it has access to these functions in the sandbox:

| Function | Description |
|----------|-------------|
| `context` | The full input document (string variable) |
| `llm_query(prompt)` | Send a prompt to the LLM, get a string response |
| `rlm_query(prompt)` | Recursively invoke RLM on a sub-problem |
| `llm_query_batched(prompts)` | Parallel LLM calls on a list of prompts |
| `rlm_query_batched(prompts)` | Parallel recursive RLM calls |
| `slice_context(i, j)` | Safe substring `context[i:j]` with bounds checking |
| `find_in_context(pattern)` | Find all occurrences of a pattern (supports regex) |
| `split_blocks(strategy)` | Split context into blocks (`line`/`paragraph`/`sentence`/`tokens`) |
| `FINAL_VAR(var_name)` | Return a variable's value as the final answer |
| `SHOW_VARS()` | List all user-defined variables |

The LLM writes `FINAL(answer)` outside code blocks to terminate.

---

## Systems Enhancements

These are our **systems contributions** beyond the base RLM reimplementation:

### Prompt Indexer
TF-IDF index over the context for O(1) retrieval instead of scanning the full document. Injects `search_context(query, top_k)` into the REPL.

### Budget Controller
Adaptive resource management with diminishing returns detection. Tracks tokens, time, cost, and API calls. Automatically terminates or forces an answer when budget is low.

### Async Subcall Manager
Parallelizes independent `llm_query_batched()` and `rlm_query_batched()` calls using a thread pool. Tracks speedup metrics.

### Trace Analyzer
Post-hoc analysis of execution traces. Identifies wasted iterations, redundant queries, and generates optimization suggestions.

### EnhancedRLM
Single entry point combining all enhancements:

```python
from rlm.enhancements import EnhancedRLM

engine = EnhancedRLM(
    config=config, client=client,
    enable_indexing=True,     # TF-IDF context search
    enable_budget=True,       # Adaptive budgeting
    enable_async=True,        # Parallel subcalls
    enable_tracing=True,      # Full execution tracing
)
result = engine.completion("Your question about a long document...")
report = engine.get_enhancement_report()  # See what each enhancement did
```

---

## Tracing & Debugging

Every RLM execution can be fully traced and replayed:

```python
from rlm import RLM, RLMConfig, TraceRecorder, TraceVisualizer

recorder = TraceRecorder()
engine = RLM(config=config, client=client, trace_recorder=recorder)
result = engine.completion("...")

trace = engine.get_trace()

# Print timeline to terminal
TraceVisualizer.print_timeline(trace)
TraceVisualizer.print_token_breakdown(trace)
TraceVisualizer.print_recursion_tree(trace)

# Export interactive HTML
TraceVisualizer.export_html(trace, "trace_output.html")

# Save and replay later (no API calls needed)
trace.save("my_trace.json")

from rlm import TraceReplayer, ExecutionTrace
loaded = ExecutionTrace.load("my_trace.json")
replayer = TraceReplayer(loaded)
replay = replayer.replay(context="...")
print(f"Matched original: {replay.matches_original}")
```

**Recorded events:** `llm_call`, `code_exec`, `subcall_start`, `subcall_end`, `final_answer`, `budget_check`, `error`, `span_access`

---

## Baselines

Three comparison methods are implemented:

| Method | How it works | Strengths | Weaknesses |
|--------|-------------|-----------|------------|
| **Vanilla** | Send full document + question in one LLM call | Simple, fast | Fails on long documents, context window limits |
| **Compaction** | Chunk document -> extract relevant info -> answer from extracts | Handles length, parallel extraction | Loses context between chunks |
| **ReAct** | Think -> Act (SEARCH/READ) -> Observe loop | Targeted exploration | Sequential, can get stuck in loops |

---

## MiniTorch

The `minitorch/` directory contains our custom deep learning framework built from scratch across HW1-5 of the course. It includes:

- **Autodiff engine** — automatic differentiation with computation graphs
- **Tensor system** — N-dimensional tensors with broadcasting
- **Neural network modules** — Embedding, Linear, LayerNorm, Dropout
- **Transformer** — MultiHeadAttention, FeedForward, TransformerLayer, DecoderLM
- **CUDA kernels** — Custom GPU operations for matrix multiply and softmax
- **Optimized CPU ops** — Parallel operations via Numba

MiniTorch is included as the foundation built during the course. The RLM system uses API-based and HuggingFace backends for LLM inference, matching the original paper's design.

---

## Running Tests

```bash
cd RLM

# Run all 206 tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_rlm.py -v        # Core engine (23 tests)
python -m pytest tests/test_tracing.py -v     # Tracing system (36 tests)
python -m pytest tests/test_baselines.py -v   # Baselines (35+ tests)
python -m pytest tests/test_evaluation.py -v  # Datasets, metrics, runner (50+ tests)
python -m pytest tests/test_enhancements.py -v # Systems enhancements (50+ tests)
```

All tests use mock LLMs — no API keys or GPU required.

---

## Configuration Reference

### RLMConfig

```python
RLMConfig(
    backend="openai",              # "openai" or "huggingface"
    model_name="gpt-4o-mini",      # Model identifier
    recursive_model_name=None,     # Model for subcalls (defaults to model_name)
    environment="local",           # REPL environment type
    max_iterations=30,             # Max REPL iterations per call
    max_depth=1,                   # Max recursion depth (0-indexed)
    max_errors=3,                  # Consecutive errors before abort
    max_budget=None,               # USD cost limit
    max_timeout=None,              # Seconds limit
    max_tokens=None,               # Total token limit
    max_output_chars=20000,        # Max chars per code execution output
    verbose=True,                  # Print iteration details
    backend_kwargs={},             # Passed to LLM client
    custom_tools={},               # Inject custom functions into REPL
)
```

### Supported backends

```python
from rlm.clients import get_client

# OpenAI
client = get_client("openai", model_name="gpt-4o-mini")

# OpenAI-compatible (vLLM, Ollama, LiteLLM)
client = get_client("openai", model_name="llama3", base_url="http://localhost:8000/v1")

# Local HuggingFace
client = get_client("huggingface", model_name="meta-llama/Llama-3-8B-Instruct", device="auto")
```

---

## Key Files to Read First

If you're getting oriented with the codebase:

1. **`RLM/rlm/core/rlm.py`** — The main loop. Start here.
2. **`RLM/rlm/utils/prompts.py`** — The system prompt that tells the LLM how to use the REPL.
3. **`RLM/rlm/environments/local_repl.py`** — The sandboxed execution environment.
4. **`RLM/examples/integration_demo.py`** — See everything work together.
5. **`RLM/rlm/enhancements/enhanced_rlm.py`** — How enhancements compose with the core.
6. **`upgrade_ideas_plan.md`** — Future extension ideas with full implementation plans.

---

## References

- [RLM Paper](https://arxiv.org/abs/2512.24601) — Zhang et al., "Recursive Language Models"
- [Reference Implementation](https://github.com/alexzhang13/rlm.git) — Original codebase by the authors
- [BrowseComp](https://arxiv.org/abs/2501.04893) — OpenAI benchmark for deep browsing (inspired our BrowseComp-Plus)
- [ReAct](https://arxiv.org/abs/2210.03629) — Yao et al., reasoning + acting baseline
