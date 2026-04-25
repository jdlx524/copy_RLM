"""
RLM Systems Enhancements

Modular scalability and performance optimizations for the RLM engine:

- AsyncSubcallManager: Parallel execution of LLM/RLM subcalls
- BudgetController: Adaptive resource budget management
- PromptIndexer: TF-IDF context indexing for fast retrieval
- TraceAnalyzer: Post-hoc execution trace analysis
- EnhancedRLM: Integrated RLM subclass with all enhancements
"""

from .async_subcalls import AsyncSubcallManager
from .budget_controller import BudgetController
from .prompt_indexer import PromptIndexer
from .trace_analyzer import TraceAnalyzer, TraceReport, ComparisonReport
from .enhanced_rlm import EnhancedRLM

__all__ = [
    "AsyncSubcallManager",
    "BudgetController",
    "PromptIndexer",
    "TraceAnalyzer",
    "TraceReport",
    "ComparisonReport",
    "EnhancedRLM",
]
