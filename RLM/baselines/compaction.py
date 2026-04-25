"""
Compaction baseline (from the RLM paper, Zhang et al. 2025).

Two-stage approach:
  1. **Extraction** -- Split the document into chunks.  For each chunk,
     ask the LLM to extract information relevant to the question.
     Chunks are processed in parallel via ``ThreadPoolExecutor``.
  2. **Answering** -- Concatenate the extracted snippets and ask the LLM
     to produce a final answer.
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

from rlm.clients.base_lm import BaseLM
from .base_baseline import BaseBaseline


class CompactionBaseline(BaseBaseline):
    """Two-stage compaction baseline."""

    def __init__(
        self,
        client: BaseLM,
        model_name: str,
        verbose: bool = True,
        chunk_size: int = 4000,
        max_workers: int = 8,
    ):
        """
        Args:
            client: LLM client implementing ``BaseLM``.
            model_name: Model identifier.
            verbose: Print progress.
            chunk_size: Number of characters per document chunk.
            max_workers: Maximum threads for parallel extraction.
        """
        super().__init__(client, model_name, verbose=verbose)
        self.chunk_size = chunk_size
        self.max_workers = max_workers

    # ------------------------------------------------------------------ #
    # BaseBaseline interface
    # ------------------------------------------------------------------ #

    def run(self, document: str, question: str) -> Dict:
        start = time.time()
        total_tokens = 0
        num_calls = 0

        # ── Stage 1: chunk + extract ──
        chunks = self._split_into_chunks(document)
        if self.verbose:
            print(
                f"[CompactionBaseline] Stage 1: extracting from "
                f"{len(chunks)} chunks ({self.chunk_size} chars each) ..."
            )

        extractions = self._extract_parallel(chunks, question)

        # Accumulate tokens from extraction calls
        # (usage is tracked per-call inside _extract_single; we count here)
        # We track in _extract_parallel below.
        total_tokens += extractions["tokens"]
        num_calls += extractions["calls"]
        extracted_texts: List[str] = extractions["texts"]

        # Combine extractions, skipping empties
        combined = "\n\n".join(t for t in extracted_texts if t.strip())

        if self.verbose:
            print(
                f"[CompactionBaseline] Stage 1 done: "
                f"{len(combined)} chars of extracted info"
            )

        # ── Stage 2: answer from extracted info ──
        if self.verbose:
            print("[CompactionBaseline] Stage 2: answering from extracted info ...")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are given information extracted from a long document. "
                    "Answer the question based only on this extracted information. "
                    "Be concise and accurate."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Extracted information:\n{combined}\n\n"
                    f"Question: {question}"
                ),
            },
        ]

        answer = self._call_llm(messages)
        usage = self._get_usage()
        total_tokens += usage.total_tokens
        num_calls += 1

        elapsed = time.time() - start

        if self.verbose:
            print(
                f"[CompactionBaseline] Done in {elapsed:.2f}s, "
                f"{total_tokens} tokens, {num_calls} LLM calls"
            )

        return self._make_result(
            answer=answer,
            elapsed=elapsed,
            total_tokens=total_tokens,
            num_calls=num_calls,
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _split_into_chunks(self, document: str) -> List[str]:
        """Split *document* into non-overlapping chunks of ``self.chunk_size`` chars."""
        chunks = []
        for i in range(0, len(document), self.chunk_size):
            chunks.append(document[i : i + self.chunk_size])
        return chunks

    def _extract_single(self, chunk: str, question: str) -> tuple:
        """Ask the LLM to extract relevant info from one chunk.

        Returns (extracted_text, token_count).
        """
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an information extractor. Given a passage from a "
                    "larger document and a question, extract ONLY the sentences "
                    "or facts from the passage that are relevant to answering "
                    "the question. If nothing is relevant, respond with an "
                    "empty string."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Passage:\n{chunk}\n\n"
                    f"Question: {question}\n\n"
                    "Extracted relevant information:"
                ),
            },
        ]
        response = self._call_llm(messages)
        usage = self._get_usage()
        return response, usage.total_tokens

    def _extract_parallel(
        self, chunks: List[str], question: str
    ) -> Dict:
        """Run extraction over all chunks using a thread pool.

        Returns dict with keys: texts, tokens, calls.
        """
        texts: List[str] = [""] * len(chunks)
        total_tokens = 0
        num_workers = min(self.max_workers, len(chunks)) or 1

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(self._extract_single, chunk, question): idx
                for idx, chunk in enumerate(chunks)
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    text, tokens = future.result()
                    texts[idx] = text
                    total_tokens += tokens
                except Exception as exc:
                    if self.verbose:
                        print(f"[CompactionBaseline] Chunk {idx} failed: {exc}")
                    texts[idx] = ""

        return {
            "texts": texts,
            "tokens": total_tokens,
            "calls": len(chunks),
        }
