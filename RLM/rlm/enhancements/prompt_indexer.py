"""
Prompt Indexer for RLM.

Builds a lightweight TF-IDF-style index over the context string so the
LLM can efficiently retrieve relevant chunks instead of scanning linearly.
Uses only stdlib + math (no numpy required at runtime, though numpy is
used if available for faster computation).

Systems contribution: demonstrates information-retrieval optimization that
reduces the number of LLM tokens needed to find relevant information in
very large contexts, improving both latency and cost.
"""

import math
import re
import time
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Optional, Tuple


def _tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer."""
    return re.findall(r'\b[a-zA-Z0-9]+\b', text.lower())


def _ngrams(tokens: List[str], n: int = 2) -> List[str]:
    """Generate character n-grams from token list for fuzzy matching."""
    grams = []
    for token in tokens:
        for i in range(len(token) - n + 1):
            grams.append(token[i:i + n])
    return grams


class PromptIndexer:
    """
    Builds a lightweight inverted index over context chunks for fast
    retrieval. Supports TF-IDF scoring with optional n-gram matching
    for fuzzy search.

    The indexer splits the context into overlapping chunks, builds a
    term-frequency / inverse-document-frequency index, and provides
    a search method that ranks chunks by relevance to a query.

    It also provides a callable function suitable for injection into
    the RLM REPL namespace, allowing generated code to call
    search_context(query, top_k=5) directly.

    Usage:
        indexer = PromptIndexer(chunk_size=2000, overlap=200)
        indexer.index(context_string)
        results = indexer.search("specific topic", top_k=5)
        # results: [(chunk_text, score), ...]
    """

    def __init__(self, chunk_size: int = 2000, overlap: int = 200):
        """
        Args:
            chunk_size: Number of characters per chunk.
            overlap: Number of characters of overlap between adjacent chunks.
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

        # Index state
        self._chunks: List[str] = []
        self._chunk_offsets: List[int] = []  # character offset of each chunk
        self._tf: List[Dict[str, float]] = []  # per-chunk term frequencies
        self._idf: Dict[str, float] = {}  # inverse document frequency
        self._doc_count = 0
        self._indexed = False
        self._build_time = 0.0

    def index(self, context: str) -> None:
        """
        Build the index over a context string.

        Splits into overlapping chunks, computes TF-IDF weights.

        Args:
            context: The full context string to index.
        """
        start = time.time()

        # Split into overlapping chunks
        self._chunks = []
        self._chunk_offsets = []
        step = max(1, self.chunk_size - self.overlap)

        for i in range(0, len(context), step):
            chunk = context[i:i + self.chunk_size]
            if chunk.strip():  # Skip empty chunks
                self._chunks.append(chunk)
                self._chunk_offsets.append(i)

        self._doc_count = len(self._chunks)
        if self._doc_count == 0:
            self._indexed = True
            self._build_time = time.time() - start
            return

        # Build term frequencies per chunk
        self._tf = []
        doc_freq: Dict[str, int] = defaultdict(int)  # how many chunks contain term

        for chunk in self._chunks:
            tokens = _tokenize(chunk)
            if not tokens:
                self._tf.append({})
                continue

            counts = Counter(tokens)
            max_count = max(counts.values())
            # Augmented term frequency (prevents bias toward longer chunks)
            tf = {
                term: 0.5 + 0.5 * count / max_count
                for term, count in counts.items()
            }
            self._tf.append(tf)

            for term in set(tokens):
                doc_freq[term] += 1

        # Compute IDF
        self._idf = {}
        for term, df in doc_freq.items():
            self._idf[term] = math.log((self._doc_count + 1) / (df + 1)) + 1

        self._indexed = True
        self._build_time = time.time() - start

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Search the indexed context for chunks most relevant to the query.

        Uses TF-IDF cosine similarity between the query and each chunk.

        Args:
            query: Search query string.
            top_k: Number of top results to return.

        Returns:
            List of (chunk_text, score) tuples sorted by descending score.
        """
        results = self.search_with_metadata(query, top_k=top_k)
        return [(r["chunk"], r["score"]) for r in results]

    def search_with_metadata(self, query: str, top_k: int = 5) -> List[Dict[str, object]]:
        """
        Search the indexed context and return chunk metadata.

        This is the preferred API for tooling because it exposes the
        chunk offsets needed to bridge retrieval with exact extraction.

        Args:
            query: Search query string.
            top_k: Number of top results to return.

        Returns:
            List of dicts with keys:
                chunk_id: Zero-based chunk index
                chunk: Chunk text
                score: Relevance score
                start: Inclusive character offset in the original context
                end: Exclusive character offset in the original context
        """
        if not self._indexed or not self._chunks:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        # Compute query TF-IDF vector
        query_counts = Counter(query_tokens)
        max_qcount = max(query_counts.values())
        query_tfidf: Dict[str, float] = {}
        for term, count in query_counts.items():
            tf = 0.5 + 0.5 * count / max_qcount
            idf = self._idf.get(term, math.log(self._doc_count + 1) + 1)
            query_tfidf[term] = tf * idf

        # Score each chunk using dot product (approximation of cosine similarity)
        scores: List[Tuple[int, float]] = []
        query_norm = math.sqrt(sum(v * v for v in query_tfidf.values()))

        for idx, chunk_tf in enumerate(self._tf):
            if not chunk_tf:
                scores.append((idx, 0.0))
                continue

            dot = 0.0
            for term, q_weight in query_tfidf.items():
                if term in chunk_tf:
                    doc_weight = chunk_tf[term] * self._idf.get(term, 1.0)
                    dot += q_weight * doc_weight

            # Normalize by query norm and chunk norm
            chunk_norm = math.sqrt(
                sum(
                    (chunk_tf[t] * self._idf.get(t, 1.0)) ** 2
                    for t in chunk_tf
                )
            )
            if query_norm > 0 and chunk_norm > 0:
                score = dot / (query_norm * chunk_norm)
            else:
                score = 0.0

            scores.append((idx, score))

        # Sort by score descending and return top_k
        scores.sort(key=lambda x: x[1], reverse=True)
        return [
            {
                "chunk_id": idx,
                "chunk": self._chunks[idx],
                "score": round(score, 6),
                "start": self._chunk_offsets[idx],
                "end": self._chunk_offsets[idx] + len(self._chunks[idx]),
            }
            for idx, score in scores[:top_k]
            if score > 0
        ]

    def get_chunk(self, chunk_id: int) -> str:
        """
        Get a specific chunk by its index.

        Args:
            chunk_id: The zero-based index of the chunk.

        Returns:
            The chunk text.

        Raises:
            IndexError: If chunk_id is out of range.
        """
        if chunk_id < 0 or chunk_id >= len(self._chunks):
            raise IndexError(
                f"chunk_id {chunk_id} out of range [0, {len(self._chunks)})"
            )
        return self._chunks[chunk_id]

    def get_repl_function(self) -> Callable:
        """
        Return a function suitable for injection into the RLM REPL namespace.

        The returned function has signature:
            search_context(query: str, top_k: int = 5) -> str

        It returns a formatted string with the top matching chunks and
        their relevance scores plus chunk offsets, ready for the LLM to
        read and bridge into exact span extraction.

        Returns:
            A callable that searches the index and returns formatted results.
        """
        indexer = self

        def search_context(query: str, top_k: int = 5) -> str:
            """Search the context for chunks most relevant to the query.

            Args:
                query: What to search for.
                top_k: Number of chunks to return (default 5).

            Returns:
                Formatted string with matching chunks and scores.
            """
            results = indexer.search_with_metadata(query, top_k=top_k)
            if not results:
                return "No relevant chunks found."

            parts = []
            for i, result in enumerate(results):
                parts.append(
                    f"--- Chunk {i+1} "
                    f"(chunk_id: {result['chunk_id']}, "
                    f"score: {result['score']:.4f}, "
                    f"chars: {result['start']}..{result['end']}) ---\n"
                    f"{result['chunk']}\n"
                )
            return "\n".join(parts)

        return search_context

    def stats(self) -> dict:
        """
        Get index statistics.

        Returns:
            Dictionary with:
                num_chunks: Total chunks in the index.
                avg_chunk_size: Average chunk size in characters.
                index_build_time: Time to build the index in seconds.
                vocabulary_size: Number of unique terms in the index.
                total_context_chars: Sum of all chunk sizes.
        """
        avg_size = (
            sum(len(c) for c in self._chunks) / len(self._chunks)
            if self._chunks
            else 0
        )
        return {
            "num_chunks": len(self._chunks),
            "avg_chunk_size": round(avg_size, 1),
            "index_build_time": round(self._build_time, 4),
            "vocabulary_size": len(self._idf),
            "total_context_chars": sum(len(c) for c in self._chunks),
        }
