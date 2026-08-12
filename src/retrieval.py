"""
Step 5: Retrieve (Hybrid Search + Multi-Query)
---------------------------------------------------
Combines two retrieval signals:
- Dense search (ChromaDB / OpenAI embeddings): captures semantic similarity, good for
  conceptual questions where the user's wording differs from the docs.
- Sparse search (BM25): captures exact keyword/term matches, good for specific class
  names, decorators, parameter names (e.g. "BackgroundTasks", "Depends").

Results from both signals, across all query variants (the rewritten query + sub-queries
from Step 4), are merged using Reciprocal Rank Fusion (RRF) — a simple, robust way to
combine multiple ranked lists without needing to normalize incompatible similarity scores.
"""

import json
import re
from pathlib import Path
from collections import defaultdict

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

from query_rewrite import get_rewriter, rewrite_query

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
EMBEDDING_MODEL = "text-embedding-3-small"

RRF_K = 60  # standard RRF damping constant


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self, chunks_path: Path, collection_name: str):
        with open(chunks_path, encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}

        # BM25 index
        corpus_tokens = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

        # Dense index (ChromaDB, already built by embed_index.py)
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(CHROMA_DIR),
        )

    def _dense_search(self, query: str, k: int) -> list[str]:
        results = self.vectorstore.similarity_search(query, k=k)
        return [r.metadata["chunk_id"] for r in results]

    def _bm25_search(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        top_idx = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self.chunks[i]["chunk_id"] for i in top_idx if scores[i] > 0]

    def _rrf_fuse(self, ranked_lists: list[list[str]]) -> list[tuple[str, float]]:
        scores = defaultdict(float)
        for ranked_list in ranked_lists:
            for rank, chunk_id in enumerate(ranked_list):
                scores[chunk_id] += 1.0 / (RRF_K + rank + 1)
        return sorted(scores.items(), key=lambda x: -x[1])

    def retrieve(self, queries: list[str], k_per_query: int = 10, final_k: int = 15) -> list[dict]:
        """Runs dense + BM25 search for each query variant, fuses everything with RRF,
        and returns the top final_k chunks (deduplicated, with full chunk data)."""
        ranked_lists = []
        for q in queries:
            ranked_lists.append(self._dense_search(q, k_per_query))
            ranked_lists.append(self._bm25_search(q, k_per_query))

        fused = self._rrf_fuse(ranked_lists)
        top_chunk_ids = [chunk_id for chunk_id, _ in fused[:final_k]]

        results = []
        for chunk_id in top_chunk_ids:
            chunk = dict(self.chunk_by_id[chunk_id])
            chunk["rrf_score"] = round(dict(fused)[chunk_id], 4)
            results.append(chunk)
        return results


if __name__ == "__main__":
    retriever = HybridRetriever(
        chunks_path=PROJECT_ROOT / "data" / "processed" / "chunks_recursive.jsonl",
        collection_name="fastapi_docs_recursive",
    )

    rewriter = get_rewriter()
    question = "how do i make a field optional in my request body"
    rewritten = rewrite_query(rewriter, question)
    all_queries = [rewritten.rewritten_query] + rewritten.sub_queries

    print(f"Question: {question}")
    print(f"Query variants used for retrieval:")
    for q in all_queries:
        print(f"  - {q}")
    print()

    results = retriever.retrieve(all_queries, k_per_query=10, final_k=8)

    print(f"--- Top {len(results)} fused results ---")
    for r in results:
        print(f"[{r['rrf_score']}] {r['title']} ({r['chunk_id']})")
        print("  " + r["text"][:150].replace("\n", " ") + "...")
        print()