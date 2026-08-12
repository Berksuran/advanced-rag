"""
Step 6: Rerank
------------------
Dense/BM25 retrieval (Step 5) is fast but relies on comparing pre-computed
representations (embeddings) or keyword overlap — it can't fully judge whether a
candidate chunk actually answers the query. A cross-encoder reranker feeds the
(query, chunk) pair into the model TOGETHER, letting it attend across both texts
at once, which produces a much more accurate relevance score. This is too slow to
run over the whole corpus, so we only apply it to the top-N candidates already
retrieved by the hybrid retriever.

Uses an open-source cross-encoder (via sentence-transformers) rather than a paid
API, since this step doesn't need generative capability — just a relevance score.
"""

from pathlib import Path
from sentence_transformers import CrossEncoder

from retrieval import HybridRetriever
from query_rewrite import get_rewriter, rewrite_query

PROJECT_ROOT = Path(__file__).parent.parent
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, model_name: str = RERANKER_MODEL):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        """candidates: list of chunk dicts (must have a 'text' key), as returned by
        HybridRetriever.retrieve(). Returns the top_k candidates re-sorted by
        cross-encoder relevance score (added as 'rerank_score')."""
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)

        for c, score in zip(candidates, scores):
            c["rerank_score"] = float(score)

        reranked = sorted(candidates, key=lambda c: -c["rerank_score"])
        return reranked[:top_k]


if __name__ == "__main__":
    retriever = HybridRetriever(
        chunks_path=PROJECT_ROOT / "data" / "processed" / "chunks_recursive.jsonl",
        collection_name="fastapi_docs_recursive",
    )
    reranker = Reranker()
    rewriter = get_rewriter()

    question = "how do i make a field optional in my request body"
    rewritten = rewrite_query(rewriter, question)
    all_queries = [rewritten.rewritten_query] + rewritten.sub_queries

    # Retrieve a wider candidate pool (top 15) so the reranker has more to work with
    candidates = retriever.retrieve(all_queries, k_per_query=10, final_k=15)

    print(f"Question: {question}\n")
    print("--- BEFORE rerank (RRF order) ---")
    for c in candidates[:5]:
        print(f"[{c['rrf_score']}] {c['title']} ({c['chunk_id']})")

    # Rerank against the ORIGINAL (rewritten) query, not the sub-queries —
    # we want relevance to what the user actually asked.
    top_results = reranker.rerank(rewritten.rewritten_query, candidates, top_k=5)

    print("\n--- AFTER rerank (cross-encoder order) ---")
    for c in top_results:
        print(f"[{c['rerank_score']:.3f}] {c['title']} ({c['chunk_id']})")
        print("  " + c["text"][:150].replace("\n", " ") + "...")
        print()