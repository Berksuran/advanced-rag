"""
Step 9a: Retrieval Evaluation
----------------------------------
Runs every golden question through the pipeline (rewrite -> hybrid retrieve -> rerank)
and checks where the known ground-truth chunk lands in the ranked results, both BEFORE
and AFTER reranking. This quantifies:
  - How good is retrieval alone (dense + BM25 + multi-query + RRF)?
  - How much does the cross-encoder rerank step actually help (or hurt)?

Metrics:
  - Hit Rate@k: fraction of questions where the ground-truth chunk appears in the top-k
  - MRR (Mean Reciprocal Rank): average of 1/rank of the ground-truth chunk (0 if absent
    from the considered pool)

Output: eval/retrieval_eval_results.jsonl (per-question detail)
        printed summary table (overall + by category)
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict

from tqdm import tqdm

from retrieval import HybridRetriever
from rerank import Reranker
from query_rewrite import get_rewriter, rewrite_query

PROJECT_ROOT = Path(__file__).parent.parent
GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_testset.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "eval" / "retrieval_eval_results.jsonl"

RETRIEVE_POOL_SIZE = 20  # candidates pulled before reranking
RERANK_TOP_K = 10        # how many we keep after reranking
K_VALUES = [1, 3, 5, 10]


def rank_of(chunk_id: str, ranked_ids: list[str]) -> int | None:
    """1-indexed rank of chunk_id in ranked_ids, or None if absent."""
    try:
        return ranked_ids.index(chunk_id) + 1
    except ValueError:
        return None

def source_rank_of(gt_source_path: str, ranked_chunks: list[dict]) -> int | None:
    """1-indexed rank of the first chunk whose source_path matches the ground truth's,
    used for fair comparison across different chunking strategies (chunk boundaries
    differ, but the source document is a stable comparison unit)."""
    for i, c in enumerate(ranked_chunks):
        if c["source_path"] == gt_source_path:
            return i + 1
    return None

def hit_rate_at_k(ranks: list[int | None], k: int) -> float:
    hits = sum(1 for r in ranks if r is not None and r <= k)
    return hits / len(ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    scores = [1.0 / r if r is not None else 0.0 for r in ranks]
    return sum(scores) / len(scores) if scores else 0.0


def evaluate(chunks_path: Path, collection_name: str, limit: int | None = None):
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = [json.loads(line) for line in f]
    if limit:
        golden = golden[:limit]

    retriever = HybridRetriever(chunks_path=chunks_path, collection_name=collection_name)
    reranker = Reranker()
    rewriter = get_rewriter()

    results = []
    for item in tqdm(golden, desc="Evaluating retrieval"):
        question = item["question"]
        gt_chunk_id = item["ground_truth_chunk_id"]

        rewritten = rewrite_query(rewriter, question)
        all_queries = [rewritten.rewritten_query] + rewritten.sub_queries

        candidates = retriever.retrieve(all_queries, k_per_query=10, final_k=RETRIEVE_POOL_SIZE)
        pre_rerank_ids = [c["chunk_id"] for c in candidates]
        gt_source_path = item["source_path"]

        reranked = reranker.rerank(rewritten.rewritten_query, candidates, top_k=RERANK_TOP_K)
        post_rerank_ids = [c["chunk_id"] for c in reranked]

        results.append(
            {
                "question": question,
                "ground_truth_chunk_id": gt_chunk_id,
                "category": item["category"],
                "pre_rerank_rank": rank_of(gt_chunk_id, pre_rerank_ids),
                "post_rerank_rank": rank_of(gt_chunk_id, post_rerank_ids),
                "pre_rerank_source_rank": source_rank_of(gt_source_path, candidates),
                "post_rerank_source_rank": source_rank_of(gt_source_path, reranked),
            }
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return results


def print_report(results: list[dict]):
    pre_ranks = [r["pre_rerank_rank"] for r in results]
    post_ranks = [r["post_rerank_rank"] for r in results]

    print(f"\n{'Metric':<15} {'Pre-rerank':>12} {'Post-rerank':>12}")
    print("-" * 41)
    for k in K_VALUES:
        print(f"{'Hit Rate@' + str(k):<15} {hit_rate_at_k(pre_ranks, k):>12.3f} {hit_rate_at_k(post_ranks, k):>12.3f}")
    print(f"{'MRR':<15} {mrr(pre_ranks):>12.3f} {mrr(post_ranks):>12.3f}")

    print("\n--- By category (post-rerank Hit Rate@5) ---")
    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["post_rerank_rank"])
    for cat, ranks in by_cat.items():
        print(f"  {cat:<12} n={len(ranks):<4} HitRate@5={hit_rate_at_k(ranks, 5):.3f}")

    misses = [r for r in results if r["post_rerank_rank"] is None]

    print("\n--- Document-level (source_path match, for cross-strategy comparison) ---")
    pre_source_ranks = [r["pre_rerank_source_rank"] for r in results]
    post_source_ranks = [r["post_rerank_source_rank"] for r in results]
    print(f"{'Metric':<15} {'Pre-rerank':>12} {'Post-rerank':>12}")
    print("-" * 41)
    for k in K_VALUES:
        print(f"{'Hit Rate@' + str(k):<15} {hit_rate_at_k(pre_source_ranks, k):>12.3f} {hit_rate_at_k(post_source_ranks, k):>12.3f}")
    print(f"{'MRR':<15} {mrr(pre_source_ranks):>12.3f} {mrr(post_source_ranks):>12.3f}")
    
    if misses:
        print(f"\n{len(misses)} question(s) with NO hit even in top-{RERANK_TOP_K} after rerank:")
        for m in misses[:5]:
            print(f"  - {m['question']}  (expected: {m['ground_truth_chunk_id']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=str, default="data/processed/chunks_recursive.jsonl")
    parser.add_argument("--collection", type=str, default="fastapi_docs_recursive")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate first N questions (for a quick test)")
    args = parser.parse_args()

    results = evaluate(PROJECT_ROOT / args.chunks, args.collection, limit=args.limit)
    print_report(results)