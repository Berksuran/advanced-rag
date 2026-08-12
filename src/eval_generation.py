"""
Step 9b: Generation Evaluation (custom LLM-as-judge metrics)
-------------------------------------------------------------------
Instead of depending on the RAGAS package (whose dependency chain conflicts with
the rest of this project's stack), we implement RAGAS-style metrics ourselves using
the same LangChain + Pydantic structured-output pattern used throughout this project.
This keeps the environment stable and makes the scoring logic fully transparent.

Metrics (each computed via a separate LLM judge call, gpt-4o-mini, temperature=0):
  - Faithfulness: decomposes the answer into atomic claims, checks each against the
    retrieved contexts. Score = supported_claims / total_claims.
  - Answer Relevancy: does the answer actually address the question? Score 0-1.
  - Context Precision: of the retrieved contexts, how many were actually useful for
    answering the question? Score = relevant_contexts / total_contexts.
  - Context Recall: how much of the reference (ground-truth chunk) content is covered
    by the retrieved contexts? Score 0-1.

Output: eval/generation_eval_results.jsonl (per-question scores)
        printed summary (mean per metric)
"""

import json
import random
import argparse
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from tqdm import tqdm

from retrieval import HybridRetriever
from rerank import Reranker
from query_rewrite import get_rewriter, rewrite_query
from generate import get_generator, generate_answer

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent
GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_testset.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "eval" / "generation_eval_results.jsonl"

JUDGE_MODEL = "gpt-4o-mini"


class ClaimCheck(BaseModel):
    claim: str = Field(description="An atomic factual claim extracted from the answer")
    supported: bool = Field(description="Whether this claim is directly supported by the given contexts")


class FaithfulnessResult(BaseModel):
    claims: List[ClaimCheck] = Field(description="All atomic claims in the answer, each checked against the contexts")


class RelevancyResult(BaseModel):
    score: float = Field(description="0.0 to 1.0: how well the answer addresses the question asked")
    reasoning: str = Field(description="Brief justification for the score")


class ContextRelevance(BaseModel):
    context_index: int = Field(description="Index of the context (1-based, matching the order given)")
    relevant: bool = Field(description="Whether this context was actually useful for answering the question")


class ContextPrecisionResult(BaseModel):
    relevances: List[ContextRelevance]


class ContextRecallResult(BaseModel):
    score: float = Field(description="0.0 to 1.0: fraction of the reference content that is covered by the retrieved contexts")
    reasoning: str = Field(description="Brief justification for the score")


def judge_faithfulness(llm, question: str, answer: str, contexts: List[str]) -> float:
    context_block = "\n\n---\n\n".join(contexts)
    prompt = (
        f"Question: {question}\n\nAnswer to evaluate:\n{answer}\n\nContexts:\n{context_block}\n\n"
        "Break the answer down into atomic factual claims, then mark each claim as "
        "supported=true only if it is directly backed by the contexts above (not by "
        "general knowledge)."
    )
    result = llm.with_structured_output(FaithfulnessResult).invoke(prompt)
    if not result.claims:
        return 1.0
    return sum(1 for c in result.claims if c.supported) / len(result.claims)


def judge_answer_relevancy(llm, question: str, answer: str) -> float:
    prompt = (
        f"Question: {question}\n\nAnswer:\n{answer}\n\n"
        "Score how directly and completely this answer addresses the question, from "
        "0.0 (irrelevant/off-topic) to 1.0 (fully addresses it)."
    )
    result = llm.with_structured_output(RelevancyResult).invoke(prompt)
    return result.score


def judge_context_precision(llm, question: str, contexts: List[str]) -> float:
    numbered = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    prompt = (
        f"Question: {question}\n\nRetrieved contexts:\n{numbered}\n\n"
        "For EACH numbered context, decide whether it was actually relevant/useful for "
        "answering the question. Return one entry per context, in order."
    )
    result = llm.with_structured_output(ContextPrecisionResult).invoke(prompt)
    if not result.relevances:
        return 0.0
    return sum(1 for r in result.relevances if r.relevant) / len(result.relevances)


def judge_context_recall(llm, reference: str, contexts: List[str]) -> float:
    context_block = "\n\n---\n\n".join(contexts)
    prompt = (
        f"Reference (ground-truth) content:\n{reference}\n\nRetrieved contexts:\n{context_block}\n\n"
        "Score how much of the key information in the reference content is also present "
        "somewhere in the retrieved contexts, from 0.0 (none of it) to 1.0 (all of it)."
    )
    result = llm.with_structured_output(ContextRecallResult).invoke(prompt)
    return result.score


def run(chunks_path: Path, collection_name: str, n: int, seed: int = 42):
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = [json.loads(line) for line in f]
    random.seed(seed)
    sampled = random.sample(golden, min(n, len(golden)))

    retriever = HybridRetriever(chunks_path=chunks_path, collection_name=collection_name)
    reranker = Reranker()
    rewriter = get_rewriter()
    generator = get_generator()
    judge_llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0)

    results = []
    skipped = []
    for item in tqdm(sampled, desc="Generation evaluation"):
        question = item["question"]
        try:
            rewritten = rewrite_query(rewriter, question)
            all_queries = [rewritten.rewritten_query] + rewritten.sub_queries
            candidates = retriever.retrieve(all_queries, k_per_query=10, final_k=20)
            top_chunks = reranker.rerank(rewritten.rewritten_query, candidates, top_k=5)
            contexts = [c["text"] for c in top_chunks]

            answer_result, _ = generate_answer(generator, question, top_chunks)
            answer = answer_result.answer

            faithfulness = judge_faithfulness(judge_llm, question, answer, contexts)
            relevancy = judge_answer_relevancy(judge_llm, question, answer)
            precision = judge_context_precision(judge_llm, question, contexts)
            recall = judge_context_recall(judge_llm, item["ground_truth_text"], contexts)

            results.append(
                {
                    "question": question,
                    "category": item["category"],
                    "answer": answer,
                    "faithfulness": faithfulness,
                    "answer_relevancy": relevancy,
                    "context_precision": precision,
                    "context_recall": recall,
                }
            )
        except Exception as e:
            print(f"\nSKIPPED (error): {question[:80]}... -> {type(e).__name__}: {e}")
            skipped.append({"question": question, "error": str(e)})

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


    if skipped:
        print(f"\n{len(skipped)} question(s) skipped due to errors.")

    return results
    


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=str, default="data/processed/chunks_recursive.jsonl")
    parser.add_argument("--collection", type=str, default="fastapi_docs_recursive")
    parser.add_argument("--n", type=int, default=30, help="Number of golden questions to sample")
    args = parser.parse_args()

    results = run(PROJECT_ROOT / args.chunks, args.collection, n=args.n)

    print(f"\nEvaluated {len(results)} samples. Full results: {OUTPUT_PATH}\n")
    print("--- Mean scores ---")
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        avg = sum(r[metric] for r in results) / len(results)
        print(f"  {metric:<20} {avg:.3f}")