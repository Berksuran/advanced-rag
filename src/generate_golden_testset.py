"""
Step 8: Golden Test Set Generation
---------------------------------------
Samples a stratified subset of chunks (proportional across categories) and asks an
LLM to generate a realistic user question that each sampled chunk answers. Since we
know exactly which chunk each question came from, this gives us ground-truth labels
for evaluating retrieval quality (hit rate, MRR, recall@k) in the next step, and can
also feed into RAGAS-style generation metrics (faithfulness, answer relevancy).

Output: eval/golden_testset.jsonl
Each line: {question, ground_truth_chunk_id, ground_truth_text, source_path, category}
"""

import json
import random
import argparse
from pathlib import Path
from collections import defaultdict

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks_recursive.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "eval" / "golden_testset.jsonl"

MODEL_NAME = "gpt-4o-mini"
MIN_CHUNK_CHARS = 200  # skip chunks too short to generate a meaningful question from

SYSTEM_PROMPT = """You are generating evaluation data for a RAG system that answers \
questions about FastAPI documentation.

Given a documentation excerpt, write ONE realistic question that a developer using \
FastAPI might ask, such that this excerpt contains the answer. The question should:
- Be phrased naturally, the way a real developer would ask it (not "what does this \
section say about X").
- Be answerable using ONLY the given excerpt (don't require outside knowledge).
- Not directly quote unique phrases from the excerpt — paraphrase the underlying need, \
so retrieval isn't trivially solved by exact keyword matching alone.
- Be specific enough that this excerpt is clearly the best answer, not just tangentially \
related."""


class GeneratedQuestion(BaseModel):
    question: str = Field(description="A realistic developer question answered by this excerpt")


def get_question_generator():
    return ChatOpenAI(model=MODEL_NAME, temperature=0.3).with_structured_output(GeneratedQuestion)


def stratified_sample(chunks: list[dict], n: int, seed: int = 42) -> list[dict]:
    """Samples n chunks, proportionally across categories, filtering out very short ones."""
    random.seed(seed)
    eligible = [c for c in chunks if c["char_count"] >= MIN_CHUNK_CHARS]

    by_category = defaultdict(list)
    for c in eligible:
        by_category[c["category"]].append(c)

    total_eligible = len(eligible)
    sample = []
    for category, items in by_category.items():
        proportion = len(items) / total_eligible
        n_for_category = max(1, round(n * proportion))
        sample.extend(random.sample(items, min(n_for_category, len(items))))

    random.shuffle(sample)
    return sample[:n]


def run(n: int):
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    sampled = stratified_sample(chunks, n=n)
    generator = get_question_generator()

    testset = []
    for chunk in tqdm(sampled, desc="Generating golden questions"):
        try:
            result = generator.invoke(
                [
                    ("system", SYSTEM_PROMPT),
                    ("human", f"Documentation excerpt:\n\n{chunk['text']}"),
                ]
            )
        except Exception as e:
            print(f"ERROR ({chunk['chunk_id']}): {e}")
            continue

        testset.append(
            {
                "question": result.question,
                "ground_truth_chunk_id": chunk["chunk_id"],
                "ground_truth_text": chunk["text"],
                "source_path": chunk["source_path"],
                "category": chunk["category"],
            }
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for item in testset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return testset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=120, help="Number of golden questions to generate")
    args = parser.parse_args()

    testset = run(n=args.n)

    print(f"\nGenerated {len(testset)} golden Q&A pairs.")
    print(f"Output: {OUTPUT_PATH}")

    by_cat = defaultdict(int)
    for item in testset:
        by_cat[item["category"]] += 1
    for cat, count in by_cat.items():
        print(f"  {cat}: {count}")

    print("\n--- Sample questions ---")
    for item in testset[:5]:
        print(f"  Q: {item['question']}")
        print(f"     -> {item['ground_truth_chunk_id']}")