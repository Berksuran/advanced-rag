"""
Step 2b: LLM-based Semantic Chunking
----------------------------------------
Unlike recursive chunking, we don't split the document at a fixed character limit;
instead we ask an LLM to split it into semantically coherent units.

Uses Pydantic + LangChain's with_structured_output() method:
- The LLM's output is guaranteed to match the DocumentChunks schema (no JSON parse risk)
- A short "topic" label is also generated per chunk (metadata enrichment)

IMPORTANT: the LLM is instructed to take chunk content VERBATIM from the original text,
not to paraphrase. To verify this, fidelity_check() computes an overlap score per
document and logs it.

Output: data/processed/chunks_llm.jsonl
"""

import json
import argparse
import difflib
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"
OUTPUT_PATH = PROCESSED_DIR / "chunks_llm.jsonl"
FIDELITY_LOG_PATH = PROCESSED_DIR / "chunking_llm_fidelity.json"

MODEL_NAME = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a technical documentation chunking expert. Your task is to split \
the given markdown document into semantically coherent, self-contained chunks for a \
Retrieval-Augmented Generation (RAG) system.

RULES:
1. Each chunk must be meaningful on its own (it must contain enough context to be useful \
for a question-answering system).
2. Take chunk content VERBATIM from the original text. Do NOT paraphrase, do NOT rewrite \
wording, do NOT summarize. Copy the text exactly as it appears.
3. NEVER split a code block ("```" fenced) in half. Keep a code block together with the \
text that explains it in the same chunk whenever possible.
4. Chunks should typically be around 100-400 words, but semantic coherence matters more \
than size; a chunk can be longer or shorter if needed.
5. Cover the ENTIRE document — do not skip any content.
6. Do not add unnecessary overlap between chunks (unlike recursive chunking, each chunk \
should be a clearly bounded, independent semantic unit).
7. For each chunk, write a short 2-6 word "topic" label summarizing what it covers."""


class SemanticChunk(BaseModel):
    topic: str = Field(description="Short 2-6 word label summarizing what this chunk covers")
    content: str = Field(description="The chunk's full text, taken VERBATIM from the original document (no paraphrasing)")


class DocumentChunks(BaseModel):
    chunks: List[SemanticChunk] = Field(description="The document split into semantic chunks")


def get_llm():
    return ChatOpenAI(model=MODEL_NAME, temperature=0).with_structured_output(DocumentChunks)


def chunk_document_with_llm(llm, text: str) -> DocumentChunks:
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", f"Split the following document into chunks:\n\n{text}"),
    ]
    return llm.invoke(messages)


def fidelity_score(original: str, chunks: List[SemanticChunk]) -> float:
    """Measures how closely the LLM-generated chunks overlap with the original text.
    Whitespace is normalized and compared with SequenceMatcher.
    Close to 1.0 = verbatim copy; a low value means the LLM paraphrased or
    fabricated content."""
    normalize = lambda s: " ".join(s.split())
    combined_chunks = normalize(" ".join(c.content for c in chunks))
    normalized_original = normalize(original)
    return difflib.SequenceMatcher(None, normalized_original, combined_chunks).ratio()


def run(limit: int | None = None):
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    if limit:
        manifest = manifest[:limit]

    llm = get_llm()
    all_chunks = []
    fidelity_log = []

    for doc in tqdm(manifest, desc="LLM chunking"):
        file_path = PROCESSED_DIR / doc["source_path"]
        text = file_path.read_text(encoding="utf-8")

        try:
            result = chunk_document_with_llm(llm, text)
        except Exception as e:
            print(f"ERROR ({doc['source_path']}): {e}")
            continue

        score = fidelity_score(text, result.chunks)
        fidelity_log.append({"source_path": doc["source_path"], "fidelity_score": round(score, 3)})

        for i, c in enumerate(result.chunks):
            all_chunks.append(
                {
                    "chunk_id": f"{doc['source_path']}::{i}",
                    "source_path": doc["source_path"],
                    "category": doc["category"],
                    "title": doc["title"],
                    "topic": c.topic,
                    "text": c.content,
                    "char_count": len(c.content),
                    "method": "llm",
                }
            )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    with open(FIDELITY_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(fidelity_log, f, ensure_ascii=False, indent=2)

    return all_chunks, fidelity_log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N documents (for testing)")
    args = parser.parse_args()

    chunks, fidelity_log = run(limit=args.limit)

    sizes = [c["char_count"] for c in chunks]
    avg_fidelity = sum(f["fidelity_score"] for f in fidelity_log) / len(fidelity_log)

    print(f"\nGenerated {len(chunks)} chunks ({len(fidelity_log)} documents processed).")
    print(f"Average size: {sum(sizes)//len(sizes)} characters")
    print(f"Min: {min(sizes)}, Max: {max(sizes)}")
    print(f"Average fidelity score: {avg_fidelity:.3f}  (1.0 = verbatim overlap)")

    low_fidelity = [f for f in fidelity_log if f["fidelity_score"] < 0.85]
    if low_fidelity:
        print(f"\nWARNING: {len(low_fidelity)} document(s) with fidelity < 0.85 (LLM may have paraphrased):")
        for f in low_fidelity[:5]:
            print(f"  {f['source_path']}: {f['fidelity_score']}")