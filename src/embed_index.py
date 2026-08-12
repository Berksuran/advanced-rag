"""
Step 3: Embedding + ChromaDB Indexing
-----------------------------------------
Reads the chunks produced by the chunking step (JSONL) and indexes them into a
persistent ChromaDB collection using OpenAI embeddings.

The collection name encodes the chunking method used (e.g. "fastapi_docs_recursive"),
so later on we can index the LLM-based chunks into a separate collection
("fastapi_docs_llm") and compare retrieval quality between the two without
overwriting each other.

Usage:
    python src/embed_index.py --chunks data/processed/chunks_recursive.jsonl --collection fastapi_docs_recursive
"""

import json
import argparse
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100


def load_chunks(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def chunks_to_documents(chunks: list[dict]) -> list[Document]:
    docs = []
    for c in chunks:
        # Chroma metadata values must be str/int/float/bool, so we only keep
        # simple fields here.
        metadata = {
            "chunk_id": c["chunk_id"],
            "source_path": c["source_path"],
            "category": c["category"],
            "title": c["title"],
            "method": c.get("method", "unknown"),
        }
        if "header_path" in c:
            metadata["header_path"] = c["header_path"]
        if "topic" in c:
            metadata["topic"] = c["topic"]
        docs.append(Document(page_content=c["text"], metadata=metadata))
    return docs


def build_index(chunks_path: Path, collection_name: str):
    chunks = load_chunks(chunks_path)
    documents = chunks_to_documents(chunks)

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    # Clear any pre-existing data in this collection so re-runs don't duplicate entries
    existing_ids = vectorstore.get()["ids"]
    if existing_ids:
        vectorstore.delete(ids=existing_ids)

    for i in tqdm(range(0, len(documents), BATCH_SIZE), desc=f"Indexing into '{collection_name}'"):
        batch = documents[i : i + BATCH_SIZE]
        ids = [d.metadata["chunk_id"] for d in batch]
        vectorstore.add_documents(batch, ids=ids)

    return vectorstore, len(documents)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=str, default="data/processed/chunks_recursive.jsonl")
    parser.add_argument("--collection", type=str, default="fastapi_docs_recursive")
    args = parser.parse_args()

    chunks_path = PROJECT_ROOT / args.chunks
    vectorstore, n = build_index(chunks_path, args.collection)
    print(f"\nIndexed {n} chunks into ChromaDB collection '{args.collection}'.")
    print(f"Persisted at: {CHROMA_DIR}")

    # Quick sanity check: run a sample similarity search
    print("\n--- Sanity check: sample query ---")
    results = vectorstore.similarity_search("How do I add a path parameter with type validation?", k=3)
    for r in results:
        print(f"[{r.metadata['category']}] {r.metadata['title']} ({r.metadata['chunk_id']})")
        print(r.page_content[:150].replace("\n", " ") + "...")
        print()