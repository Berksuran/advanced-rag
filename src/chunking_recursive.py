"""
Step 2a: Recursive Chunking (classic strategy, baseline)
-----------------------------------------------------------
Runs in two stages:
1. MarkdownHeaderTextSplitter: splits the document according to its heading hierarchy
   (#, ##, ###), attaching which heading each piece falls under as metadata.
2. RecursiveCharacterTextSplitter (markdown-aware separators): splits each heading
   section down to chunk_size, trying (but not guaranteeing) to avoid cutting through
   the middle of code blocks/paragraphs.

Output: data/processed/chunks_recursive.jsonl
Each line: {chunk_id, source_path, category, title, header_path, text, char_count}
"""

import json
from pathlib import Path

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
    Language,
)

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"
OUTPUT_PATH = PROCESSED_DIR / "chunks_recursive.jsonl"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


def chunk_document(text: str, source_path: str, category: str, title: str) -> list[dict]:
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON, strip_headers=False
    )
    header_sections = header_splitter.split_text(text)

    char_splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.MARKDOWN,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = []
    for section in header_sections:
        header_path = " > ".join(
            v for k, v in section.metadata.items() if k in ("h1", "h2", "h3")
        )
        sub_chunks = char_splitter.split_text(section.page_content)
        for sub in sub_chunks:
            chunks.append(
                {
                    "source_path": source_path,
                    "category": category,
                    "title": title,
                    "header_path": header_path or title,
                    "text": sub,
                    "char_count": len(sub),
                    "method": "recursive",
                }
            )
    return chunks


def merge_tiny_chunks(chunks: list[dict], min_chars: int = 40) -> list[dict]:
    """Merges very small fragments (usually leftovers from a code block being cut
    in half) into the following chunk. This mitigates a known weakness of recursive
    chunking (its tendency to split code blocks) without fully eliminating it —
    that remaining gap is deliberately left in place for comparison against
    LLM-based chunking later.
    """
    merged = []
    buffer = None
    for c in chunks:
        if buffer is not None and buffer["source_path"] == c["source_path"]:
            buffer["text"] = buffer["text"].rstrip("\n") + "\n" + c["text"].lstrip("\n")
            buffer["char_count"] = len(buffer["text"])
            if buffer["char_count"] >= min_chars:
                merged.append(buffer)
                buffer = None
            continue
        if buffer is not None:
            merged.append(buffer)
            buffer = None
        if c["char_count"] < min_chars:
            buffer = c
        else:
            merged.append(c)
    if buffer is not None:
        merged.append(buffer)
    return merged


def run():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    all_chunks = []
    for doc in manifest:
        file_path = PROCESSED_DIR / doc["source_path"]
        text = file_path.read_text(encoding="utf-8")
        doc_chunks = chunk_document(text, doc["source_path"], doc["category"], doc["title"])
        doc_chunks = merge_tiny_chunks(doc_chunks)
        for i, c in enumerate(doc_chunks):
            c["chunk_id"] = f"{doc['source_path']}::{i}"
        all_chunks.extend(doc_chunks)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    return all_chunks


if __name__ == "__main__":
    chunks = run()
    sizes = [c["char_count"] for c in chunks]
    print(f"Generated {len(chunks)} chunks.")
    print(f"Average size: {sum(sizes)//len(sizes)} characters")
    print(f"Min: {min(sizes)}, Max: {max(sizes)}")
    print(f"Output: {OUTPUT_PATH}")