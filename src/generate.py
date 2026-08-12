"""
Step 7: Generate
--------------------
Takes the reranked top-k chunks and generates a final answer, with inline citations
([1], [2], ...) pointing back to the specific chunks used. This makes hallucinations
easier to spot (an unsupported claim won't have a citation, or will cite the wrong
source) and lets the user verify the answer against the actual documentation.

Uses Pydantic structured output: the LLM returns the answer text plus which source
numbers it actually used, so we only display sources that were genuinely relied on.
"""

from pathlib import Path
from typing import List

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a helpful assistant answering questions about FastAPI (a Python \
web framework) using ONLY the provided documentation excerpts as context.

RULES:
1. Answer using ONLY information present in the provided sources. Do not use outside \
knowledge, even if you know the answer from general FastAPI knowledge — if it's not in \
the sources, don't state it as fact.
2. Cite sources inline using [N] notation (e.g. "You can use Optional[str] [2]") right \
after each claim, where N is the source number.
3. If the sources don't contain enough information to answer the question, say so \
explicitly rather than guessing.
4. Include relevant code examples from the sources when they help answer the question.
5. In `sources_used`, list only the source numbers you actually cited in the answer — \
not every source you were given, only the ones the answer relies on."""


class GeneratedAnswer(BaseModel):
    answer: str = Field(description="The answer to the user's question, with inline [N] citations")
    sources_used: List[int] = Field(description="Source numbers actually cited in the answer")


def get_generator():
    return ChatOpenAI(model=MODEL_NAME, temperature=0).with_structured_output(GeneratedAnswer)


def format_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[Source {i}] (from: {c['title']})\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def generate_answer(generator, question: str, chunks: list[dict]) -> tuple[GeneratedAnswer, list[dict]]:
    context = format_context(chunks)
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", f"Context:\n\n{context}\n\n---\n\nQuestion: {question}"),
    ]
    result = generator.invoke(messages)

    cited_chunks = [chunks[i - 1] for i in result.sources_used if 1 <= i <= len(chunks)]
    return result, cited_chunks


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from retrieval import HybridRetriever
    from rerank import Reranker
    from query_rewrite import get_rewriter, rewrite_query

    PROJECT_ROOT = Path(__file__).parent.parent

    retriever = HybridRetriever(
        chunks_path=PROJECT_ROOT / "data" / "processed" / "chunks_recursive.jsonl",
        collection_name="fastapi_docs_recursive",
    )
    reranker = Reranker()
    rewriter = get_rewriter()
    generator = get_generator()

    question = "how do i make a field optional in my request body"

    rewritten = rewrite_query(rewriter, question)
    all_queries = [rewritten.rewritten_query] + rewritten.sub_queries
    candidates = retriever.retrieve(all_queries, k_per_query=10, final_k=15)
    top_chunks = reranker.rerank(rewritten.rewritten_query, candidates, top_k=5)

    result, cited_chunks = generate_answer(generator, question, top_chunks)

    print(f"Question: {question}\n")
    print(f"Answer:\n{result.answer}\n")
    print("--- Cited sources ---")
    for c in cited_chunks:
        print(f"  - {c['title']} ({c['chunk_id']})")