"""
Step 4: Query Rewrite
-------------------------
Takes the user's raw query and produces:
1. A rewritten query: clearer, more specific, enriched with likely technical terms
   that would appear in the documentation (helps when the user's phrasing is vague
   or uses different vocabulary than the docs).
2. Sub-queries: 2-3 alternative phrasings/angles of the same question, used for
   multi-query retrieval in the next step — each variant may surface different
   relevant chunks that a single embedding would miss.

Uses Pydantic + LangChain's with_structured_output(), same pattern as the chunking step.
"""

from typing import List

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a query optimization assistant for a RAG system that answers \
questions about FastAPI (a Python web framework) using its official documentation. \
The documentation corpus is entirely in English.

Given a user's question (which may be in any language), produce:
1. A rewritten version of the question: clearer, more specific, and enriched with \
technical terms likely to appear in the documentation (e.g. class names, decorators, \
parameter names) — but keep the original intent intact. Do not answer the question, \
only rewrite it.
2. 2-3 alternative sub-queries that approach the same underlying question from different \
angles or vocabulary (e.g. one might focus on a specific FastAPI feature name, another \
on the general concept, another on a likely code pattern). These will be used for \
multi-query retrieval, so they should be meaningfully different from each other, not \
minor rewordings.

CRITICAL: Always write the rewritten query AND all sub-queries in English, regardless of \
what language the user's original question was in. The documentation being searched is \
English-only, so an English query is required for effective retrieval, even if the user \
asked in another language.

If the user's question is already clear and well-specified, keep the rewrite close to \
the original — don't over-complicate it."""


class RewrittenQuery(BaseModel):
    rewritten_query: str = Field(description="Clearer, more specific version of the user's question")
    sub_queries: List[str] = Field(
        description="2-3 alternative phrasings of the question from different angles, for multi-query retrieval"
    )


def get_rewriter():
    return ChatOpenAI(model=MODEL_NAME, temperature=0).with_structured_output(RewrittenQuery)


def rewrite_query(rewriter, question: str) -> RewrittenQuery:
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", question),
    ]
    return rewriter.invoke(messages)


if __name__ == "__main__":
    rewriter = get_rewriter()

    test_questions = [
        "how do i make a field optional in my request body",
        "background tasks nasıl çalışıyor",  # will test non-English input too
        "what's the difference between path and query params",
    ]

    for q in test_questions:
        result = rewrite_query(rewriter, q)
        print(f"Original:  {q}")
        print(f"Rewritten: {result.rewritten_query}")
        print("Sub-queries:")
        for sq in result.sub_queries:
            print(f"  - {sq}")
        print()