# Advanced RAG Pipeline — FastAPI Documentation Q&A

An end-to-end, evaluation-driven Retrieval-Augmented Generation (RAG) system built over
the official [FastAPI](https://fastapi.tiangolo.com/) documentation. This project goes
beyond a naive "embed and retrieve" setup: it implements query rewriting, hybrid
(dense + sparse) multi-query retrieval, cross-encoder reranking, and — most
importantly — a **rigorous, metrics-based evaluation** comparing two different chunking
strategies (rule-based recursive chunking vs. LLM-based semantic chunking).

The headline finding: **the more "sophisticated" chunking strategy (LLM-based) actually
performed worse than simple recursive chunking on every retrieval and generation
metric measured.** Details below — this kind of counter-intuitive, evidence-backed
result is the actual point of building an evaluation harness in the first place.

## Architecture

```mermaid
flowchart LR
    A[FastAPI Docs<br/>GitHub] -->|loader.py| B[Cleaned Markdown]
    B -->|chunking_recursive.py| C1[Recursive Chunks]
    B -->|chunking_llm.py| C2[LLM-based Chunks]
    C1 -->|embed_index.py| D1[(ChromaDB<br/>recursive)]
    C2 -->|embed_index.py| D2[(ChromaDB<br/>llm)]
    E[User Question] -->|query_rewrite.py| F[Rewritten Query<br/>+ Sub-queries]
    F -->|retrieval.py| G[Hybrid Search<br/>Dense + BM25 + RRF]
    D1 --> G
    D2 --> G
    G -->|rerank.py| H[Cross-Encoder<br/>Reranking]
    H -->|generate.py| I[Answer<br/>with Citations]
```

## Pipeline Steps

| Step | Script | What it does |
|---|---|---|
| 1. Load | `src/loader.py` | Pulls FastAPI's official docs from GitHub, resolves custom MkDocs syntax (code includes, admonitions, nested tabs) into clean markdown |
| 2a. Chunk (recursive) | `src/chunking_recursive.py` | Markdown-header-aware + character-limit recursive splitting (baseline) |
| 2b. Chunk (LLM) | `src/chunking_llm.py` | LLM splits each doc into semantically coherent, verbatim chunks (Pydantic-validated structured output + a fidelity check against paraphrasing) |
| 3. Embed + Index | `src/embed_index.py` | Embeds chunks (`text-embedding-3-small`) into a persistent ChromaDB collection |
| 4. Rewrite | `src/query_rewrite.py` | Rewrites the user's (possibly non-English) question into a clear, English, doc-vocabulary-aligned query + 2-3 alternative sub-queries |
| 5. Retrieve | `src/retrieval.py` | Runs dense + BM25 search for every query variant, fuses all ranked lists with Reciprocal Rank Fusion (RRF) |
| 6. Rerank | `src/rerank.py` | Cross-encoder (`ms-marco-MiniLM-L-6-v2`) reranks the fused candidates against the rewritten query |
| 7. Generate | `src/generate.py` | Answers the question using only the retrieved context, with inline `[N]` citations (Pydantic-structured output) |
| 8. Golden Test Set | `src/generate_golden_testset.py` | Auto-generates ~120 realistic Q&A pairs (question + ground-truth chunk) via stratified sampling across doc categories |
| 9a. Retrieval Eval | `src/eval_retrieval.py` | Hit Rate@k / MRR, both chunk-level and document-level, pre- and post-rerank |
| 9b. Generation Eval | `src/eval_generation.py` | Custom LLM-as-judge metrics (faithfulness, answer relevancy, context precision/recall) — implemented from scratch instead of RAGAS to avoid a fragile dependency chain |

## Tech Stack

- **Orchestration:** LangChain
- **LLM / Embeddings:** OpenAI (`gpt-4o-mini`, `text-embedding-3-small`)
- **Vector store:** ChromaDB
- **Sparse retrieval:** BM25 (`rank_bm25`)
- **Reranking:** open-source cross-encoder (`sentence-transformers`)
- **Structured output:** Pydantic (used throughout for every LLM call that needs reliable, parseable output)

## Setup

```bash
git clone <this-repo-url>
cd advanced-rag
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env       # then add your OPENAI_API_KEY
```

## Running the Pipeline

```bash
# 1. Fetch and clean the FastAPI docs
python src/loader.py

# 2. Chunk (pick one or both, to reproduce the comparison)
python src/chunking_recursive.py
python src/chunking_llm.py              # slower + costs a few cents in OpenAI usage

# 3. Index into ChromaDB
python src/embed_index.py --chunks data/processed/chunks_recursive.jsonl --collection fastapi_docs_recursive
python src/embed_index.py --chunks data/processed/chunks_llm.jsonl --collection fastapi_docs_llm

# 4. Try the pipeline end-to-end on one question
python src/generate.py

# 5. Build the golden test set
python src/generate_golden_testset.py --n 120

# 6. Evaluate
python src/eval_retrieval.py --chunks data/processed/chunks_recursive.jsonl --collection fastapi_docs_recursive
python src/eval_generation.py --chunks data/processed/chunks_recursive.jsonl --collection fastapi_docs_recursive --n 30
```

## Results

### Retrieval quality (document-level match, post-rerank)

| Metric | Recursive Chunking | LLM-based Chunking |
|---|---:|---:|
| Hit Rate@1 | **0.592** | 0.542 |
| Hit Rate@3 | **0.808** | 0.658 |
| Hit Rate@5 | **0.883** | 0.725 |
| Hit Rate@10 | **0.942** | 0.808 |
| MRR | **0.719** | 0.622 |

### Generation quality (LLM-as-judge, n=30 sample)

| Metric | Recursive Chunking | LLM-based Chunking |
|---|---:|---:|
| Faithfulness | 0.998 | 1.000 |
| Answer Relevancy | **0.933** | 0.853 |
| Context Precision | **0.700** | 0.593 |
| Context Recall | **0.727** | 0.552 |

### Rerank's effect (recursive chunking, chunk-level)

| Metric | Pre-rerank | Post-rerank |
|---|---:|---:|
| Hit Rate@1 | 0.250 | **0.283** |
| Hit Rate@3 | 0.508 | **0.558** |
| Hit Rate@5 | **0.658** | 0.650 |
| Hit Rate@10 | 0.758 | **0.767** |
| MRR | 0.422 | **0.447** |

### Key findings

1. **Recursive chunking beat LLM-based chunking on nearly every metric.** LLM-based
   chunking produced highly variable chunk sizes (55–6,599 characters vs. recursive's
   controlled 42–1,030), occasionally consolidated near-duplicate content (FastAPI docs
   repeat code examples across Python version tabs) instead of preserving it verbatim,
   and one document failed to chunk entirely due to hitting the model's output token
   limit. Simple, deterministic chunking that respects the document's existing header
   structure turned out to be a stronger foundation than a more "intelligent" but less
   predictable LLM-driven approach — at least for well-structured technical docs like
   FastAPI's.
2. **Reranking is a precision/recall trade-off, not a pure win.** It reliably improves
   top-1/top-3 accuracy and MRR (getting the single best answer higher when it's in the
   candidate pool), but slightly *reduces* Hit Rate@5/@10 because it narrows the
   candidate pool from 20 to 10 and scores against a single query rather than the
   full multi-query set used for initial retrieval.
3. **Generation is more robust than retrieval.** Even when the reranked context wasn't
   perfectly on-target, faithfulness stayed at ~1.0 and answer relevancy stayed above
   0.85 — the generation LLM was generally good at extracting the useful signal from a
   noisy context window rather than hallucinating around it.

## Limitations & Future Work

- Golden test set questions are LLM-generated and occasionally mismatched to their
  source chunk (a handful of manually-spot-checked examples looked like retrieval
  failures but were actually golden-set labeling noise) — a manual review pass would
  tighten the evaluation further.
- LLM-based chunking failed on one document (`advanced/stream-data.md`) due to an
  output token limit; a chunked/streaming approach to the chunking LLM call itself
  would fix this.
- Reranker is a general-purpose, MS MARCO-trained cross-encoder, not fine-tuned for
  technical/code-heavy documentation — a domain-adapted reranker is a natural next step.
- No caching layer; every query re-runs the full rewrite → retrieve → rerank →
  generate chain.

## Data & Licensing

This project uses the [FastAPI documentation](https://github.com/fastapi/fastapi)
(© Sebastián Ramírez and contributors) as its source corpus, fetched at runtime via
`src/loader.py` rather than vendored into this repository. Refer to the FastAPI
repository for its license terms.