# AI Customer Support Assistant (Routed Hybrid RAG + Cross-Encoder Reranking)

An end-to-end Retrieval-Augmented Generation (RAG) customer support assistant built with **LangChain (LCEL)**, **Groq**, **Hugging Face local embeddings**, **ChromaDB**, **BM25 hybrid search**, **Cross-Encoder reranking**, and **Streamlit**.

## Architecture

1. **Ingestion (`ingest.py`)**
   - Loads structured product catalogs row-by-row via `CSVLoader` (keeping each SKU + price intact) and policy handbooks via `PyPDFLoader` + `RecursiveCharacterTextSplitter` with page-number metadata.
   - Embeds chunks locally using `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, normalized) and stores them in ChromaDB.
2. **Stage 1 — Query Rewriting & Routing (`assistant.py`)**
   - Uses Groq structured JSON output (`QueryPlan`) in a single call to resolve multi-turn pronouns from sliding-window chat history and classify each query into `product`, `policy`, or `both`.
   - Strips SKU tokens from pure `policy` queries to avoid penalizing policy passages during cross-encoder scoring.
3. **Stage 2 — Routed Hybrid Retrieval + Reranking**
   - Runs metadata-filtered dense search (ChromaDB) and sparse keyword search (`BM25Retriever` with a hyphen-preserving SKU tokenizer) in parallel, merging candidates via **Reciprocal Rank Fusion (RRF)**.
   - Re-scores candidates jointly with `cross-encoder/ms-marco-MiniLM-L-6-v2` and drops filler chunks below a tunable logit threshold (default `-1.0`).
4. **Stage 3 — Grounded Generation & Web UI (`app.py`)**
   - Generates grounded answers strictly from surviving context + chat history, falling back cleanly on out-of-scope queries.
   - Includes a live **Retrieval Inspector**, tunable cutoff slider, and **session-isolated CSV/PDF uploader**.

## Tech Stack

- **LLM Inference:** Groq (`openai/gpt-oss-20b` / `openai/gpt-oss-120b`)
- **Framework:** LangChain LCEL (`langchain-core`, `langchain-groq`, `langchain-huggingface`, `langchain-chroma`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (local CPU)
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (local CPU)
- **Retrieval:** ChromaDB (dense vectors) + `rank_bm25` (sparse keywords) + RRF
- **UI:** Streamlit

## Project Structure

```text
support-assistant/
├── app.py                  # Streamlit web app + live CSV/PDF uploader
├── assistant.py            # Shared RAG engine + interactive CLI
├── ingest.py               # CSV & PDF loaders + local ChromaDB builder
├── evaluate.py             # Retrieval benchmark (Precision, Recall, MRR, OOS rejection)
├── create_sample_data.py   # Generates sample data/products.csv and data/policies.pdf
├── data/
│   ├── products.csv
│   └── policies.pdf
├── requirements.txt
└── .gitignore