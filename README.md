# AeroTech AI Customer Support Assistant

An end-to-end **Retrieval-Augmented Generation (RAG)** customer support assistant built from scratch with **LangChain (LCEL)**, **Groq**, **local Hugging Face embeddings**, **ChromaDB**, **BM25 hybrid search**, **Cross-Encoder reranking**, **query routing**, **conversational memory**, and **Streamlit**.

Designed to answer product specification questions, look up exact SKUs and promotional codes, retrieve multi-page company policies, handle multi-turn follow-ups, and cleanly reject out-of-scope questions without hallucinating.

---

## Key Features

- **Routed Query Planning (Single Structured LLM Call):** Uses Groq structured JSON output (`QueryPlan`) to resolve pronouns from conversation history and route each query to `product`, `policy`, or `both`. Automatically strips product SKUs from pure `policy` queries so policy chunks are not penalized during reranking.
- **Hybrid Search (Dense + Sparse + RRF):** Combines semantic vector search (**ChromaDB** + `all-MiniLM-L6-v2`) with exact keyword search (**BM25** using a punctuation-stripping, hyphen-preserving SKU tokenizer) via **Reciprocal Rank Fusion (RRF)**.
- **Cross-Encoder Reranking & Score Cutoff:** Jointly scores `(query, chunk)` candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` and filters out noisy filler chunks below a tunable logit threshold (default `-1.0`), rejecting out-of-scope queries with `0` retrieved chunks.
- **Multi-Format Ingestion:**
  - `CSVLoader` keeps each product row intact as one searchable document with `row_number` citations.
  - `PyPDFLoader` + `RecursiveCharacterTextSplitter` splits multi-page handbooks cleanly within the embedding model's token window while preserving `page_number` citations.
- **Multi-Turn Conversation Memory:** Maintains a sliding window of the last 3 turns (6 messages) with `HumanMessage`, `AIMessage`, and `MessagesPlaceholder`.
- **Interactive Streamlit UI (`app.py`):**
  - Expandable **Retrieval Inspector** showing the chosen route, rewritten query, and `KEPT` / `DROPPED` status with raw logit and probability scores for every candidate chunk.
  - Live **Reranker Score Cutoff** slider to explore the Precision vs. Recall tradeoff in real time.
  - **Session-Isolated Custom Uploader:** Upload custom Product `.csv` catalogs or Policy `.pdf` handbooks into an ephemeral in-memory ChromaDB + BM25 index without modifying disk files or affecting other users.
- **Automated Retrieval Benchmark (`evaluate.py`):** Compares **Vector-Only**, **Routed Hybrid**, and **Routed Hybrid + Cross-Encoder Cutoff** across Precision, Recall, MRR, average chunks sent, and out-of-scope rejection.

---

## Architecture Pipeline

```text
Customer Question + Sliding-Window Chat History (last 3 turns)
                           │
                           ▼
        ┌──────────────────────────────────────┐
        │   Stage 1: Query Planner (Groq JSON) │
        │  • Resolve follow-up pronouns        │
        │  • Route: product | policy | both    │
        │  • Strip SKUs on pure policy queries │
        └──────────────────┬───────────────────┘
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
   Filtered Dense Search       Filtered Sparse Search
  (ChromaDB + MiniLM-L6)       (BM25 + SKU Tokenizer)
             └─────────────┬─────────────┘
                           ▼
             Reciprocal Rank Fusion (RRF)
                  (Top 6 Candidates)
                           │
                           ▼
      ┌────────────────────────────────────────┐
      │ Stage 2: Cross-Encoder Reranker (CPU)  │
      │  • ms-marco-MiniLM-L-6-v2 logit score  │
      │  • Score Cutoff (default >= -1.0)      │
      │  • Keep top 3 surviving chunks         │
      └────────────────────┬───────────────────┘
                           │
                           ▼
      ┌────────────────────────────────────────┐
      │ Stage 3: Grounded Generation (Groq)    │
      │  • Answer strictly from kept context   │
      │  • Fallback if 0 chunks survive cutoff │
      └────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **LLM Inference** | Groq (`openai/gpt-oss-20b` default, configurable to `openai/gpt-oss-120b`) |
| **Orchestration** | LangChain LCEL (`langchain-core`, `langchain-groq`, `langchain-huggingface`, `langchain-chroma`) |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (local CPU, 384-dim, normalized) |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local CPU) |
| **Vector Store** | ChromaDB (persistent local disk + `EphemeralClient` for uploaded sessions) |
| **Keyword Search** | `rank_bm25` (`BM25Retriever` with custom hyphen-preserving regex tokenizer) |
| **Document Loaders** | `CSVLoader`, `PyPDFLoader` (`pypdf`), `RecursiveCharacterTextSplitter` |
| **Frontend** | Streamlit |
| **Sample PDF Generator** | `fpdf2` |

---

## Project Structure

```text
support-assistant/
├── app.py                  # Streamlit chat UI, Retrieval Inspector, and live CSV/PDF uploader
├── assistant.py            # Shared RAG engine (Planner, Hybrid Search, Reranker) + CLI mode
├── ingest.py               # CSV & PDF loaders, chunking logic, and ChromaDB builder
├── evaluate.py             # Benchmark script comparing 3 retrieval modes + OOS rejection
├── create_sample_data.py   # Generates sample data/products.csv and data/policies.pdf
├── data/
│   ├── products.csv        # Sample 5-product AeroTech catalog with SKUs
│   └── policies.pdf        # Sample 2-page policy handbook (Returns, Shipping, Warranty, Bulk)
├── requirements.txt        # Cloud-safe top-level Python dependencies
├── .gitignore              # Excludes .env, .venv, __pycache__, and local chroma_db/
└── README.md
```

---

## Local Setup & Installation

### Prerequisites
- **Python 3.11 or 3.12** (Python 3.12 recommended)
- A free Groq API key from [console.groq.com/keys](https://console.groq.com/keys)

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd support-assistant
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# macOS / Linux:
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_your_actual_groq_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

### 5. Build Sample Data & Vector Index

*(Optional for Streamlit—`app.py` automatically indexes `data/` in memory if `chroma_db/` does not exist—but required before running `evaluate.py` or `assistant.py` directly.)*

```bash
python create_sample_data.py
python ingest.py
```

---

## Usage

### Run the Streamlit Web App

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. You can:
- Use the **Quick Test Prompts** in the sidebar to test SKU lookup, promo codes, cross-document warranty reasoning, multi-turn shipping follow-ups, and out-of-scope rejection.
- Expand **Retrieval Inspector** below any response to view the route, rewritten search query, and exact Cross-Encoder logit scores for kept and dropped chunks.
- Adjust the **Reranker Score Cutoff** slider to observe how strictness impacts Precision vs. Recall.
- Open **Upload Custom Knowledge Base** to upload your own `.csv` product catalog or `.pdf` policy handbook for the current session.

### Run the Terminal CLI

```bash
python assistant.py
```

Type `clear` to reset conversation memory or `exit` to quit.

### Run the Retrieval Evaluation Benchmark

```bash
python evaluate.py
```

Evaluates 12 labeled queries (exact SKUs, semantic paraphrases, policy codes, and cross-document questions) plus 2 out-of-scope queries across:
1. **Vector Only (`k=4`)**
2. **Routed Hybrid (`k=4`)**
3. **Routed Hybrid + Cross-Encoder Cutoff**

Outputs **Precision**, **Recall**, **MRR**, **Avg Docs Sent**, a per-query `PASS`/`MISS` audit, and out-of-scope noise rejection results.

---

## Example Test Queries

| Scenario | Sample Prompt | Expected Behavior |
| :--- | :--- | :--- |
| **Exact SKU Lookup** | `What comes in the box with AT-KB-75M?` | Routes to `product`, matches `products.csv (row 5)` via BM25 + reranker, drops unrelated rows. |
| **Policy Code Lookup** | `How does corporate code BIZ-15 work?` | Routes to `policy`, cites `policies.pdf (p. 2)`, explains 15% discount for 10+ units. |
| **Cross-Document Reasoning** | `I wore AT-SW-X2 scuba diving—is water damage covered?` | Routes to `both`, combines `products.csv (row 1)` and `policies.pdf (p. 2)`. |
| **Multi-Turn Memory** | Turn 1: `Tell me about AT-CH-65W.`<br>Turn 2: `If I buy one, do I get free standard shipping?` | Combines `$39` price from memory with `$75` free-shipping threshold from `policies.pdf (p. 1)`. |
| **Out-of-Scope Guardrail** | `Do you sell gaming laptops?` | Reranker drops all candidates (`0/5` kept); responds with the safe support fallback. |

---


## License

This project is open-source and available under the [MIT License](LICENSE).
