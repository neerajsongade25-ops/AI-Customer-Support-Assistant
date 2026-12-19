import math
import os
import re
import uuid
from typing import Literal
import chromadb
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from ingest import load_default_documents

load_dotenv()

CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_HISTORY_MESSAGES = 6
DEFAULT_RERANK_THRESHOLD = -1.0


class QueryPlan(BaseModel):
    """Structured output returned by Stage 1 (Rewrite + Route)."""
    standalone_query: str = Field(
        description="Clean search query optimized for retrieval."
    )
    route: Literal["product", "policy", "both"] = Field(
        description=(
            "'product' for specs, prices, SKUs, compatibility, or box contents; "
            "'policy' for returns, refunds, RMA codes, shipping, warranty rules, or bulk discounts; "
            "'both' when the question combines a specific product with a company policy."
        )
    )


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer that strips punctuation while keeping hyphenated SKUs/codes intact."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def sigmoid(logit: float) -> float:
    """Convert raw cross-encoder logit to a 0-1 display probability."""
    return 1.0 / (1.0 + math.exp(-max(min(logit, 20.0), -20.0)))


def format_citation(doc: Document) -> str:
    """Format human-readable source citations (CSV row or PDF page)."""
    source = doc.metadata.get("source", "unknown")
    if "page_number" in doc.metadata:
        return f"{source} (p. {doc.metadata['page_number']})"
    if "row_number" in doc.metadata:
        return f"{source} (row {doc.metadata['row_number']})"
    return source


def format_docs(docs: list[Document]) -> str:
    """Combine surviving chunks into one labeled context string for the LLM."""
    if not docs:
        return "No relevant company records found."
    formatted = []
    for doc in docs:
        label = format_citation(doc)
        category = doc.metadata.get("category", "general")
        formatted.append(f"[Source: {label} | Type: {category}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    weights: list[float],
    rrf_k: int = 60,
    top_n: int = 6,
) -> list[Document]:
    """Merge BM25 and Vector rankings into one candidate pool using RRF."""
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for docs, weight in zip(ranked_lists, weights):
        for rank, doc in enumerate(docs, start=1):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + weight / (rrf_k + rank)

    sorted_keys = sorted(scores, key=scores.get, reverse=True)
    return [doc_map[key] for key in sorted_keys[:top_n]]


def build_bm25_indexes(all_docs: list[Document]) -> tuple[dict[str, BM25Retriever], set[str]]:
    """Build per-route BM25 keyword indexes from a list of Documents."""
    if not all_docs:
        raise RuntimeError("No documents available to index.")

    product_docs = [d for d in all_docs if d.metadata.get("category") == "product"]
    policy_docs = [d for d in all_docs if d.metadata.get("category") == "policy"]

    indexes = {
        "both": BM25Retriever.from_documents(all_docs, k=6, preprocess_func=tokenize),
    }
    available_categories: set[str] = set()

    if product_docs:
        indexes["product"] = BM25Retriever.from_documents(
            product_docs, k=6, preprocess_func=tokenize
        )
        available_categories.add("product")
    if policy_docs:
        indexes["policy"] = BM25Retriever.from_documents(
            policy_docs, k=6, preprocess_func=tokenize
        )
        available_categories.add("policy")

    return indexes, available_categories


def load_models() -> dict:
    """Load local Hugging Face embedding and Cross-Encoder models once."""
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    reranker = CrossEncoder(RERANKER_MODEL, device="cpu")
    return {
        "embeddings": embeddings,
        "reranker": reranker,
    }


def build_resources_from_documents(docs: list[Document], models: dict) -> dict:
    """Build an isolated in-memory Chroma + BM25 index for uploaded session files."""
    if not docs:
        raise ValueError("Cannot build index from an empty document list.")

    client = chromadb.EphemeralClient()
    collection_name = f"session_{uuid.uuid4().hex[:10]}"
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=models["embeddings"],
        client=client,
        collection_name=collection_name,
    )
    bm25_by_route, available_categories = build_bm25_indexes(docs)

    return {
        "embeddings": models["embeddings"],
        "reranker": models["reranker"],
        "vectorstore": vectorstore,
        "bm25_by_route": bm25_by_route,
        "available_categories": available_categories,
        "doc_count": len(docs),
    }


def load_retrieval_components(models: dict | None = None) -> dict:
    """Load default ChromaDB from disk, or auto-build from data/ on a fresh cloud boot."""
    if models is None:
        models = load_models()

    embeddings = models["embeddings"]
    vectorstore = None
    all_docs: list[Document] = []

    if os.path.exists(CHROMA_PATH):
        vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings,
        )
        stored = vectorstore.get(include=["documents", "metadatas"])
        all_docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(stored["documents"], stored["metadatas"])
        ]

    # Auto-bootstrap from bundled data/ if chroma_db is absent (e.g., Streamlit Cloud)
    if not all_docs:
        default_docs = load_default_documents()
        if not default_docs:
            raise RuntimeError(
                "ChromaDB is empty and no files were found in data/. Run ingest.py first."
            )
        return build_resources_from_documents(default_docs, models)

    bm25_by_route, available_categories = build_bm25_indexes(all_docs)
    return {
        "embeddings": embeddings,
        "reranker": models["reranker"],
        "vectorstore": vectorstore,
        "bm25_by_route": bm25_by_route,
        "available_categories": available_categories,
        "doc_count": len(all_docs),
    }


def create_query_planner(llm: ChatGroq):
    """Build Stage 1 planner that rewrites queries and selects the search route."""
    planner_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Analyze the customer's latest message using the chat history.\n"
            "1. Choose the best search route: 'product', 'policy', or 'both'.\n"
            "   - Choose 'policy' when the question only needs a general company rule "
            "(or when the product's price/specs are already stated in chat history).\n"
            "   - Choose 'both' when the question needs a product's price/specs NOT yet in chat history PLUS a policy.\n"
            "2. Rewrite the message into a clean search query optimized for document retrieval:\n"
            "   - If route is 'product' or 'both': replace pronouns ('it', 'one', 'that') with the exact product name/SKU.\n"
            "   - If route is 'policy': search ONLY for the policy concept (e.g., 'free standard shipping minimum order threshold and fee') "
            "and strip specific product names/SKUs, since policy documents do not mention individual SKUs.\n"
            "Do NOT answer the customer's question."
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])

    structured_planner = planner_prompt | llm.with_structured_output(
        QueryPlan, method="json_schema", strict=True
    )

    def plan_query(inputs) -> QueryPlan:
        try:
            return structured_planner.invoke(inputs)
        except Exception:
            return QueryPlan(standalone_query=inputs["question"], route="both")

    return plan_query


def routed_hybrid_candidates(
    resources: dict,
    query: str,
    route: str,
    top_n: int = 6,
) -> list[Document]:
    """Stage 2A: Retrieve a broad candidate pool via filtered BM25 + ChromaDB + RRF."""
    vectorstore: Chroma = resources["vectorstore"]
    bm25_by_route: dict[str, BM25Retriever] = resources["bm25_by_route"]
    available_categories: set[str] = resources.get(
        "available_categories", {"product", "policy"}
    )

    effective_route = route if route in available_categories else "both"

    if effective_route in ("product", "policy"):
        vector_docs = vectorstore.similarity_search(
            query, k=5, filter={"category": effective_route}
        )
    else:
        vector_docs = vectorstore.similarity_search(query, k=5)

    bm25_retriever = bm25_by_route.get(effective_route, bm25_by_route["both"])
    bm25_docs = bm25_retriever.invoke(query)

    return reciprocal_rank_fusion(
        ranked_lists=[bm25_docs, vector_docs],
        weights=[0.5, 0.5],
        top_n=top_n,
    )


def score_candidates(
    reranker: CrossEncoder,
    query: str,
    candidates: list[Document],
) -> list[Document]:
    """Stage 2B: Jointly score every (query, chunk) pair with the Cross-Encoder."""
    if not candidates:
        return []

    pairs = [(query, doc.page_content) for doc in candidates]
    raw_scores = reranker.predict(pairs, show_progress_bar=False)

    scored_docs = []
    for doc, score in zip(candidates, raw_scores):
        logit = float(score)
        scored_docs.append(
            Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "rerank_score": round(logit, 3),
                    "rerank_prob": round(sigmoid(logit), 3),
                },
            )
        )

    scored_docs.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)
    return scored_docs


def apply_score_cutoff(
    scored_docs: list[Document],
    score_threshold: float = DEFAULT_RERANK_THRESHOLD,
    top_n: int = 3,
) -> list[Document]:
    """Stage 2C: Keep only chunks clearing the logit cutoff, capped at top_n."""
    kept = [
        doc for doc in scored_docs
        if doc.metadata.get("rerank_score", -999.0) >= score_threshold
    ]
    return kept[:top_n]


def create_support_chain(resources: dict | None = None):
    """Build the full RAG pipeline: Plan -> Hybrid Recall -> Cross-Encoder Cutoff -> Answer."""
    if resources is None:
        resources = load_retrieval_components()

    model_name = os.getenv("GROQ_MODEL", GROQ_MODEL)
    llm = ChatGroq(
        model=model_name,
        temperature=0,
        max_retries=2,
    )
    plan_query = create_query_planner(llm)

    def retrieve_and_score(inputs) -> list[Document]:
        plan: QueryPlan = inputs["plan"]
        candidates = routed_hybrid_candidates(
            resources, plan.standalone_query, plan.route, top_n=6
        )
        return score_candidates(resources["reranker"], plan.standalone_query, candidates)

    def filter_scored_docs(inputs) -> list[Document]:
        threshold = inputs.get("score_threshold", DEFAULT_RERANK_THRESHOLD)
        return apply_score_cutoff(
            inputs["scored_docs"],
            score_threshold=threshold,
            top_n=3,
        )

    qa_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a friendly, accurate customer support assistant.\n"
            "Answer the customer's question using ONLY the retrieved context and conversation history.\n"
            "Rules:\n"
            "- If the retrieved context says 'No relevant company records found.' or lacks the answer, say: "
            "\"I don't have that information in our company records. Please contact support@aerotech.example.\"\n"
            "- Never guess or invent prices, specs, SKUs, codes, or policies.\n"
            "- Do not perform unsolicited multi-step price calculations unless explicitly asked; "
            "if asked, show the arithmetic step by step.\n"
            "- Keep answers clear and concise.\n\n"
            "Retrieved Context:\n{context}"
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])

    qa_chain = qa_prompt | llm | StrOutputParser()

    rag_chain = (
        RunnablePassthrough.assign(plan=RunnableLambda(plan_query))
        .assign(scored_docs=RunnableLambda(retrieve_and_score))
        .assign(docs=RunnableLambda(filter_scored_docs))
        .assign(context=lambda x: format_docs(x["docs"]))
        .assign(answer=qa_chain)
    )

    return rag_chain


def main():
    rag_chain = create_support_chain()
    chat_history = []

    print(f"AeroTech Reranked Support Assistant ready ({GROQ_MODEL})!")
    print(f"Reranker: {RERANKER_MODEL} | Cutoff: {DEFAULT_RERANK_THRESHOLD}")
    print("Type 'clear' to reset memory, or 'exit' to quit.\n")

    while True:
        user_question = input("Customer: ").strip()
        if not user_question:
            continue
        if user_question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if user_question.lower() == "clear":
            chat_history.clear()
            print("\n[Memory cleared]\n" + "-" * 60 + "\n")
            continue

        result = rag_chain.invoke({
            "question": user_question,
            "chat_history": chat_history,
            "score_threshold": DEFAULT_RERANK_THRESHOLD,
        })

        plan: QueryPlan = result["plan"]
        kept_docs: list[Document] = result["docs"]
        dropped_count = len(result["scored_docs"]) - len(kept_docs)

        print(f"\n[Route]: {plan.route} | [Search Query]: {plan.standalone_query}")
        print(f"\nAssistant: {result['answer']}\n")

        if kept_docs:
            source_summary = ", ".join(
                f"{format_citation(d)} [score: {d.metadata['rerank_score']:+.2f}]"
                for d in kept_docs
            )
        else:
            source_summary = "None (all candidates filtered below cutoff)"

        print(f"Sources kept: {source_summary} | Dropped noise chunks: {dropped_count}")
        print("-" * 60 + "\n")

        chat_history.append(HumanMessage(content=user_question))
        chat_history.append(AIMessage(content=result["answer"]))
        chat_history = chat_history[-MAX_HISTORY_MESSAGES:]


if __name__ == "__main__":
    main()