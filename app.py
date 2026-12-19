import os
import tempfile
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from ingest import load_policy_pdf, load_product_csv
from assistant import (
    DEFAULT_RERANK_THRESHOLD,
    EMBEDDING_MODEL,
    GROQ_MODEL,
    MAX_HISTORY_MESSAGES,
    RERANKER_MODEL,
    build_resources_from_documents,
    create_support_chain,
    format_citation,
    load_models,
    load_retrieval_components,
)

st.set_page_config(
    page_title="AeroTech AI Support Assistant",
    page_icon="⚡",
    layout="wide",
)


def sync_streamlit_secrets():
    """Mirror Streamlit Cloud Secrets into os.environ when running deployed."""
    try:
        for key in ("GROQ_API_KEY", "GROQ_MODEL"):
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        # Local runs without .streamlit/secrets.toml rely on .env
        pass


@st.cache_resource(show_spinner="Loading local embeddings and Cross-Encoder models...")
def get_cached_models():
    return load_models()


@st.cache_resource(show_spinner="Building default AeroTech knowledge base...")
def get_default_chain():
    models = get_cached_models()
    resources = load_retrieval_components(models)
    chain = create_support_chain(resources)
    return chain, resources["doc_count"]


def ingest_uploaded_files(csv_files, pdf_files):
    """Parse uploaded CSVs and PDFs safely via temp files and return Documents."""
    docs = []

    for csv_file in csv_files or []:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                tmp.write(csv_file.getvalue())
                tmp_path = tmp.name
            docs.extend(load_product_csv(tmp_path, source_name=csv_file.name))
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    for pdf_file in pdf_files or []:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf_file.getvalue())
                tmp_path = tmp.name
            docs.extend(load_policy_pdf(tmp_path, source_name=pdf_file.name))
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    return docs


def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "custom_chain" not in st.session_state:
        st.session_state.custom_chain = None
    if "kb_label" not in st.session_state:
        st.session_state.kb_label = "Default AeroTech KB"
    if "kb_chunks" not in st.session_state:
        st.session_state.kb_chunks = None


def render_inspector(debug: dict):
    """Render expandable retrieval trace under each assistant reply."""
    kept_count = debug["kept_count"]
    total_count = len(debug["candidates"])
    label = (
        f"Retrieval Inspector — Route: `{debug['route']}` | "
        f"Kept {kept_count}/{total_count} chunks (cutoff {debug['threshold']:+.1f})"
    )
    with st.expander(label, expanded=False):
        st.markdown(f"**Standalone Search Query:** `{debug['standalone_query']}`")
        if not debug["candidates"]:
            st.info("No candidates retrieved.")
            return

        for idx, cand in enumerate(debug["candidates"], start=1):
            badge = "KEPT" if cand["kept"] else "DROPPED"
            header = (
                f"**#{idx} [{badge}] {cand['citation']}** — "
                f"Logit: `{cand['score']:+.2f}` (Prob: `{cand['prob']*100:.1f}%`)"
            )
            st.markdown(header)
            st.caption(cand["preview"])


def main():
    sync_streamlit_secrets()
    init_session_state()

    if not os.getenv("GROQ_API_KEY"):
        st.error(
            "Missing `GROQ_API_KEY`. Add it to `.env` locally or to **App Settings -> Secrets** on Streamlit Community Cloud."
        )
        st.stop()

    default_chain, default_chunk_count = get_default_chain()
    active_chain = st.session_state.custom_chain or default_chain
    active_chunk_count = st.session_state.kb_chunks or default_chunk_count
    active_model = os.getenv("GROQ_MODEL", GROQ_MODEL)

    # Sidebar
    with st.sidebar:
        st.title("AeroTech Support")
        st.caption("Routed Hybrid RAG + Cross-Encoder Reranking")

        # Knowledge Base Uploader
        with st.expander("Upload Custom Knowledge Base", expanded=False):
            st.caption("Upload your own Product CSVs or Policy PDFs for this session.")
            uploaded_csvs = st.file_uploader(
                "Product Catalogs (.csv)",
                type=["csv"],
                accept_multiple_files=True,
            )
            uploaded_pdfs = st.file_uploader(
                "Policy Handbooks (.pdf)",
                type=["pdf"],
                accept_multiple_files=True,
            )

            if st.button("Index Uploaded Files", type="primary", use_container_width=True):
                if not uploaded_csvs and not uploaded_pdfs:
                    st.warning("Upload at least one CSV or PDF file first.")
                else:
                    with st.spinner("Chunking, embedding, and building hybrid indexes..."):
                        try:
                            uploaded_docs = ingest_uploaded_files(uploaded_csvs, uploaded_pdfs)
                            models = get_cached_models()
                            custom_resources = build_resources_from_documents(uploaded_docs, models)
                            st.session_state.custom_chain = create_support_chain(custom_resources)
                            file_names = [f.name for f in (uploaded_csvs or []) + (uploaded_pdfs or [])]
                            st.session_state.kb_label = f"Custom ({', '.join(file_names)})"
                            st.session_state.kb_chunks = custom_resources["doc_count"]
                            # Clear memory when switching knowledge bases
                            st.session_state.messages = []
                            st.session_state.chat_history = []
                            st.success(f"Indexed {len(uploaded_docs)} chunks from {len(file_names)} file(s).")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Failed to index uploaded files: {exc}")

            if st.session_state.custom_chain is not None:
                if st.button("Reset to Default AeroTech KB", use_container_width=True):
                    st.session_state.custom_chain = None
                    st.session_state.kb_label = "Default AeroTech KB"
                    st.session_state.kb_chunks = None
                    st.session_state.messages = []
                    st.session_state.chat_history = []
                    st.rerun()

        st.info(f"**Active KB:** {st.session_state.kb_label} ({active_chunk_count} chunks)")

        score_threshold = st.slider(
            "Reranker Score Cutoff (Logit)",
            min_value=-5.0,
            max_value=5.0,
            value=float(DEFAULT_RERANK_THRESHOLD),
            step=0.5,
            help="Higher = stricter filtering. Lower = broader recall.",
        )

        st.divider()
        st.markdown("**Active Stack**")
        st.markdown(
            f"- **LLM:** `{active_model}`\n"
            f"- **Embeddings:** `{EMBEDDING_MODEL.split('/')[-1]}`\n"
            f"- **Reranker:** `{RERANKER_MODEL.split('/')[-1]}`\n"
            f"- **Memory Window:** Last {MAX_HISTORY_MESSAGES // 2} turns"
        )

        if st.session_state.custom_chain is None:
            st.divider()
            st.markdown("**Quick Test Prompts**")
            sample_prompts = [
                "What comes in the box with AT-KB-75M?",
                "How does corporate code BIZ-15 work?",
                "I wore AT-SW-X2 scuba diving—is water damage covered?",
                "Tell me about AT-CH-65W.",
                "If I buy one, do I get free standard shipping?",
                "Do you sell gaming laptops?",
            ]
            for prompt_text in sample_prompts:
                if st.button(prompt_text, use_container_width=True):
                    st.session_state.pending_prompt = prompt_text

        st.divider()
        if st.button("Clear Conversation Memory", type="secondary", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()

    # Main Chat Area
    st.header("AI Customer Support Assistant")
    st.caption(
        "Ask about product specs, exact SKUs, returns, shipping, warranties, or upload your own CSV/PDF files in the sidebar."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("debug"):
                render_inspector(msg["debug"])

    user_input = st.chat_input("Ask a customer support question...")
    if st.session_state.pending_prompt:
        user_input = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Planning route, searching, and reranking..."):
                result = active_chain.invoke({
                    "question": user_input,
                    "chat_history": st.session_state.chat_history,
                    "score_threshold": score_threshold,
                })

            answer = result["answer"]
            plan = result["plan"]
            kept_contents = {doc.page_content for doc in result["docs"]}

            debug_payload = {
                "route": plan.route,
                "standalone_query": plan.standalone_query,
                "threshold": score_threshold,
                "kept_count": len(result["docs"]),
                "candidates": [
                    {
                        "citation": format_citation(doc),
                        "score": doc.metadata.get("rerank_score", 0.0),
                        "prob": doc.metadata.get("rerank_prob", 0.0),
                        "kept": doc.page_content in kept_contents,
                        "preview": doc.page_content.replace("\n", " | ")[:220],
                    }
                    for doc in result["scored_docs"]
                ],
            }

            st.markdown(answer)
            render_inspector(debug_payload)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "debug": debug_payload,
        })
        st.session_state.chat_history.append(HumanMessage(content=user_input))
        st.session_state.chat_history.append(AIMessage(content=answer))
        st.session_state.chat_history = st.session_state.chat_history[-MAX_HISTORY_MESSAGES:]


if __name__ == "__main__":
    main()