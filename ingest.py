import os
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_product_csv(file_path: str, source_name: str | None = None):
    """Load CSV row-by-row. Each row stays intact as a single searchable chunk."""
    loader = CSVLoader(file_path=file_path, encoding="utf-8")
    docs = loader.load()
    display_name = source_name or os.path.basename(file_path)
    for doc in docs:
        doc.metadata["category"] = "product"
        doc.metadata["source"] = display_name
        doc.metadata["row_number"] = doc.metadata.get("row", 0) + 1
    return docs


def load_policy_pdf(file_path: str, source_name: str | None = None):
    """Load PDF page-by-page, then chunk long pages while preserving page numbers."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=450,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    display_name = source_name or os.path.basename(file_path)

    for chunk in chunks:
        chunk.metadata["category"] = "policy"
        chunk.metadata["source"] = display_name
        chunk.metadata["page_number"] = chunk.metadata.get("page", 0) + 1
    return chunks


def load_default_documents():
    """Load the bundled sample CSV and PDF knowledge base."""
    all_chunks = []
    if os.path.exists("data/products.csv"):
        all_chunks.extend(load_product_csv("data/products.csv"))
    if os.path.exists("data/policies.pdf"):
        all_chunks.extend(load_policy_pdf("data/policies.pdf"))
    return all_chunks


def build_vector_store():
    all_chunks = load_default_documents()
    print(f"Total chunks to index: {len(all_chunks)}")

    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
    )
    print(f"Saved {len(all_chunks)} chunks to {CHROMA_PATH}.")


if __name__ == "__main__":
    build_vector_store()