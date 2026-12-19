from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},)

query = "Can I take my smartwatch into a swimming pool?"

query_vector=embeddings.embed_query(query)
print(f"Vector dimensions:{len(query_vector)}")
print(f"First 5 numbers:{[round(x,4) for x in query_vector[:5]]}\n")



vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
)

# similarity_search_with_score returns (Document, distance_score)
# Lower distance score = closer match in vector space
results = vectorstore.similarity_search_with_score(query, k=3)

print(f"Query: {query}\n")
for rank, (doc, score) in enumerate(results, start=1):
    print(f"--- Match #{rank} | Distance: {score:.4f} | Source: {doc.metadata['source']} ({doc.metadata['category']}) ---")
    print(doc.page_content)
    print()