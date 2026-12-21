"""Step 3: Hybrid retriever combining BM25 (keyword) and Chroma embeddings (semantic)."""
import hashlib
import re
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

STOP = {"what", "did", "do", "does", "the", "a", "an", "at", "in", "of", "to", "and",
        "is", "was", "he", "she", "his", "her", "with", "for", "on", "my", "i"}


def tokens(s: str):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def _collection_name(chunks) -> str:
    digest = hashlib.sha256("\n".join(c.page_content for c in chunks).encode()).hexdigest()[:12]
    return f"resume_{digest}"


def build_retriever(chunks, k: int = 3, persist_dir: str = ".chroma",
                    embedding_model: str = "models/gemini-embedding-001",
                    weights=(0.5, 0.5)):
    # 1. Sparse retriever: exact keyword matching (BM25)
    bm25 = BM25Retriever.from_documents(chunks, k=k, preprocess_func=tokens)

    # 2. Dense retriever: meaning-based vector search (Gemini embeddings + Chroma)
    try:
        from langchain_chroma import Chroma
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)
        vectorstore = Chroma(
            collection_name=_collection_name(chunks),
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
        # Only call the embedding API if these exact chunks aren't cached yet
        if vectorstore._collection.count() == 0:
            vectorstore.add_documents(chunks)
        dense = vectorstore.as_retriever(search_kwargs={"k": k})
    except Exception as e:
        print(f"[Dense search unavailable: {type(e).__name__}: {e}] Falling back to BM25 only.")
        return bm25

    # 3. Hybrid search: fuse BM25 + dense rankings with Reciprocal Rank Fusion (RRF)
    return EnsembleRetriever(retrievers=[bm25, dense], weights=list(weights))
