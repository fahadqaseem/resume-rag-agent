"""Step 3: Hybrid retriever combining BM25 (keyword) and Chroma embeddings (semantic)."""
import hashlib
import re
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.embeddings import Embeddings

STOP = {"what", "did", "do", "does", "the", "a", "an", "at", "in", "of", "to", "and",
        "is", "was", "he", "she", "his", "her", "with", "for", "on", "my", "i"}


class LocalONNXEmbeddings(Embeddings):
    """Offline 384-dim embeddings via Chroma's built-in all-MiniLM-L6-v2 ONNX model."""

    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._ef(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(map(float, self._ef([text])[0]))


def tokens(s: str):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def _collection_name(chunks, backend: str = "gemini") -> str:
    digest = hashlib.sha256("\n".join(c.page_content for c in chunks).encode()).hexdigest()[:12]
    prefix = "resume_local" if backend == "local" else "resume"
    return f"{prefix}_{digest}"


def build_components(chunks, k: int = 3, persist_dir: str = ".chroma",
                     embedding_backend: str = "gemini",
                     embedding_model: str = "models/gemini-embedding-001"):
    """Build individual BM25 and Chroma vector retrievers plus cache metadata.

    embedding_backend:
      - "gemini": Google Gemini embeddings (`models/gemini-embedding-001`)
      - "local":  Offline `all-MiniLM-L6-v2` via Chroma's built-in ONNX runtime
    """
    bm25 = BM25Retriever.from_documents(chunks, k=k, preprocess_func=tokens)
    dense = None
    col_name = _collection_name(chunks, backend=embedding_backend)
    info = {
        "dense_error": None,
        "cache_hit": False,
        "collection": col_name,
        "embedding_backend": embedding_backend,
    }

    try:
        from langchain_chroma import Chroma

        if embedding_backend == "local":
            embeddings = LocalONNXEmbeddings()
        else:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)

        vectorstore = Chroma(
            collection_name=col_name,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
        # Only compute embeddings if these exact chunks aren't cached yet
        if vectorstore._collection.count() == 0:
            vectorstore.add_documents(chunks)
        else:
            info["cache_hit"] = True
        dense = vectorstore.as_retriever(search_kwargs={"k": k})
    except Exception as e:
        info["dense_error"] = f"{type(e).__name__}: {e}"

    return bm25, dense, info


def combine_retrievers(bm25, dense, mode: str = "hybrid", bm25_weight: float = 0.5):
    """Return BM25-only, Chroma-only, or an RRF EnsembleRetriever."""
    if mode == "bm25" or dense is None:
        return bm25
    if mode == "dense":
        return dense
    return EnsembleRetriever(
        retrievers=[bm25, dense],
        weights=[round(bm25_weight, 2), round(1.0 - bm25_weight, 2)],
    )


def build_retriever(chunks, k: int = 3, persist_dir: str = ".chroma",
                    embedding_backend: str = "gemini",
                    embedding_model: str = "models/gemini-embedding-001",
                    weights=(0.5, 0.5)):
    """Build the default hybrid retriever (BM25 + Chroma via Reciprocal Rank Fusion)."""
    bm25, dense, info = build_components(
        chunks,
        k=k,
        persist_dir=persist_dir,
        embedding_backend=embedding_backend,
        embedding_model=embedding_model,
    )
    if dense is None:
        print(f"[Dense search unavailable: {info['dense_error']}] Falling back to BM25 only.")
        return bm25
    return EnsembleRetriever(retrievers=[bm25, dense], weights=list(weights))
