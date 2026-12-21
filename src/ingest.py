"""Step 1-2: load a resume (.tex, .txt or .md) and split it into chunks."""
import re
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def latex_to_text(raw: str) -> str:
    if r"\begin{document}" in raw:
        raw = raw.split(r"\begin{document}")[1]
    t = re.sub(r"%.*", "", raw)
    t = re.sub(r"\\(textbf|textit|small|href\{[^}]*\})\{([^}]*)\}", r"\2", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = re.sub(r"\b(itemize|tabularx|center|\d+pt)\b", " ", t)
    t = re.sub(r"[{}$]", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n", t).strip()


def chunk_text(raw: str, source: str, chunk_size: int = 500, chunk_overlap: int = 80):
    text = latex_to_text(raw) if source.lower().endswith(".tex") else raw
    doc = Document(page_content=text, metadata={"source": source})
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents([doc])


def load_chunks(path: str, chunk_size: int = 500, chunk_overlap: int = 80):
    raw = Path(path).read_text(encoding="utf-8")
    return chunk_text(raw, Path(path).name, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
