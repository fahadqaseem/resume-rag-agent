"""Chat with a resume from the terminal.

Usage:
    python main.py                      # Gemini + Gemini embeddings (uses data/resume.tex)
    python main.py --apple              # 100% offline: Apple on-device FM + local MiniLM embeddings
    python main.py path/to/other.txt    # any .tex, .txt or .md file
"""
import sys, warnings
warnings.filterwarnings("ignore")
from dotenv import load_dotenv
load_dotenv()
from src.ingest import load_chunks
from src.retriever import build_retriever
from src.agent import build_agent

args = sys.argv[1:]
use_apple = "--apple" in args
positional = [a for a in args if a != "--apple"]
path = positional[0] if positional else "data/resume.tex"

backend = "apple" if use_apple else "gemini"
emb_backend = "local" if use_apple else "gemini"
chunks = load_chunks(path)
agent = build_agent(build_retriever(chunks, embedding_backend=emb_backend), backend=backend)
mode_desc = "Apple On-Device (100% local)" if use_apple else "Gemini Cloud API"
print(f"Loaded {len(chunks)} chunks from {path} [{mode_desc}]. Type a question, or 'quit'.\n")
while True:
    try:
        q = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if q.lower() in {"quit", "exit", ""}:
        break
    result = agent.invoke({"question": q})
    trace = " → ".join(result.get("steps", []))
    print(f"[{trace}]")
    print("Agent:", result["answer"], "\n")
