"""Chat with a resume from the terminal.  Usage: python main.py [path/to/resume]"""
import sys, warnings
warnings.filterwarnings("ignore")
from dotenv import load_dotenv
load_dotenv()
from src.ingest import load_chunks
from src.retriever import build_retriever
from src.agent import build_agent

path = sys.argv[1] if len(sys.argv) > 1 else "data/resume.tex"
chunks = load_chunks(path)
agent = build_agent(build_retriever(chunks))
print(f"Loaded {len(chunks)} chunks from {path}. Type a question, or 'quit'.\n")
while True:
    q = input("You: ").strip()
    if q.lower() in {"quit", "exit", ""}:
        break
    print("Agent:", agent.invoke({"question": q})["answer"], "\n")
