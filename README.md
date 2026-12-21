# Resume RAG Agent (LangChain + LangGraph)

A small retrieval-augmented generation (RAG) agent that answers questions about a resume.
It uses Google's [Gemini](https://ai.google.dev/) API via `langchain-google-genai`.

```
START -> route -> retrieve -> generate -> END
           \________________/
         (small talk skips retrieval)
```

## How it works
1. **Load and chunk** (`src/ingest.py`): the resume is cleaned and split into ~500-character chunks with 80 characters of overlap.
2. **Retrieve** (`src/retriever.py`): hybrid search combining BM25 keyword search and Gemini embedding search (`models/gemini-embedding-001`) stored in a local Chroma vector DB (`.chroma/`), fused with `EnsembleRetriever` (Reciprocal Rank Fusion).
3. **Agent** (`src/agent.py`): a LangGraph state graph.
   - `route` decides whether the question needs the resume.
   - `retrieve` fetches the top chunks.
   - `generate` asks Gemini to answer **only** from those chunks (grounding).

## Run it
```bash
# 1. Set your Gemini API key (either in your shell or a .env file)
export GOOGLE_API_KEY="your-key-here"

# 2. Set up Python
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Chat
python main.py                      # uses data/resume.tex
python main.py path/to/other.txt    # any .tex, .txt or .md file
```

## Key concepts
| Term | Meaning here |
|---|---|
| Chunking / overlap | Splitting the document into small pieces that share a little text at the edges |
| BM25 (sparse retrieval) | Keyword-based ranking of chunks |
| Embeddings (dense retrieval) | Meaning-based vectors (`models/gemini-embedding-001`) stored in Chroma |
| Hybrid search | BM25 + embeddings combined via `EnsembleRetriever` (Reciprocal Rank Fusion) |
| Top-k | How many chunks are passed to the model |
| Grounding | The model may answer only from the retrieved context |
| State / nodes / conditional edge | LangGraph's shared data, steps and branching |

## Next steps
- Add a grader node that checks whether retrieved chunks are relevant before generating.
- Wrap it in a Streamlit chat UI.
