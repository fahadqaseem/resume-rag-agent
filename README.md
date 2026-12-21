<div align="center">

<img src="assets/hero-banner.png" alt="Resume RAG Agent Banner" width="100%" />

<br />

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Corrective_RAG-818CF8?style=for-the-badge)](https://langchain-ai.github.io/langgraph/)
[![Chroma](https://img.shields.io/badge/Chroma-Vector_DB-FC521F?style=for-the-badge)](https://www.trychroma.com/)
[![Gemini](https://img.shields.io/badge/Google_Gemini-3.5_Flash_Lite-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Apple FM](https://img.shields.io/badge/Apple_Silicon-On--Device_FM-111827?style=for-the-badge&logo=apple&logoColor=white)](https://developer.apple.com/documentation/foundationmodels)
[![Streamlit](https://img.shields.io/badge/Streamlit-Chat_UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

**A hands-on Corrective Hybrid RAG agent built to understand LangChain, LangGraph, and Chroma — runnable with Gemini or 100% offline on Apple Silicon.**

[Why I Built This](#-why-i-built-this) · [How It Works](#-how-it-works) · [Gemini vs. Apple On-Device](#-gemini-cloud-vs-apple-on-device-100-offline) · [Streamlit App](#-streamlit-chat--trace-app) · [Quickstart](#-quickstart)

</div>

---

## 💡 Why I Built This

I built this project to get hands-on with **LangChain**, **LangGraph**, and **Chroma**, and to really understand **how RAG (Retrieval-Augmented Generation) works under the hood** — not just treat it as a black box.

Using my own resume (`data/resume.tex`) made every upgrade immediately tangible. I started with a tiny BM25 keyword retriever, watched where keyword search broke, added **Gemini embeddings + Chroma** with **Reciprocal Rank Fusion**, added a **relevance grader node** to catch hallucinations before generation, and wrapped the whole pipeline in an interactive **Streamlit** app where you can inspect every step.

It turned out way better than expected — and the repo stays intentionally small and readable so anyone learning RAG can trace every line.

---

## 🧭 How It Works

<p align="center">
  <img src="assets/rag-pipeline.gif" alt="Animated LangGraph Corrective RAG Flow" width="100%" />
</p>

```mermaid
flowchart LR
    S(["START"]) --> R["route\n(small talk?)"]
    R -- "greeting / thanks" --> ST["small_talk\n(skip search)"]
    R -- "needs resume" --> RET["retrieve\n(BM25 + Chroma → RRF)"]
    RET --> G["grade\n(relevance check)"]
    G -- "≥ 1 relevant" --> GEN["generate\n(grounded Gemini)"]
    G -- "0 relevant" --> FB["fallback\n(no guessing)"]
    ST --> E(["END"])
    GEN --> E
    FB --> E
```

Every question runs through a **4-stage Corrective RAG pipeline**:

1. **Ingest & Chunk (`src/ingest.py`)** — Strips LaTeX commands from `.tex` (or reads `.txt` / `.md` directly) and splits text into **500-character chunks with 80 characters of overlap** so facts sitting on boundaries aren't cut in half.
2. **Hybrid Retrieve (`src/retriever.py`)** — Runs two retrievers in parallel:
   - **BM25 (`rank_bm25`)** for exact keywords, acronyms, and model names (`MeshFlow`, `VGGT`, `LIBERO-10`).
   - **Chroma + `models/gemini-embedding-001`** for meaning-based semantic search, persisted locally in `.chroma/` and keyed by a SHA-256 hash of the chunk text so repeated runs skip re-embedding.
   - Fused with `EnsembleRetriever` using **Reciprocal Rank Fusion (RRF)**:
     `score(d) = sum(w / (rank(d) + c))`
3. **Grade (`src/agent.py`)** — A single batched **structured-output** Gemini call evaluates every retrieved chunk (`RELEVANT` vs. `FILTERED`) with a short reason. If **0 chunks** pass, the graph routes to `fallback` and skips generation entirely — saving an API call and preventing hallucination.
4. **Generate (`src/agent.py`)** — Gemini (`gemini-3.5-flash-lite`) answers strictly from the verified excerpts only.

---

## ⚖️ Why Hybrid Search? (Real Experiment)

When I asked **`"What mobile phone or iPhone experience do I have?"`**, my resume never used the words *"mobile phone"* or *"iPhone"* — it said **iOS**, **Swift**, **SwiftUI**, and **Apple Developer Academy**.

<p align="center">
  <img src="assets/hybrid-search.gif" alt="BM25 vs Chroma vs Hybrid RRF Comparison" width="100%" />
</p>

### Live results across all 4 pipeline paths

| Test Question | LangGraph Trace | What Happened |
|---|---|---|
| `"What mobile phone or iPhone experience do I have?"` | `route → retrieve (6) → grade (3/6 kept) → generate` | BM25 missed it completely; Chroma ranked Apple Developer Academy & iOS #1/#2; the grader kept those plus the Languages chunk (for **Swift**) and dropped 3 unrelated chunks. |
| `"What did I find when reproducing MeshFlow?"` | `route → retrieve (4) → grade (3/4 kept) → generate` | BM25 and Chroma overlapped on 2 chunks; returned exact figures (`10⁻⁷` equivariance deviation, `0.030 vs. 0.157` Chamfer error). |
| `"Where did I work in Tokyo?"` | `route → retrieve (6) → grade (0/6 kept) → fallback` | Grader spotted Copenhagen, Detroit, Islamabad, and Singapore — **not Tokyo** — and blocked generation before the LLM could guess. |
| `"Hey!"` | `route → small_talk` | Regex router bypassed search, grading, and Gemini completely. |

---

## 🖥️ Streamlit Chat & Trace App

Launch the interactive web UI with `streamlit run app.py`:

| Tab / Control | What It Lets You Explore |
|---|---|
| **💬 Chat & Trace** | Full chat interface with clickable sample prompts and an expandable **Inspect RAG pipeline** panel under every answer showing the LangGraph node path and every `RELEVANT` / `FILTERED` chunk with the grader's reason. |
| **⚖️ Compare Search** | Side-by-side 3-column lab comparing **BM25**, **Chroma embeddings**, and **Hybrid RRF** on any query. |
| **🧭 How It Works** | Quick architectural overview right inside the app. |
| **Sidebar Controls** | Upload your own `.tex` / `.txt` / `.md` resume, toggle between **Gemini Cloud** and **Apple On-Device (100% Local)**, switch search modes (`Hybrid`, `BM25 only`, `Chroma only`), tune `top-k` and `BM25 vs. Chroma` weights, toggle the relevance grader ON/OFF, and check Chroma cache status. |

---

## 🍎 Gemini Cloud vs. Apple On-Device (100% Offline)

Because resumes are personal, I added a **100% offline macOS backend** powered by Apple's native **`FoundationModels`** framework (`src/apple_fm_cli.swift` + `src/apple_fm.py`) and Chroma's built-in local **`all-MiniLM-L6-v2` ONNX** embeddings (384-dim, zero PyTorch, zero API key).

- Compiles automatically via `swiftc` from Xcode Command Line Tools — **no full Xcode install required**.
- Uses Apple's **`DynamicGenerationSchema` Guided Generation** (no Xcode macro plugin needed) to grade chunks one at a time inside the on-device **4,096-token** context window.
- Stores local vectors in a separate Chroma collection (`resume_local_<hash>`) so Gemini and MiniLM vectors never collide.

| Question | Gemini Cloud (`gemini-3.5-flash-lite`) | Apple On-Device (`M4 Pro`, ~4.5–5.2s) |
|---|---|---|
| `"What mobile phone or iPhone experience do I have?"` | `3/6 kept` → detailed summary (Apple Developer Academy, Swift/SwiftUI) | `3/6 kept` → even caught **Flutter client shipped to iOS**! Concise answer. |
| `"What did I find when reproducing MeshFlow?"` | `3/4 kept` → `10⁻⁷`, `5× lower`, `0.030 vs. 0.157` | `3/4 kept` → exact same numbers (`10^-7`, `0.030 vs. 0.157`) |
| `"Where did I work in Tokyo?"` | `0/6 kept` → `fallback` (blocked before generation) | `1/6 kept` (1 false positive from ~3B grader) → **grounded generator still replied `"Don't know."`** |
| `"Hey!"` | `route → small_talk` | `route → small_talk` (`0.00s`) |

> **Cool RAG takeaway:** On `"Tokyo?"`, the smaller ~3B local grader let one chunk slip through, yet strict grounding in `generate` still stopped a hallucination — a real example of why production RAG uses **defense in depth**!

---

## 🚀 Quickstart

### 1. Clone and install
```bash
git clone https://github.com/fahadqaseem/resume-rag-agent.git
cd resume-rag-agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your Gemini API key
Get a free key from [Google AI Studio](https://aistudio.google.com/apikey), then create a `.env` file in the project root (already ignored by `.gitignore`):

```bash
echo 'GOOGLE_API_KEY="your-key-here"' > .env
```

*(Or paste the key directly into the Streamlit sidebar when running `app.py`. `GEMINI_API_KEY` also works.)*

### 3. Run the Streamlit app (recommended)
```bash
streamlit run app.py
```

### Or run the terminal chat
```bash
python main.py                      # Gemini Cloud API (uses data/resume.tex)
python main.py --apple              # 100% offline: Apple On-Device + local MiniLM ONNX
python main.py path/to/other.txt    # any .tex, .txt, or .md file
```

Each CLI turn prints the exact graph trace right above the answer:
```text
You: Where did I work in Tokyo?
[route → retrieve (6) → grade (0/6 kept) → fallback]
Agent: I couldn't find any relevant information in the resume to answer that question, so I skipped generating an answer to avoid guessing.
```

> **Privacy note on the free tier:** On Google AI Studio's free tier, prompts may be reviewed to improve Google products. If you adapt this for sensitive resumes, avoid committing `.env` or personal contact details to a public repository.

---

## 📁 Project Structure

```text
resume-rag-agent/
├── app.py                # Interactive Streamlit UI (Chat & Trace, Compare Search)
├── main.py               # Minimal terminal chat with execution trace
├── src/
│   ├── ingest.py         # LaTeX/text cleaning + RecursiveCharacterTextSplitter
│   ├── retriever.py      # BM25 + Chroma (Gemini or local MiniLM ONNX) + RRF EnsembleRetriever
│   ├── agent.py          # LangGraph Corrective RAG (Gemini or Apple On-Device)
│   ├── apple_fm.py       # Python bridge to Apple FoundationModels (auto-compiles Swift helper)
│   └── apple_fm_cli.swift# Native Swift 6 CLI using DynamicGenerationSchema guided generation
├── data/
│   └── resume.tex        # Sample resume
├── assets/
│   ├── hero-banner.png
│   ├── rag-pipeline.gif
│   └── hybrid-search.gif
└── requirements.txt
```

---

## 📚 RAG Concepts I Learned

| Concept | Role in This Project |
|---|---|
| **Chunking & Overlap** | Splitting into ~500-char chunks with 80-char overlap preserves context across boundaries (`src/ingest.py`). |
| **Sparse Retrieval (BM25)** | Fast keyword matching; excels on exact jargon and acronyms (`src/retriever.py`). |
| **Dense Retrieval (Embeddings)** | `models/gemini-embedding-001` vectors stored in **Chroma** capture meaning & synonyms (`iPhone` ↔ `iOS`). |
| **Hybrid Search & RRF** | `EnsembleRetriever` fuses incompatible BM25 and vector scores by rank instead of raw distance. |
| **Relevance Grading (Corrective RAG)** | Structured LLM check filters noisy chunks *before* generation and routes `0/k` matches to a safe fallback. |
| **Grounding** | System prompt strictly restricts answers to verified excerpts to prevent hallucinations. |
| **Conditional Edges (LangGraph)** | Explicit state graph branching between `small_talk`, `generate`, and `fallback`. |

---

## 🗺️ How the Project Evolved

- [x] **v1 — Minimal RAG:** LaTeX ingestion, chunking, BM25 retrieval, LangGraph `route → retrieve → generate`
- [x] **v2 — Gemini + Hybrid Search:** Switched to Gemini (`gemini-3.5-flash-lite`), added `models/gemini-embedding-001` + persisted Chroma DB + `EnsembleRetriever` (RRF)
- [x] **v3 — Corrective RAG + UI:** Added batched structured relevance **grader node** with safe `fallback` branch and the interactive **Streamlit** app with side-by-side retriever comparison
- [x] **v4 — 100% Offline Apple Silicon Mode:** Added native Swift `FoundationModels` bridge (`DynamicGenerationSchema` guided generation, no Xcode required) + offline `all-MiniLM-L6-v2` ONNX embeddings in Chroma, toggleable right in the Streamlit sidebar and `main.py --apple`

<div align="center">
  <sub>Built with curiosity to learn RAG end-to-end — feel free to fork it and swap in your own resume!</sub>
</div>
