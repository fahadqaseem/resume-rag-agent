"""Step 4: Corrective RAG LangGraph agent.

START -> route -> retrieve -> grade -> generate -> END
           \\                     \\-> fallback -> END   (0 relevant chunks)
            \\-> small_talk -> END                       (greetings / thanks)
"""
import re
from typing import List, TypedDict
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

GENERATE_INSTRUCTIONS = (
    "Answer the question using ONLY the verified resume excerpts provided. "
    "Accept natural synonyms and abbreviations when matching the question to the excerpts. "
    "Be concise and accurate. If the answer is genuinely not supported by the excerpts, say you don't know."
)

GENERATE_PROMPT = GENERATE_INSTRUCTIONS + "\n\nContext:\n{context}\n\nQuestion: {question}"

GRADE_PROMPT = (
    "You are a strict relevance grader for a resume RAG pipeline.\n"
    "For EACH numbered excerpt below, decide whether it contains information that helps "
    "answer the user's question (even indirectly or using synonyms like iOS for mobile/iPhone).\n"
    "Mark relevant=False for excerpts that are unrelated to the question.\n"
    "Keep each reason short (under 15 words).\n\n"
    "Question: {question}\n\nExcerpts:\n{excerpts}"
)


class ChunkGrade(BaseModel):
    index: int = Field(description="0-based excerpt index.")
    relevant: bool = Field(description="True if this excerpt helps answer the question.")
    reason: str = Field(description="Brief reason for the relevance decision.")


class RelevanceGrades(BaseModel):
    grades: List[ChunkGrade]


class State(TypedDict):
    question: str
    needs_search: bool
    docs: List[Document]
    graded_docs: List[dict]
    relevant_docs: List[Document]
    answer: str
    steps: List[str]


def _extract_text(content) -> str:
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def build_agent(retriever, model: str = "gemini-3.5-flash-lite",
                enable_grader: bool = True, backend: str = "gemini"):
    """Compile the Corrective RAG LangGraph agent.

    backend:
      - "gemini": Google Gemini cloud API (`model`)
      - "apple":  Apple on-device Foundation Model via `src/apple_fm.py`
    """
    def _llm():
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model)

    def route(state: State):
        small_talk = bool(
            re.fullmatch(r"\s*(hi|hello|hey|thanks|thank you|yo|sup)[!. ]*", state["question"].lower())
        )
        return {
            "needs_search": not small_talk,
            "docs": [],
            "graded_docs": [],
            "relevant_docs": [],
            "steps": ["route"],
        }

    def small_talk_reply(state: State):
        return {
            "answer": "Hi! Ask me anything about the resume.",
            "steps": state["steps"] + ["small_talk"],
        }

    def retrieve(state: State):
        docs = retriever.invoke(state["question"])
        return {
            "docs": docs,
            "steps": state["steps"] + [f"retrieve ({len(docs)})"],
        }

    def grade(state: State):
        docs = state["docs"]
        if not docs:
            return {"graded_docs": [], "relevant_docs": [], "steps": state["steps"] + ["grade (0/0)"]}

        if not enable_grader:
            graded = [
                {
                    "content": d.page_content,
                    "source": d.metadata.get("source", "resume"),
                    "relevant": True,
                    "reason": "Grader disabled; passed through directly.",
                }
                for d in docs
            ]
            return {
                "graded_docs": graded,
                "relevant_docs": docs,
                "steps": state["steps"] + [f"grade skipped ({len(docs)}/{len(docs)})"],
            }

        try:
            graded = []
            relevant_docs = []
            if backend == "apple":
                # Grade one chunk at a time to stay inside the 4,096-token on-device window
                from src import apple_fm
                for d in docs:
                    is_rel, reason = apple_fm.grade_chunk(state["question"], d.page_content)
                    graded.append({
                        "content": d.page_content,
                        "source": d.metadata.get("source", "resume"),
                        "relevant": is_rel,
                        "reason": reason,
                    })
                    if is_rel:
                        relevant_docs.append(d)
            else:
                excerpts = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs))
                prompt = GRADE_PROMPT.format(question=state["question"], excerpts=excerpts)
                result = _llm().with_structured_output(RelevanceGrades).invoke(prompt)
                by_idx = {g.index: g for g in result.grades}
                for i, d in enumerate(docs):
                    g = by_idx.get(i)
                    is_rel = bool(g.relevant) if g is not None else False
                    reason = g.reason if g is not None else "Not marked relevant by grader."
                    graded.append({
                        "content": d.page_content,
                        "source": d.metadata.get("source", "resume"),
                        "relevant": is_rel,
                        "reason": reason,
                    })
                    if is_rel:
                        relevant_docs.append(d)
            step_label = f"grade ({len(relevant_docs)}/{len(docs)} kept)"
        except Exception as e:
            # Fail open so a transient grader error doesn't drop valid context
            graded = [
                {
                    "content": d.page_content,
                    "source": d.metadata.get("source", "resume"),
                    "relevant": True,
                    "reason": f"Grader unavailable ({type(e).__name__}); kept chunk.",
                }
                for d in docs
            ]
            relevant_docs = docs
            step_label = f"grade fallback ({len(docs)}/{len(docs)})"

        return {
            "graded_docs": graded,
            "relevant_docs": relevant_docs,
            "steps": state["steps"] + [step_label],
        }

    def fallback(state: State):
        return {
            "answer": (
                "I couldn't find any relevant information in the resume to answer that question, "
                "so I skipped generating an answer to avoid guessing."
            ),
            "steps": state["steps"] + ["fallback"],
        }

    def generate(state: State):
        context = "\n\n".join(d.page_content for d in state["relevant_docs"])
        try:
            if backend == "apple":
                from src import apple_fm
                user_prompt = f"Context:\n{context}\n\nQuestion: {state['question']}"
                answer = apple_fm.generate(GENERATE_INSTRUCTIONS, user_prompt)
            else:
                prompt = GENERATE_PROMPT.format(context=context, question=state["question"])
                content = _llm().invoke(prompt).content
                answer = _extract_text(content)
        except Exception as e:
            answer = f"[LLM unavailable: {type(e).__name__}: {e}] Retrieved context:\n{context[:600]}"
        return {
            "answer": answer,
            "steps": state["steps"] + ["generate"],
        }

    g = StateGraph(State)
    g.add_node("route", route)
    g.add_node("small_talk", small_talk_reply)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("fallback", fallback)
    g.add_node("generate", generate)

    g.add_edge(START, "route")
    g.add_conditional_edges(
        "route",
        lambda s: "retrieve" if s["needs_search"] else "small_talk",
        {"retrieve": "retrieve", "small_talk": "small_talk"},
    )
    g.add_edge("small_talk", END)
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade",
        lambda s: "generate" if s["relevant_docs"] else "fallback",
        {"generate": "generate", "fallback": "fallback"},
    )
    g.add_edge("fallback", END)
    g.add_edge("generate", END)
    return g.compile()
