"""Step 4: LangGraph agent  START -> route -> (retrieve) -> generate -> END."""
import re
from typing import List, TypedDict
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

PROMPT = ("Answer using ONLY the context. If the answer is not there, say you don't know.\n\n"
          "Context:\n{context}\n\nQuestion: {question}")


class State(TypedDict):
    question: str
    needs_search: bool
    docs: List[Document]
    answer: str


def build_agent(retriever, model: str = "gemini-3.5-flash-lite"):
    def route(state: State):
        small_talk = re.fullmatch(r"\s*(hi|hello|hey|thanks|thank you)[!. ]*", state["question"].lower())
        return {"needs_search": not small_talk}

    def retrieve(state: State):
        return {"docs": retriever.invoke(state["question"])}

    def generate(state: State):
        if not state["needs_search"]:
            return {"answer": "Hi! Ask me anything about the resume."}
        context = "\n\n".join(d.page_content for d in state["docs"])
        prompt = PROMPT.format(context=context, question=state["question"])
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            content = ChatGoogleGenerativeAI(model=model).invoke(prompt).content
            if isinstance(content, list):
                content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
            return {"answer": content}
        except Exception as e:  # no Gemini key or API error: show the retrieved context instead
            return {"answer": f"[LLM unavailable: {type(e).__name__}: {e}] Retrieved context:\n{context[:600]}"}

    g = StateGraph(State)
    g.add_node("route", route)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", lambda s: "retrieve" if s["needs_search"] else "generate",
                            {"retrieve": "retrieve", "generate": "generate"})
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()
