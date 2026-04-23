import os
import traceback

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from tavily import TavilyClient

from .config import FALLBACK_PHRASE
from .retrieval import get_retriever

from chat.models import ChatHistory


# ---------------------------------------------------
# API KEYS
# ---------------------------------------------------

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

_llm = None
_tavily_client = None


# ---------------------------------------------------
# PROMPT
# ---------------------------------------------------

prompt = ChatPromptTemplate.from_template(
    """You are a university assistant.

Use:
1. Previous conversation (if relevant)
2. Provided knowledge base

Rules:
- Answer clearly in 3–5 sentences
- Prefer knowledge base over memory
- Do not hallucinate
- If answer not found, say:
"I'm sorry, I could not find that information in the university guidelines."

<context>
{context}
</context>

Question: {input}
"""
)


# ---------------------------------------------------
# LLM (FIXED: reuse instance)
# ---------------------------------------------------

def get_llm():
    global _llm

    if _llm is not None:
        return _llm

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")

    _llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0.3,
        max_tokens=500,
    )

    return _llm


# ---------------------------------------------------
# Tavily (FIXED: no fake fallback key)
# ---------------------------------------------------

def get_tavily_client():
    global _tavily_client

    if _tavily_client is not None:
        return _tavily_client

    if not TAVILY_API_KEY:
        return None

    _tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
    return _tavily_client


def web_search_fallback(question: str):
    client = get_tavily_client()

    if client is None:
        return "Web search not configured.", []

    try:
        resp = client.search(
            query=question,
            search_depth="basic",
            max_results=5,
            include_answer=True,
        )
    except Exception as e:
        return f"Web search error: {e}", []

    answer = resp.get("answer", "No clear answer found.")

    sources = [
        r.get("url")
        for r in resp.get("results", [])
        if isinstance(r, dict) and r.get("url")
    ]

    return answer, sources


# ---------------------------------------------------
# CHAT MEMORY (SAFE)
# ---------------------------------------------------

def get_chat_history(limit=3):
    try:
        history = ChatHistory.objects.order_by('-created_at')[:limit]

        if not history:
            return ""

        return "\n".join([
            f"User: {h.user_query}\nAssistant: {h.bot_response}"
            for h in reversed(history)
        ])

    except Exception:
        # DB should not crash your AI
        return ""


# ---------------------------------------------------
# MAIN RAG FUNCTION (FIXED)
# ---------------------------------------------------

def answer_question(question: str) -> dict:
    try:
        retriever = get_retriever()

        docs = retriever.invoke(question) if retriever else []

        # -------------------------
        # PDF CONTEXT
        # -------------------------
        pdf_context = "\n\n".join(
            d.page_content for d in docs if hasattr(d, "page_content")
        )

        pdf_sources = []
        for d in docs:
            if hasattr(d, "metadata"):
                src = d.metadata.get("source", "unknown")
                page = d.metadata.get("page", "?")
                pdf_sources.append(f"{src} (page {page})")

        # -------------------------
        # MEMORY CONTEXT
        # -------------------------
        chat_context = get_chat_history()

        # -------------------------
        # FINAL CONTEXT
        # -------------------------
        final_context = f"""
Previous Conversation:
{chat_context}

Knowledge Base:
{pdf_context}
"""

        # -------------------------
        # LLM CALL
        # -------------------------
        llm = get_llm()

        formatted_prompt = prompt.invoke({
            "context": final_context,
            "input": question
        })

        result = llm.invoke(formatted_prompt)

        # 🔥 SAFETY CHECK
        if not hasattr(result, "content"):
            raise ValueError("Invalid LLM response")

        answer = result.content.strip()

        # -------------------------
        # FALLBACK LOGIC
        # -------------------------
        from_web = False
        web_sources = []

        if not docs or (FALLBACK_PHRASE and FALLBACK_PHRASE in answer):
            from_web = True

            web_answer, web_sources = web_search_fallback(question)

            answer = f"{web_answer}\n\n(Note: This answer is from web search.)"

        # -------------------------
        # FINAL RESPONSE
        # -------------------------
        return {
            "answer": answer,
            "pdf_sources": pdf_sources,
            "web_sources": web_sources,
            "from_web": from_web,
        }

    except Exception as e:
        traceback.print_exc()

        return {
            "answer": "Internal error occurred.",
            "pdf_sources": [],
            "web_sources": [],
            "from_web": False,
            "error": str(e)
        }