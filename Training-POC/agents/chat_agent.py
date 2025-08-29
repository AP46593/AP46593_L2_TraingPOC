"""
Chat agent that
• keeps per-session memory with Ollama + LangChain,
• fetches YouTube transcripts on request,
• lists uploaded & transcript files,
• answers with RAG from a FAISS vector DB (citations included),
• else falls back to normal chat.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, TypedDict, Required, NotRequired

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings

from langchain.chains.qa_with_sources import load_qa_with_sources_chain
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables.config import RunnableConfig

from helpers.url_patterns import YOUTUBE_URL_RE
from tools.yt_api_call import fetch_youtube_transcript
from tools.list_reference_docs import list_reference_docs

#from langchain.vectorstores import FAISS

# ────────────────────────────────────────────────────────────
# 0.  Paths & embedding model
# ────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
VS_DIR     = BASE_DIR / "vector_store"          # created by chunk_and_index.py
_EMBEDDER  = OllamaEmbeddings(model="nomic-embed-text")

# ────────────────────────────────────────────────────────────
# Helper: load the vector store fresh each time we need it
# top k set to 8 by default, can be overridden
# ────────────────────────────────────────────────────────────
def _try_rag(question: str, k: int = 8) -> str | None:
    """Return an answer with sources or None if no relevant chunks."""
    faiss_bin = VS_DIR / "index.faiss"
    faiss_pkl = VS_DIR / "index.pkl"
    if not (faiss_bin.exists() and faiss_pkl.exists()):
        return None  # no index yet

    vstore = FAISS.load_local(
        str(VS_DIR),
        _EMBEDDER,
        allow_dangerous_deserialization=True,
    )
    retriever = vstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(question)
    if not docs:
        return None

    qa_chain = load_qa_with_sources_chain(
        ChatOllama(model="llama3:8B"), chain_type="refine"
    )
    resp = qa_chain({"input_documents": docs, "question": question})
    answer = resp["output_text"].strip()
    sources = {d.metadata.get("source", "unknown") for d in docs}
    cite = " • Sources: " + ", ".join(sorted(sources))
    return answer + "\n\n" + cite


# ────────────────────────────────────────────────────────────
# 1.  Vector store & retriever
# ────────────────────────────────────────────────────────────
VS_DIR   = BASE_DIR / "vector_store"
faiss_bin = VS_DIR / "index.faiss"
faiss_pkl = VS_DIR / "index.pkl"


# ────────────────────────────────────────────────────────────
# 1.  State schema shared with graph.py
# ────────────────────────────────────────────────────────────
class ChatState(TypedDict):
    question: Required[str]
    session_id: NotRequired[str]
    answer:     NotRequired[str]

# ────────────────────────────────────────────────────────────
# 2.  LLM + short-term memory for fallback chat
# ────────────────────────────────────────────────────────────
_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system",  "You are a helpful assistant. Answer concisely and accurately."),
        MessagesPlaceholder("history"),
        ("human",   "{question}")
    ]
)
_FALLBACK_LLM = ChatOllama(model="llama3:8B", temperature=0.7)
_FALLBACK_CHAIN = _PROMPT | _FALLBACK_LLM

_mem: Dict[str, InMemoryChatMessageHistory] = {}
def _history_for(sid: str) -> InMemoryChatMessageHistory:
    return _mem.setdefault(sid, InMemoryChatMessageHistory())

_CHAT_WITH_MEMORY = RunnableWithMessageHistory(
    _FALLBACK_CHAIN,
    _history_for,
    input_messages_key="question",
    history_messages_key="history",
)

# ────────────────────────────────────────────────────────────
# 3.  Graph node / router
# ────────────────────────────────────────────────────────────
def chat_router(state: ChatState) -> ChatState:
    question   = state["question"]
    session_id = state.get("session_id", "default-session")
    q_lower    = question.lower()

    def _make(ans: str) -> ChatState:
        return {"question": question, "session_id": session_id, "answer": ans}

    # 0️⃣  list reference docs
    if any(k in q_lower for k in ["reference", "docs", "documents", "files"]) and \
       any(k in q_lower for k in ["loaded", "available", "uploaded", "present", "list"]):
        return _make(list_reference_docs(""))

    # 1️⃣  YouTube transcript request with URL
    if "transcript" in q_lower and (m := YOUTUBE_URL_RE.search(question)):
        try:
            path = fetch_youtube_transcript(m.group(0))
            return _make(f"Transcript saved as `{Path(path).name}` in the transcripts folder.")
        except Exception as exc:
            return _make(f"Sorry, I couldn't fetch the transcript: {exc}")

    # 2️⃣  Asked for transcript but no URL
    if "transcript" in q_lower and "youtube" in q_lower:
        return _make("Sure — please paste the YouTube URL you want a transcript for.")

    # 3️⃣  RAG retrieval (always up-to-date)
    rag_answer = _try_rag(question)
    if rag_answer:
        return _make(rag_answer)

    # 4️⃣  fallback to plain chat
    cfg: RunnableConfig = {"configurable": {"session_id": session_id}}
    reply = _CHAT_WITH_MEMORY.invoke({"question": question}, config=cfg)
    return _make(reply.content)
