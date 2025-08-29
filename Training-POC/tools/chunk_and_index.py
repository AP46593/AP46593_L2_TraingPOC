# tools/chunk_and_index.py
from __future__ import annotations
from pathlib import Path
from typing import List

import faiss
from langchain.tools import tool
from langchain.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredFileLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document  # for manually-created docs

# ────────────────────────────────────────────────────────────
# Configuration & paths
# ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
VS_DIR = BASE_DIR / "vector_store"
VS_DIR.mkdir(exist_ok=True)

# chunk size & overlap

_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=512)
_EMBEDDER = OllamaEmbeddings(model="nomic-embed-text")


def _load(path: Path):
    """
    Load supported files into a list[Document].
    • .txt  — read with UTF-8 ignoring undecodable bytes.
    • .pdf  — PyPDFLoader
    • .docx/.doc — Docx2txtLoader
    • else  — UnstructuredFileLoader fallback
    """
    ext = path.suffix.lower()
    if ext == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")
        return [Document(page_content=text, metadata={})]
    if ext == ".pdf":
        return PyPDFLoader(str(path)).load()
    if ext in {".docx", ".doc"}:
        return Docx2txtLoader(str(path)).load()
    return UnstructuredFileLoader(str(path)).load()


@tool
def chunk_and_index(file_path: str) -> str:
    """
    Ingest the given file (txt/pdf/docx) into the FAISS index.
    Splits into ~1 KB chunks, embeds, and appends to the on-disk store.
    Returns how many chunks were added.
    """
    path = Path(file_path)
    if not path.exists():
        raise RuntimeError(f"File not found: {file_path}")

    # 1️⃣ Load & split
    docs = _load(path)
    for d in docs:
        d.metadata["source"] = path.name

    docs = _SPLITTER.split_documents(docs)
    for d in docs:
        d.metadata["source"] = path.name

    # 2️⃣ Create or update vector store
    faiss_bin = VS_DIR / "index.faiss"
    faiss_pkl = VS_DIR / "index.pkl"

    if not (faiss_bin.exists() and faiss_pkl.exists()):
        # first time → build index from these docs
        index = FAISS.from_documents(docs, _EMBEDDER)
    else:
        index = FAISS.load_local(
            str(VS_DIR), _EMBEDDER, allow_dangerous_deserialization=True
        )
        index.add_documents(docs)

    index.save_local(str(VS_DIR))
    return f"{len(docs)} chunks added to vector DB."
