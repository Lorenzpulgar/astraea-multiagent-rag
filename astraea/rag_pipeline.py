"""
================================================================================
 🌐 Astraea-RAG | rag_pipeline.py — FAISS Vector Store + Retrieval
================================================================================
 Author : Lorenz Pulgar  |  github.com/Lorenzpulgar
 License: MIT

 Supports:
   ‣ Loading .txt / .md documents from a 'knowledge/' folder
   ‣ Chunking with configurable overlap
   ‣ FAISS index (no server required — fully in-process)
   ‣ HuggingFace sentence-transformers for embeddings (offline-capable)
================================================================================
"""

from __future__ import annotations
import os
import glob
import warnings
from typing import List

# Silence common torchvision/torch DLL warnings on Windows
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Lazy imports — only load heavy libraries when first called
_index = None
_chunks: List[str] = []


def _load_documents(knowledge_dir: str = "knowledge") -> List[str]:
    """Reads all .txt and .md files from the knowledge directory."""
    docs = []
    patterns = [
        os.path.join(knowledge_dir, "**", "*.txt"),
        os.path.join(knowledge_dir, "**", "*.md"),
    ]
    for pattern in patterns:
        for path in glob.glob(pattern, recursive=True):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    docs.append(f.read())
                print(f"[RAG] Loaded: {path}")
            except Exception as e:
                print(f"[RAG] Skipped {path}: {e}")
    return docs


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """Splits text into overlapping character-level chunks."""
    chunks = []
    start  = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def _build_faiss_index(chunks: List[str]):
    """Builds an in-memory FAISS index from text chunks using sentence-transformers."""
    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer

        print("[RAG] Encoding documents with sentence-transformers…")
        encoder    = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = encoder.encode(chunks, show_progress_bar=False, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype="float32")

        dim   = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)   # Inner-product (cosine when normalised)
        index.add(embeddings)

        print(f"[RAG] FAISS index built: {len(chunks)} chunks, dim={dim}")
        return index, encoder

    except ImportError:
        print("[RAG] ⚠️  faiss-cpu or sentence-transformers not installed — using keyword fallback.")
        return None, None


def _keyword_retrieve(query: str, chunks: List[str], top_k: int = 3) -> List[str]:
    """Simple TF-IDF-style keyword fallback when FAISS is unavailable."""
    query_words = set(query.lower().split())
    scored = []
    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        score = len(query_words & chunk_words)
        scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


# Module-level state
_faiss_index  = None
_encoder      = None
_chunks_store: List[str] = []
_initialized  = False


def _initialize(knowledge_dir: str = "knowledge") -> None:
    global _faiss_index, _encoder, _chunks_store, _initialized
    if _initialized:
        return

    docs   = _load_documents(knowledge_dir)
    if not docs:
        print(f"[RAG] ⚠️  No documents found in '{knowledge_dir}/' — "
              "create .txt or .md files there.")
        _initialized = True
        return

    chunks = []
    for doc in docs:
        chunks.extend(_chunk_text(doc))

    _chunks_store = chunks
    _faiss_index, _encoder = _build_faiss_index(chunks)
    _initialized = True


def retrieve_context(query: str, top_k: int = 3, knowledge_dir: str = "knowledge") -> str:
    """
    Public API — returns a formatted string of the top-k most relevant chunks.
    Called by the RAG worker node in agent_graph.py.
    """
    _initialize(knowledge_dir)

    if not _chunks_store:
        return "No knowledge base documents found."

    if _faiss_index is not None and _encoder is not None:
        import numpy as np
        q_vec = _encoder.encode([query], normalize_embeddings=True)
        q_vec = np.array(q_vec, dtype="float32")
        _, indices = _faiss_index.search(q_vec, top_k)
        results = [_chunks_store[i] for i in indices[0] if i < len(_chunks_store)]
    else:
        results = _keyword_retrieve(query, _chunks_store, top_k)

    return "\n\n---\n\n".join(results)
