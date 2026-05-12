"""
NEXUS AI — Long-Term Memory (ChromaDB Vector Store)
Persistent semantic memory using ChromaDB with sentence-transformers embeddings.
Stores and retrieves contextually relevant past interactions.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from loguru import logger

from backend.config import get_settings

settings = get_settings()

# Lazy-loaded globals
_chroma_client = None
_collection = None

COLLECTION_NAME = "nexus_memory"


def _get_collection():
    """
    Lazily initialize ChromaDB client and collection.
    Uses the built-in sentence-transformer embedding function (all-MiniLM-L6-v2, ~22MB, CPU).
    """
    global _chroma_client, _collection
    if _collection is not None:
        return _collection

    try:
        import chromadb
        from chromadb.utils import embedding_functions

        _chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)

        # all-MiniLM-L6-v2 is a tiny (~22 MB) CPU embedding model — ideal for 16 GB RAM
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2",
            device="cpu",
        )

        _collection = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB collection '{COLLECTION_NAME}' ready "
            f"({_collection.count()} documents)"
        )
    except Exception as exc:
        logger.error(f"Failed to initialize ChromaDB: {exc}")
        _collection = None

    return _collection


def store(session_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> str:
    """
    Store a text chunk into long-term memory.

    Args:
        session_id: The conversation session identifier.
        text: The text content to embed and store.
        metadata: Optional metadata dictionary.

    Returns:
        The generated document ID.
    """
    collection = _get_collection()
    if collection is None:
        logger.warning("ChromaDB not available — skipping memory store")
        return ""

    doc_id = str(uuid.uuid4())
    meta = {
        "session_id": session_id,
        "timestamp": datetime.utcnow().isoformat(),
        **(metadata or {}),
    }

    try:
        collection.add(
            documents=[text],
            metadatas=[meta],
            ids=[doc_id],
        )
        logger.debug(f"LTM stored [{doc_id[:8]}…] session={session_id}")
    except Exception as exc:
        logger.error(f"LTM store failed: {exc}")
        return ""

    return doc_id


def search(query: str, n_results: int = 5, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Semantic search across stored memories.

    Args:
        query: Natural language search query.
        n_results: Maximum number of results to return.
        session_id: Optional filter by session.

    Returns:
        List of dicts with keys: id, content, metadata, score.
    """
    collection = _get_collection()
    if collection is None:
        logger.warning("ChromaDB not available — returning empty search")
        return []

    try:
        where_filter = {"session_id": session_id} if session_id else None
        results = collection.query(
            query_texts=[query],
            n_results=min(n_results, collection.count() or 1),
            where=where_filter if where_filter else None,
        )

        items: List[Dict[str, Any]] = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"][0]):
                items.append({
                    "id": results["ids"][0][i] if results["ids"] else "",
                    "content": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": results["distances"][0][i] if results["distances"] else 0.0,
                })
        return items

    except Exception as exc:
        logger.error(f"LTM search failed: {exc}")
        return []


def get_recent(n: int = 10) -> List[Dict[str, Any]]:
    """Retrieve the N most recently stored memories (by timestamp)."""
    collection = _get_collection()
    if collection is None or collection.count() == 0:
        return []

    try:
        # ChromaDB doesn't natively sort by metadata timestamp,
        # so we fetch a larger batch and sort client-side.
        count = min(n * 3, collection.count())
        results = collection.get(
            limit=count,
            include=["documents", "metadatas"],
        )

        items = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"]):
                items.append({
                    "id": results["ids"][i],
                    "content": doc,
                    "metadata": results["metadatas"][i] if results["metadatas"] else {},
                })

        # Sort by timestamp descending
        items.sort(
            key=lambda x: x.get("metadata", {}).get("timestamp", ""),
            reverse=True,
        )
        return items[:n]

    except Exception as exc:
        logger.error(f"LTM get_recent failed: {exc}")
        return []


def clear_session(session_id: str) -> int:
    """Delete all memories belonging to a specific session."""
    collection = _get_collection()
    if collection is None:
        return 0

    try:
        results = collection.get(
            where={"session_id": session_id},
            include=[],
        )
        if results and results["ids"]:
            collection.delete(ids=results["ids"])
            logger.info(f"LTM cleared {len(results['ids'])} docs for session {session_id}")
            return len(results["ids"])
        return 0
    except Exception as exc:
        logger.error(f"LTM clear failed: {exc}")
        return 0


def total_count() -> int:
    """Return total number of stored memory documents."""
    collection = _get_collection()
    if collection is None:
        return 0
    try:
        return collection.count()
    except Exception:
        return 0


def is_connected() -> bool:
    """Check if ChromaDB is available."""
    return _get_collection() is not None
