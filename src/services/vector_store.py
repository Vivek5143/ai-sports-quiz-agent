"""ChromaDB vector store for sports knowledge retrieval."""

from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb.config import Settings

from src.config import CHROMA_DIR, COLLECTION_NAME, TOP_K_CHUNKS
from src.services.embeddings import embed_query
from src.utils.helpers import normalize_sport

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Persistent ChromaDB wrapper with sport-aware retrieval."""

    def __init__(self) -> None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def document_count(self) -> int:
        return self.collection.count()

    def retrieve(
        self,
        query: str,
        sport: str,
        top_k: int = TOP_K_CHUNKS,
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant chunks, prioritizing the selected sport.

        Returns list of dicts with keys: text, metadata, distance.
        """
        if self.collection.count() == 0:
            logger.warning("ChromaDB collection is empty. Run scripts/ingest_data.py.")
            return []

        sport_norm = normalize_sport(sport)
        logger.info("Retrieving top %d chunks for sport=%s", top_k, sport)

        try:
            query_embedding = embed_query(query)

            # Filter by sport metadata when possible
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where={"sport": sport_norm},
            )
            documents = self._parse_results(results)

            # Fallback: query without filter if sport filter returns nothing
            if not documents:
                logger.info(
                    "No sport-filtered results; falling back to unfiltered query."
                )
                results = self.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                )
                documents = self._parse_results(results)

            logger.info("Retrieved %d document chunks from ChromaDB", len(documents))
            return documents

        except Exception as exc:
            logger.error("ChromaDB retrieval failed: %s", exc)
            return []

    @staticmethod
    def _parse_results(results: dict[str, Any]) -> list[dict[str, Any]]:
        documents: list[dict[str, Any]] = []
        if not results or not results.get("documents"):
            return documents

        docs = results["documents"][0]
        metas = results.get("metadatas", [[{}]])[0]
        distances = results.get("distances", [[None]])[0]

        for text, meta, dist in zip(docs, metas, distances):
            documents.append(
                {
                    "text": text,
                    "metadata": meta or {},
                    "distance": dist,
                }
            )
        return documents

    def format_context(self, documents: list[dict[str, Any]]) -> str:
        """Format retrieved documents into prompt context."""
        if not documents:
            return "No knowledge base context available."

        parts = []
        for i, doc in enumerate(documents, start=1):
            meta = doc.get("metadata", {})
            sport = meta.get("sport", "unknown")
            category = meta.get("category", "general")
            source = meta.get("source", "knowledge_base")
            parts.append(
                f"[KB Chunk {i} | sport={sport} | category={category} | source={source}]\n"
                f"{doc['text']}"
            )
        return "\n\n".join(parts)


def get_vector_store() -> VectorStoreService:
    """Return a VectorStoreService instance."""
    return VectorStoreService()
