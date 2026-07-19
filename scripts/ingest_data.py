"""Ingest sports knowledge documents into ChromaDB."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME, DATA_DIR, EMBEDDING_MODEL
from src.utils.helpers import normalize_sport, setup_logging

logger = logging.getLogger(__name__)


def load_documents(data_dir: Path) -> list[dict]:
    """Load all .txt files from the data directory."""
    documents = []
    if not data_dir.exists():
        logger.error("Data directory not found: %s", data_dir)
        return documents

    for file_path in sorted(data_dir.glob("*.txt")):
        sport_name = file_path.stem.capitalize()
        if sport_name.lower() == "football":
            sport_name = "Football"
        text = file_path.read_text(encoding="utf-8")
        documents.append(
            {
                "text": text,
                "metadata": {
                    "sport": normalize_sport(sport_name),
                    "source": file_path.name,
                    "category": "general",
                },
            }
        )
        logger.info("Loaded %s (%d chars)", file_path.name, len(text))

    return documents


def split_documents(documents: list[dict]) -> list[dict]:
    """Split documents into chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict] = []
    for doc in documents:
        text = doc["text"]
        base_meta = doc["metadata"]
        splits = splitter.split_text(text)
        for i, chunk in enumerate(splits):
            category = _infer_category(chunk)
            meta = {
                **base_meta,
                "category": category,
                "chunk_index": i,
            }
            chunks.append({"text": chunk, "metadata": meta})

    logger.info("Created %d chunks from %d documents", len(chunks), len(documents))
    return chunks


def _infer_category(text: str) -> str:
    """Infer category from section headers or keywords."""
    lower = text.lower()
    if "history" in lower[:80]:
        return "history"
    if "rules" in lower[:80]:
        return "rules"
    if "tournament" in lower or "league" in lower or "cup" in lower:
        return "tournaments"
    if "record" in lower:
        return "records"
    if "player" in lower or "legend" in lower:
        return "players"
    if "team" in lower or "club" in lower or "franchise" in lower:
        return "teams"
    return "general"


def ingest(reset: bool = False) -> None:
    """Main ingestion pipeline."""
    import chromadb
    from chromadb.config import Settings

    from src.services.embeddings import embed_texts

    setup_logging()
    logger.info("Starting ingestion into %s", CHROMA_DIR)

    documents = load_documents(DATA_DIR)
    if not documents:
        logger.error("No documents found in %s", DATA_DIR)
        sys.exit(1)

    chunks = split_documents(documents)
    if not chunks:
        logger.error("No chunks created.")
        sys.exit(1)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            logger.info("Deleted existing collection: %s", COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    logger.info("Generating embeddings for %d chunks using %s...", len(texts), EMBEDDING_MODEL)
    embeddings = embed_texts(texts)

    # Upsert in batches
    batch_size = 50
    for start in range(0, len(texts), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=texts[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end],
        )
        logger.info("Upserted chunks %d–%d", start, min(end, len(texts)) - 1)

    logger.info(
        "Ingestion complete. Collection '%s' contains %d documents.",
        COLLECTION_NAME,
        collection.count(),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest sports knowledge into ChromaDB")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing collection before ingesting",
    )
    args = parser.parse_args()
    ingest(reset=args.reset)
