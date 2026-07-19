"""Central configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


# ============================================================================
# Project Paths
# ============================================================================

# config.py is located at:
# project_root/src/config.py
#
# Therefore parent.parent gives us project_root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

COLLECTION_NAME = "sports_knowledge"


# ============================================================================
# Environment Variables
# ============================================================================

# Explicitly locate the .env file in the project root.
ENV_FILE = PROJECT_ROOT / ".env"

# Load variables from the exact .env file.
# override=True ensures .env values override empty/existing environment values.
load_dotenv(
    dotenv_path=str(ENV_FILE),
    override=True,
)


# ============================================================================
# LLM Configuration
# ============================================================================

LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER",
    "groq",
).strip().lower()


GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
    "",
).strip()


GOOGLE_API_KEY = os.getenv(
    "GOOGLE_API_KEY",
    "",
).strip()


LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "llama-3.3-70b-versatile",
).strip()


GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.0-flash",
).strip()


# ============================================================================
# Embeddings
# ============================================================================

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2",
).strip()


# ============================================================================
# Web Search
# ============================================================================

TAVILY_API_KEY = os.getenv(
    "TAVILY_API_KEY",
    "",
).strip()


# ============================================================================
# Retrieval Configuration
# ============================================================================

TOP_K_CHUNKS = int(
    os.getenv(
        "TOP_K_CHUNKS",
        "6",
    )
)


CHUNK_SIZE = int(
    os.getenv(
        "CHUNK_SIZE",
        "500",
    )
)


CHUNK_OVERLAP = int(
    os.getenv(
        "CHUNK_OVERLAP",
        "50",
    )
)


# ============================================================================
# Generation Configuration
# ============================================================================

LLM_TEMPERATURE = float(
    os.getenv(
        "LLM_TEMPERATURE",
        "0.7",
    )
)


MAX_GENERATION_RETRIES = int(
    os.getenv(
        "MAX_GENERATION_RETRIES",
        "2",
    )
)


# ============================================================================
# Supported Sports
# ============================================================================

SPORTS = [
    "Cricket",
    "Football",
    "Tennis",
    "Badminton",
    "Basketball",
]


# ============================================================================
# Difficulty Levels
# ============================================================================

DIFFICULTIES = [
    "Easy",
    "Medium",
    "Hard",
]


# ============================================================================
# Number of Questions
# ============================================================================

QUESTION_COUNTS = [
    4,
    5,
]


# ============================================================================
# Freshness Detection
# ============================================================================

FRESHNESS_KEYWORDS = [
    "latest",
    "recent",
    "current",
    "this year",
    "newest",
    "reigning champion",
    "2024",
    "2025",
    "2026",
    "today",
    "now",
    "ongoing",
]


# ============================================================================
# LLM Configuration Helpers
# ============================================================================


def get_llm_api_key() -> str:
    """
    Return the API key associated with the configured LLM provider.
    """

    if LLM_PROVIDER == "google":
        return GOOGLE_API_KEY

    if LLM_PROVIDER == "groq":
        return GROQ_API_KEY

    return ""


def validate_llm_config() -> tuple[bool, str]:
    """
    Validate the configured LLM provider and its API key.

    Returns:
        tuple:
            (True, "") when configuration is valid.

            (False, error_message) when configuration is invalid.
    """

    # Validate provider
    if LLM_PROVIDER not in ("groq", "google"):

        return (
            False,
            f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. "
            "Set LLM_PROVIDER=groq or LLM_PROVIDER=google "
            "in your .env file.",
        )

    # Retrieve appropriate API key
    api_key = get_llm_api_key()

    # Validate API key
    if not api_key:

        if LLM_PROVIDER == "google":

            return (
                False,
                "GOOGLE_API_KEY is missing. "
                "Add GOOGLE_API_KEY to your .env file.",
            )

        return (
            False,
            "GROQ_API_KEY is missing. "
            "Add GROQ_API_KEY to your .env file.",
        )

    return True, ""