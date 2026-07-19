"""Tavily web search integration with graceful fallback."""

from __future__ import annotations

import logging
import re
from typing import Any

from src.config import FRESHNESS_KEYWORDS, TAVILY_API_KEY

logger = logging.getLogger(__name__)


class WebSearchService:
    """Web search via Tavily API with optional fallback behavior."""

    def __init__(self, api_key: str = TAVILY_API_KEY) -> None:
        self.api_key = api_key
        self._client: Any = None
        self.available = bool(api_key)

        if self.available:
            try:
                from tavily import TavilyClient

                self._client = TavilyClient(api_key=api_key)
            except ImportError:
                logger.warning("tavily-python not installed; web search disabled.")
                self.available = False
            except Exception as exc:
                logger.warning("Failed to initialize Tavily client: %s", exc)
                self.available = False

    @staticmethod
    def needs_fresh_info(query: str, difficulty: str = "") -> bool:
        """Determine if web search should supplement knowledge base retrieval."""
        combined = f"{query} {difficulty}".lower()
        if any(keyword in combined for keyword in FRESHNESS_KEYWORDS):
            return True
        # Medium/Hard quizzes benefit from occasional fresh context
        if difficulty.lower() in ("medium", "hard"):
            return True
        return False

    def build_search_query(self, sport: str, difficulty: str) -> str:
        """Build a search query for recent sports information."""
        return (
            f"{sport} sports facts records champions tournaments "
            f"{difficulty} difficulty recent history"
        )

    def search(self, query: str, max_results: int = 5) -> tuple[list[dict[str, str]], str]:
        """
        Perform web search and return cleaned results plus status message.

        Returns:
            (results, status_message) where status_message is empty on success.
        """
        if not self.available or not self._client:
            msg = "Web search unavailable (TAVILY_API_KEY not configured)."
            logger.info(msg)
            return [], msg

        try:
            logger.info("Performing web search: %s", query)
            response = self._client.search(
                query=query,
                search_depth="basic",
                max_results=max_results,
            )
            raw_results = response.get("results", [])
            cleaned = []
            for item in raw_results:
                title = item.get("title", "").strip()
                content = item.get("content", "").strip()
                url = item.get("url", "").strip()
                if content:
                    cleaned.append(
                        {
                            "title": title,
                            "content": self._clean_text(content),
                            "url": url,
                        }
                    )
            logger.info("Web search returned %d results", len(cleaned))
            return cleaned, ""

        except Exception as exc:
            msg = f"Web search failed: {exc}"
            logger.warning(msg)
            return [], msg

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"\s+", " ", text)
        return text.strip()[:800]

    def format_context(self, results: list[dict[str, str]]) -> str:
        """Format web search results for LLM context."""
        if not results:
            return ""

        parts = []
        for i, item in enumerate(results, start=1):
            parts.append(
                f"[Web Result {i} | {item.get('title', 'Untitled')}]\n"
                f"{item.get('content', '')}"
            )
        return "\n\n".join(parts)


def get_web_search_service() -> WebSearchService:
    """Return a WebSearchService instance."""
    return WebSearchService()
