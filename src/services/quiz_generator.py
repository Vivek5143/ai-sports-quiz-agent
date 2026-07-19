"""Orchestrates RAG pipeline and quiz generation with validation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from src.config import MAX_GENERATION_RETRIES
from src.models.quiz import QuizQuestion, QuizResponse
from src.prompts.quiz_prompt import build_quiz_generation_prompt, build_retrieval_query
from src.services.llm_service import BaseLLMService, get_llm_service
from src.services.vector_store import VectorStoreService, get_vector_store
from src.services.web_search import WebSearchService, get_web_search_service
from src.utils.helpers import extract_json_from_text, is_duplicate_question

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Result of a quiz generation attempt."""

    quiz: Optional[QuizResponse] = None
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    kb_chunks_retrieved: int = 0
    web_search_used: bool = False


class QuizGeneratorService:
    """End-to-end quiz generation with RAG, web search, and validation."""

    def __init__(
        self,
        llm: BaseLLMService | None = None,
        vector_store: VectorStoreService | None = None,
        web_search: WebSearchService | None = None,
    ) -> None:
        self.llm = llm or get_llm_service()
        self.vector_store = vector_store or get_vector_store()
        self.web_search = web_search or get_web_search_service()

    def generate_quiz(
        self,
        sport: str,
        difficulty: str,
        num_questions: int,
        exclusion_list: list[str] | None = None,
    ) -> GenerationResult:
        """Generate a validated quiz using RAG + optional web search."""
        result = GenerationResult()
        warnings: list[str] = []

        # Step 1: Build retrieval query
        retrieval_query = build_retrieval_query(sport, difficulty, num_questions)

        # Step 2: Retrieve from ChromaDB
        documents = self.vector_store.retrieve(retrieval_query, sport)
        result.kb_chunks_retrieved = len(documents)
        kb_context = self.vector_store.format_context(documents)

        if not documents:
            warnings.append(
                "No knowledge base documents found. "
                "Run 'python scripts/ingest_data.py' to initialize ChromaDB."
            )

        # Step 3: Determine web search need
        web_context = ""
        source_hint = "Knowledge Base"
        use_web = self.web_search.needs_fresh_info(retrieval_query, difficulty)

        if use_web and self.web_search.available:
            search_query = self.web_search.build_search_query(sport, difficulty)
            web_results, web_status = self.web_search.search(search_query)
            if web_status:
                warnings.append(web_status)
            if web_results:
                web_context = self.web_search.format_context(web_results)
                result.web_search_used = True
                source_hint = "Knowledge Base + Web Search"
            elif not web_status:
                warnings.append("Web search returned no results.")
        elif use_web and not self.web_search.available:
            warnings.append(
                "Web search skipped (TAVILY_API_KEY not configured). "
                "Using knowledge base only."
            )

        if not kb_context.strip() and not web_context.strip():
            result.error = (
                "Insufficient context to generate quiz. "
                "Please initialize the knowledge base and/or configure web search."
            )
            result.warnings = warnings
            return result

        # Step 4: Generate with LLM (with retries)
        prompt = build_quiz_generation_prompt(
            sport=sport,
            difficulty=difficulty,
            num_questions=num_questions,
            kb_context=kb_context,
            web_context=web_context,
            exclusion_list=exclusion_list,
            source_type_hint=source_hint,
        )

        quiz: QuizResponse | None = None
        last_error = ""

        for attempt in range(1, MAX_GENERATION_RETRIES + 2):
            try:
                logger.info("Quiz generation attempt %d", attempt)
                raw = self.llm.generate(prompt, temperature=0.7 + (attempt - 1) * 0.1)
                quiz = self._parse_and_validate(
                    raw, sport, difficulty, num_questions, exclusion_list
                )
                if quiz:
                    break
                last_error = "Validation failed for LLM output."
            except Exception as exc:
                last_error = str(exc)
                logger.error("Generation attempt %d failed: %s", attempt, exc)

        if not quiz:
            result.error = f"Failed to generate valid quiz: {last_error}"
            result.warnings = warnings
            return result

        result.quiz = quiz
        result.warnings = warnings
        return result

    def _parse_and_validate(
        self,
        raw: str,
        sport: str,
        difficulty: str,
        num_questions: int,
        exclusion_list: list[str] | None,
    ) -> QuizResponse | None:
        """Parse LLM JSON output and validate structure."""
        parsed = extract_json_from_text(raw)
        if not parsed:
            logger.error("Failed to parse JSON from LLM response.")
            return None

        if isinstance(parsed, list):
            parsed = {"sport": sport, "difficulty": difficulty, "questions": parsed}

        try:
            quiz = QuizResponse.model_validate(parsed)
        except Exception as exc:
            logger.error("Pydantic validation failed: %s", exc)
            return None

        # Validate question count
        if len(quiz.questions) != num_questions:
            logger.warning(
                "Expected %d questions, got %d", num_questions, len(quiz.questions)
            )
            if len(quiz.questions) > num_questions:
                quiz.questions = quiz.questions[:num_questions]
            else:
                return None

        # Filter duplicates against exclusion list
        if exclusion_list:
            filtered = []
            for q in quiz.questions:
                if not any(is_duplicate_question(q.question, prev) for prev in exclusion_list):
                    filtered.append(q)
            if len(filtered) < num_questions:
                logger.warning("Too many duplicate questions after exclusion filter.")
            quiz.questions = filtered[:num_questions]
            if len(quiz.questions) < num_questions:
                return None

        # Internal duplicate check
        seen: list[str] = []
        unique_questions: list[QuizQuestion] = []
        for q in quiz.questions:
            if not any(is_duplicate_question(q.question, s) for s in seen):
                seen.append(q.question)
                unique_questions.append(q)

        if len(unique_questions) < num_questions:
            return None

        quiz.questions = unique_questions
        quiz.sport = sport
        quiz.difficulty = difficulty
        return quiz


def get_quiz_generator() -> QuizGeneratorService:
    """Return a QuizGeneratorService instance."""
    return QuizGeneratorService()
