"""Quiz data models with validation."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

SourceType = Literal[
    "Knowledge Base",
    "Web Search",
    "Knowledge Base + Web Search",
]


class QuizQuestion(BaseModel):
    """A single multiple-choice quiz question."""

    question: str
    options: list[str] = Field(min_length=4, max_length=4)
    correct_answer: str
    explanation: str
    source_type: Optional[SourceType] = "Knowledge Base"

    @field_validator("options")
    @classmethod
    def validate_options(cls, options: list[str]) -> list[str]:
        cleaned = [opt.strip() for opt in options if opt.strip()]
        if len(cleaned) != 4:
            raise ValueError("Each question must have exactly four non-empty options.")
        return cleaned

    @model_validator(mode="after")
    def validate_correct_answer(self) -> "QuizQuestion":
        answer = self.correct_answer.strip()
        if not answer:
            raise ValueError("correct_answer must not be empty.")

        normalized_options = [o.lower() for o in self.options]
        answer_lower = answer.lower()

        # Accept letter-only answers (A-D) or full option text
        letter_map = {"a": 0, "b": 1, "c": 2, "d": 3}
        if len(answer) == 1 and answer_lower in letter_map:
            return self
        if answer_lower.startswith(("a.", "b.", "c.", "d.")):
            return self
        if any(answer_lower == opt or answer_lower in opt for opt in normalized_options):
            return self
        if any(opt in answer_lower for opt in normalized_options):
            return self

        raise ValueError(
            f"correct_answer '{answer}' must match one of the four options."
        )


class QuizResponse(BaseModel):
    """Complete quiz response from the LLM."""

    sport: str
    difficulty: str
    questions: list[QuizQuestion]

    @field_validator("questions")
    @classmethod
    def validate_questions_not_empty(
        cls, questions: list[QuizQuestion]
    ) -> list[QuizQuestion]:
        if not questions:
            raise ValueError("Quiz must contain at least one question.")
        return questions
