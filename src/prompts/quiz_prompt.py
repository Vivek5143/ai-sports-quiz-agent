"""Prompt templates for quiz generation."""

from __future__ import annotations


def build_retrieval_query(sport: str, difficulty: str, num_questions: int) -> str:
    """Build a query string for vector store retrieval."""
    difficulty_hints = {
        "Easy": "popular players teams tournaments basic rules famous records",
        "Medium": "historical events tournament winners notable records achievements",
        "Hard": "statistics historical records specific tournaments advanced knowledge",
    }
    hint = difficulty_hints.get(difficulty, "")
    return (
        f"{sport} quiz questions {difficulty} difficulty. "
        f"Topics: {hint}. Generate {num_questions} diverse factual questions."
    )


def build_quiz_generation_prompt(
    sport: str,
    difficulty: str,
    num_questions: int,
    kb_context: str,
    web_context: str,
    exclusion_list: list[str] | None = None,
    source_type_hint: str = "Knowledge Base",
) -> str:
    """Build the full LLM prompt for structured quiz generation."""
    exclusion_block = ""
    if exclusion_list:
        formatted = "\n".join(f"- {q}" for q in exclusion_list[:20])
        exclusion_block = f"""
DO NOT repeat or closely rephrase any of these previously generated questions:
{formatted}
"""

    web_section = ""
    if web_context.strip():
        web_section = f"""
WEB SEARCH CONTEXT (use for recent/time-sensitive facts):
{web_context}
"""

    return f"""You are an expert sports quiz generator. Create a multiple-choice quiz using ONLY facts supported by the provided context.

CRITICAL RULES:
1. Use ONLY facts explicitly supported by the KNOWLEDGE BASE CONTEXT and/or WEB SEARCH CONTEXT below.
2. NEVER invent, guess, or assume facts not present in the context.
3. If you cannot verify an answer from context, DO NOT create that question — choose a different verifiable fact instead.
4. Generate EXACTLY {num_questions} questions.
5. Each question must have EXACTLY 4 options labeled in content as distinct choices (do not prefix with A/B/C/D in the option strings).
6. Exactly ONE option must be correct per question.
7. Match sport: {sport}
8. Match difficulty: {difficulty}
   - Easy: popular players, teams, tournaments, basic rules, famous records
   - Medium: historical events, winners, notable records, achievements
   - Hard: less obvious statistics, specific tournaments, advanced knowledge
9. Avoid ambiguous questions where multiple answers could be correct.
10. Avoid duplicate or near-duplicate questions within this quiz.
11. Produce diverse questions across different topics when possible.
12. Do NOT fabricate citations or sources.
13. For time-sensitive facts (current champions, latest records), only ask if recent web context supports the answer.
14. Set source_type for each question to one of: "Knowledge Base", "Web Search", or "Knowledge Base + Web Search" based on which context supported the answer.
{exclusion_block}

KNOWLEDGE BASE CONTEXT:
{kb_context}
{web_section}

Return ONLY valid JSON (no markdown fences) in this exact structure:
{{
  "sport": "{sport}",
  "difficulty": "{difficulty}",
  "questions": [
    {{
      "question": "Question text here?",
      "options": ["Option 1", "Option 2", "Option 3", "Option 4"],
      "correct_answer": "A. Option 1",
      "explanation": "Brief explanation citing facts from context.",
      "source_type": "{source_type_hint}"
    }}
  ]
}}

Ensure correct_answer uses the letter and full option text (e.g., "B. Manchester United").
Generate exactly {num_questions} questions now."""
