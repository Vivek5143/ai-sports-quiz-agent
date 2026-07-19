"""AI-Powered Sports Quiz Generation Agent — Premium Streamlit Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

# =============================================================================
# Project Path Setup
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# Streamlit
# =============================================================================

import streamlit as st

st.set_page_config(
    page_title="QuizArena AI",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Application Imports
# =============================================================================

from src.config import (
    DIFFICULTIES,
    LLM_PROVIDER,
    QUESTION_COUNTS,
    SPORTS,
    TAVILY_API_KEY,
    validate_llm_config,
)

from src.models.quiz import QuizResponse

from src.services.quiz_generator import (
    GenerationResult,
    get_quiz_generator,
)

from src.utils.helpers import (
    format_options_for_display,
    letter_from_answer,
    setup_logging,
)


# =============================================================================
# Logging
# =============================================================================

setup_logging()


# =============================================================================
# Premium UI Styling
# =============================================================================

st.markdown(
    """
<style>

/* ============================================================
   GLOBAL APP
============================================================ */

.stApp {
    background:
        radial-gradient(
            circle at 10% 10%,
            rgba(99, 102, 241, 0.18),
            transparent 32%
        ),
        radial-gradient(
            circle at 90% 20%,
            rgba(168, 85, 247, 0.14),
            transparent 30%
        ),
        radial-gradient(
            circle at 50% 100%,
            rgba(6, 182, 212, 0.08),
            transparent 35%
        ),
        linear-gradient(
            135deg,
            #060913 0%,
            #0b1020 45%,
            #111827 100%
        );

    color: #f8fafc;
}


/* ============================================================
   MAIN CONTAINER
============================================================ */

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 5rem;
}


/* ============================================================
   HIDE STREAMLIT BRANDING
============================================================ */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}


/* ============================================================
   HERO
============================================================ */

.hero-container {
    padding: 2.2rem 2.4rem;
    margin-bottom: 2rem;

    background:
        linear-gradient(
            135deg,
            rgba(99, 102, 241, 0.14),
            rgba(168, 85, 247, 0.08)
        );

    border: 1px solid rgba(148, 163, 184, 0.14);

    border-radius: 24px;

    box-shadow:
        0 25px 60px rgba(0, 0, 0, 0.25);

    backdrop-filter: blur(18px);
}


.hero-badge {
    display: inline-block;

    padding: 0.4rem 0.9rem;

    margin-bottom: 1rem;

    border-radius: 999px;

    background: rgba(99, 102, 241, 0.15);

    border: 1px solid rgba(129, 140, 248, 0.25);

    color: #a5b4fc;

    font-size: 0.82rem;

    font-weight: 700;

    letter-spacing: 0.05em;

    text-transform: uppercase;
}


.main-header {
    font-size: 3.2rem;

    font-weight: 850;

    line-height: 1.1;

    letter-spacing: -1.5px;

    margin-bottom: 0.8rem;

    background:
        linear-gradient(
            90deg,
            #ffffff,
            #c4b5fd,
            #67e8f9
        );

    -webkit-background-clip: text;

    -webkit-text-fill-color: transparent;
}


.sub-header {
    color: #94a3b8;

    font-size: 1.08rem;

    line-height: 1.7;

    max-width: 750px;

    margin-bottom: 0;
}


/* ============================================================
   FEATURE PILLS
============================================================ */

.feature-row {
    display: flex;

    flex-wrap: wrap;

    gap: 0.7rem;

    margin-top: 1.5rem;
}


.feature-pill {
    display: inline-block;

    padding: 0.45rem 0.85rem;

    background: rgba(15, 23, 42, 0.55);

    border: 1px solid rgba(148, 163, 184, 0.15);

    border-radius: 999px;

    color: #cbd5e1;

    font-size: 0.82rem;

    font-weight: 600;
}


/* ============================================================
   QUIZ METADATA
============================================================ */

.quiz-meta {
    display: flex;

    flex-wrap: wrap;

    align-items: center;

    gap: 1rem;

    padding: 1rem 1.3rem;

    margin-top: 1rem;

    margin-bottom: 1.5rem;

    background:
        linear-gradient(
            135deg,
            rgba(30, 41, 59, 0.85),
            rgba(15, 23, 42, 0.9)
        );

    border: 1px solid rgba(129, 140, 248, 0.22);

    border-radius: 16px;

    box-shadow:
        0 12px 35px rgba(0, 0, 0, 0.18);
}


.meta-item {
    display: inline-flex;

    align-items: center;

    gap: 0.45rem;

    padding: 0.5rem 0.9rem;

    background: rgba(99, 102, 241, 0.12);

    border: 1px solid rgba(129, 140, 248, 0.2);

    border-radius: 999px;

    color: #e2e8f0;

    font-size: 0.9rem;
}


.meta-label {
    color: #94a3b8;

    font-weight: 500;
}


.meta-value {
    color: #ffffff;

    font-weight: 700;
}


/* ============================================================
   SIDEBAR
============================================================ */

[data-testid="stSidebar"] {

    background:
        linear-gradient(
            180deg,
            #090e1b 0%,
            #0f172a 100%
        );

    border-right:
        1px solid rgba(148, 163, 184, 0.12);
}


[data-testid="stSidebar"] > div:first-child {

    padding-top: 1.5rem;
}


[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {

    color: #f8fafc;
}


[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li {

    color: #94a3b8;
}


/* ============================================================
   SELECTBOX
============================================================ */

[data-baseweb="select"] > div {

    background-color: rgba(15, 23, 42, 0.9) !important;

    border-color:
        rgba(148, 163, 184, 0.2) !important;

    border-radius: 10px !important;
}


/* ============================================================
   BUTTONS
============================================================ */

.stButton > button {

    border-radius: 12px;

    min-height: 44px;

    font-weight: 700;

    transition:
        transform 0.2s ease,
        box-shadow 0.2s ease,
        border 0.2s ease;

    border:
        1px solid rgba(129, 140, 248, 0.35);
}


.stButton > button:hover {

    transform: translateY(-2px);

    border-color: #818cf8;

    box-shadow:
        0 10px 25px rgba(99, 102, 241, 0.2);
}


.stButton > button[kind="primary"] {

    background:
        linear-gradient(
            135deg,
            #6366f1,
            #8b5cf6
        );

    border: none;

    color: white;
}


/* ============================================================
   QUESTION CONTAINERS
============================================================ */

[data-testid="stVerticalBlockBorderWrapper"] {

    background:
        linear-gradient(
            135deg,
            rgba(15, 23, 42, 0.78),
            rgba(30, 41, 59, 0.65)
        );

    border:
        1px solid rgba(148, 163, 184, 0.14) !important;

    border-radius:
        18px !important;

    box-shadow:
        0 15px 35px rgba(0, 0, 0, 0.15);

    transition:
        transform 0.2s ease,
        border-color 0.2s ease;
}


[data-testid="stVerticalBlockBorderWrapper"]:hover {

    border-color:
        rgba(129, 140, 248, 0.3) !important;
}


/* ============================================================
   RADIO BUTTON OPTIONS
============================================================ */

div[role="radiogroup"] {

    gap: 0.4rem;
}


div[role="radiogroup"] label {

    padding:
        0.55rem 0.7rem;

    border-radius:
        10px;

    transition:
        background 0.2s ease;
}


div[role="radiogroup"] label:hover {

    background:
        rgba(99, 102, 241, 0.08);
}


/* ============================================================
   ALERTS
============================================================ */

[data-testid="stAlert"] {

    border-radius:
        12px;

    border:
        1px solid rgba(148, 163, 184, 0.15);
}


/* ============================================================
   EXPANDER
============================================================ */

[data-testid="stExpander"] {

    background:
        rgba(15, 23, 42, 0.5);

    border:
        1px solid rgba(148, 163, 184, 0.12);

    border-radius:
        12px;
}


/* ============================================================
   SCORE
============================================================ */

.score-box {

    background:
        linear-gradient(
            135deg,
            #4f46e5 0%,
            #7c3aed 50%,
            #0891b2 100%
        );

    color: white;

    padding:
        1.5rem 2rem;

    border-radius:
        18px;

    text-align:
        center;

    font-size:
        1.6rem;

    font-weight:
        800;

    margin-top:
        1.5rem;

    box-shadow:
        0 20px 50px rgba(79, 70, 229, 0.25);
}


/* ============================================================
   EMPTY STATE
============================================================ */

.empty-state {

    text-align:
        center;

    padding:
        3rem 2rem;

    margin-top:
        1rem;

    background:
        rgba(15, 23, 42, 0.55);

    border:
        1px dashed rgba(129, 140, 248, 0.25);

    border-radius:
        20px;
}


.empty-icon {

    font-size:
        3rem;

    margin-bottom:
        0.8rem;
}


.empty-title {

    color:
        #f8fafc;

    font-size:
        1.3rem;

    font-weight:
        700;

    margin-bottom:
        0.5rem;
}


.empty-text {

    color:
        #94a3b8;

    font-size:
        0.95rem;
}


/* ============================================================
   DIVIDERS
============================================================ */

hr {

    border-color:
        rgba(148, 163, 184, 0.12) !important;
}


/* ============================================================
   MOBILE RESPONSIVENESS
============================================================ */

@media (
    max-width: 768px
) {

    .main-header {

        font-size:
            2.2rem;
    }

    .hero-container {

        padding:
            1.5rem;
    }

    .quiz-meta {

        gap:
            0.6rem;
    }

}

</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# Session State
# =============================================================================

DEFAULTS = {
    "quiz": None,
    "answers_checked": False,
    "user_answers": {},
    "generation_history": [],
    "last_warnings": [],
    "last_meta": {},
}


def init_session_state() -> None:
    """Initialize Streamlit session state."""

    for key, value in DEFAULTS.items():

        if key not in st.session_state:

            st.session_state[key] = value


init_session_state()


# =============================================================================
# Quiz Generation
# =============================================================================


def run_generation(
    sport: str,
    difficulty: str,
    num_questions: int,
) -> None:
    """Generate a quiz and update Streamlit session state."""

    is_valid, error_message = (
        validate_llm_config()
    )

    if not is_valid:

        st.error(
            error_message
        )

        return


    # Previous questions are excluded to improve diversity
    exclusion_list = (
        st.session_state
        .generation_history[-30:]
    )


    with st.spinner(
        "🧠 AI is retrieving sports knowledge and creating your quiz..."
    ):

        try:

            generator = (
                get_quiz_generator()
            )


            result: GenerationResult = (
                generator.generate_quiz(
                    sport=sport,
                    difficulty=difficulty,
                    num_questions=num_questions,
                    exclusion_list=(
                        exclusion_list
                        if exclusion_list
                        else None
                    ),
                )
            )


        except Exception as exc:

            st.error(
                f"Quiz generation failed: {exc}"
            )

            return


    # Handle generation error
    if result.error:

        st.error(
            result.error
        )

        for warning in result.warnings:

            st.warning(
                warning
            )

        return


    # Successful generation
    if result.quiz:

        st.session_state.quiz = (
            result.quiz
        )

        st.session_state.answers_checked = (
            False
        )

        st.session_state.user_answers = {}


        st.session_state.last_warnings = (
            result.warnings
        )


        st.session_state.last_meta = {

            "kb_chunks":
                result.kb_chunks_retrieved,

            "web_search_used":
                result.web_search_used,

        }


        # Add generated questions to history
        for question in (
            result.quiz.questions
        ):

            st.session_state.generation_history.append(
                question.question
            )


        st.success(
            f"✨ Your {sport} quiz is ready! "
            f"{len(result.quiz.questions)} questions generated."
        )


# =============================================================================
# Sidebar
# =============================================================================

with st.sidebar:

    st.markdown(
        """
        ## 🏆 QuizArena AI
        """
    )

    st.caption(
        "AI-powered sports quiz engine"
    )


    st.divider()


    st.markdown(
        "### 🎮 Build Your Quiz"
    )


    sport = st.selectbox(
        "🏅 Choose Sport",
        SPORTS,
        index=0,
    )


    difficulty = st.selectbox(
        "🎯 Difficulty",
        DIFFICULTIES,
        index=0,
    )


    num_questions = st.selectbox(
        "❓ Number of Questions",
        QUESTION_COUNTS,
        index=0,
    )


    st.write("")


    generate_btn = st.button(
        "✨ Generate Quiz",
        type="primary",
        use_container_width=True,
    )


    regenerate_btn = st.button(
        "🔄 Generate New Questions",
        use_container_width=True,
    )


    st.divider()


    # =========================================================================
    # How It Works
    # =========================================================================

    st.markdown(
        "### 🧠 Powered by AI"
    )


    st.markdown(
        """
**1. 🔎 Knowledge Retrieval**

Relevant sports facts are retrieved from the ChromaDB knowledge base.

**2. 🌐 Live Web Search**

Recent sports information can be retrieved through Tavily.

**3. 🤖 AI Generation**

The LLM generates context-grounded multiple-choice questions.

**4. 🛡️ Validation**

Questions are validated before being displayed.
"""
    )


    st.divider()


    # =========================================================================
    # Service Status
    # =========================================================================

    st.markdown(
        "### ⚡ System Status"
    )


    is_valid, error_message = (
        validate_llm_config()
    )


    if is_valid:

        st.success(
            f"🤖 LLM Ready · "
            f"{LLM_PROVIDER.upper()}"
        )

    else:

        st.error(
            error_message
        )


    if TAVILY_API_KEY:

        st.success(
            "🌐 Live Search Ready"
        )

    else:

        st.caption(
            "🌐 Live search unavailable"
        )


# =============================================================================
# Hero Section
# =============================================================================

hero_html = (
    '<div class="hero-container">'
    '<div class="hero-badge">'
    '✦ RAG · AI · REAL-TIME SPORTS KNOWLEDGE'
    '</div>'
    '<div class="main-header">'
    '🏆 QuizArena AI'
    '</div>'
    '<div class="sub-header">'
    'Challenge your sports knowledge with intelligent quizzes '
    'generated using Retrieval-Augmented Generation, '
    'vector search, and real-time sports information.'
    '</div>'
    '<div class="feature-row">'
    '<span class="feature-pill">🧠 AI Generated</span>'
    '<span class="feature-pill">📚 ChromaDB RAG</span>'
    '<span class="feature-pill">🌐 Live Web Search</span>'
    '<span class="feature-pill">🎯 3 Difficulty Levels</span>'
    '<span class="feature-pill">⚡ Fresh Questions</span>'
    '</div>'
    '</div>'
)


st.markdown(
    hero_html,
    unsafe_allow_html=True,
)


# =============================================================================
# Generate Quiz
# =============================================================================

if generate_btn:

    run_generation(
        sport=sport,
        difficulty=difficulty,
        num_questions=num_questions,
    )


# =============================================================================
# Regenerate Quiz
# =============================================================================

if regenerate_btn:

    run_generation(
        sport=sport,
        difficulty=difficulty,
        num_questions=num_questions,
    )


# =============================================================================
# Generation Notes
# =============================================================================

if st.session_state.last_warnings:

    with st.expander(
        "ℹ️ AI Generation Details",
        expanded=False,
    ):

        for warning in (
            st.session_state
            .last_warnings
        ):

            st.warning(
                warning
            )


        metadata = (
            st.session_state
            .last_meta
        )


        if metadata:

            kb_chunks = (
                metadata.get(
                    "kb_chunks",
                    0,
                )
            )


            web_search_used = (
                metadata.get(
                    "web_search_used",
                    False,
                )
            )


            st.caption(
                f"📚 Knowledge chunks retrieved: "
                f"{kb_chunks}  ·  "
                f"🌐 Web search: "
                f"{'Used' if web_search_used else 'Not required'}"
            )


# =============================================================================
# Quiz Display
# =============================================================================

quiz: QuizResponse | None = (
    st.session_state.quiz
)


if quiz:

    # =========================================================================
    # Quiz Metadata
    # =========================================================================

    quiz_meta_html = (

        '<div class="quiz-meta">'

        '<div class="meta-item">'
        '<span>🏅</span>'
        '<span class="meta-label">Sport</span>'
        f'<span class="meta-value">{quiz.sport}</span>'
        '</div>'

        '<div class="meta-item">'
        '<span>🎯</span>'
        '<span class="meta-label">Difficulty</span>'
        f'<span class="meta-value">{quiz.difficulty}</span>'
        '</div>'

        '<div class="meta-item">'
        '<span>❓</span>'
        '<span class="meta-label">Questions</span>'
        f'<span class="meta-value">{len(quiz.questions)}</span>'
        '</div>'

        '</div>'

    )


    st.markdown(
        quiz_meta_html,
        unsafe_allow_html=True,
    )


    # =========================================================================
    # Questions
    # =========================================================================

    for index, question in enumerate(
        quiz.questions,
        start=1,
    ):

        options_display = (
            format_options_for_display(
                question.options
            )
        )


        option_labels = [
            "A",
            "B",
            "C",
            "D",
        ]


        option_map = {

            label: option

            for label, option in zip(
                option_labels,
                options_display,
            )

        }


        with st.container(
            border=True
        ):

            st.caption(
                f"QUESTION {index} OF "
                f"{len(quiz.questions)}"
            )


            st.markdown(
                f"### {question.question}"
            )


            selected = st.radio(
                f"Select answer for question {index}",
                options=option_labels,
                format_func=lambda value, mapping=option_map:
                    f"{value}. {mapping[value]}",
                key=f"answer_q{index}",
                index=None,
                label_visibility="collapsed",
            )


            if selected:

                st.session_state.user_answers[
                    index
                ] = selected


            # =================================================================
            # Results
            # =================================================================

            if (
                st.session_state
                .answers_checked
            ):

                correct_letter = (
                    letter_from_answer(
                        question.correct_answer,
                        question.options,
                    )
                )


                user_letter = (
                    st.session_state
                    .user_answers
                    .get(index)
                )


                if (
                    user_letter
                    and correct_letter
                ):

                    if (
                        user_letter
                        == correct_letter
                    ):

                        st.success(
                            "🎉 Correct! Great job."
                        )

                    else:

                        selected_answer = (
                            option_map.get(
                                user_letter,
                                user_letter,
                            )
                        )


                        st.error(
                            f"❌ Not quite. "
                            f"You selected: "
                            f"{selected_answer}"
                        )


                elif not user_letter:

                    st.warning(
                        "⚠️ You didn't select an answer."
                    )


                # =============================================================
                # Correct Answer
                # =============================================================

                if correct_letter:

                    correct_display = (
                        option_map.get(
                            correct_letter,
                            question.correct_answer,
                        )
                    )

                else:

                    correct_display = (
                        question.correct_answer
                    )


                st.info(
                    f"💡 **Correct Answer:** "
                    f"{correct_letter}. "
                    f"{correct_display}"
                    if correct_letter
                    else
                    f"💡 **Correct Answer:** "
                    f"{correct_display}"
                )


                # =============================================================
                # Explanation
                # =============================================================

                st.markdown(
                    f"🧠 **Explanation:** "
                    f"{question.explanation}"
                )


                # =============================================================
                # Source
                # =============================================================

                with st.expander(
                    "🔎 View source information"
                ):

                    source_type = (
                        question.source_type
                        or "Knowledge Base"
                    )


                    st.caption(
                        f"Source type: "
                        f"{source_type}"
                    )


    # =========================================================================
    # Check Answers
    # =========================================================================

    st.write("")


    check_btn = st.button(
        "🏁 Check My Answers",
        type="primary",
        use_container_width=True,
    )


    if check_btn:

        st.session_state.answers_checked = (
            True
        )

        st.rerun()


    # =========================================================================
    # Score
    # =========================================================================

    if (
        st.session_state.answers_checked
        and quiz.questions
    ):

        total_questions = len(
            quiz.questions
        )


        score = 0


        for index, question in enumerate(
            quiz.questions,
            start=1,
        ):

            correct_letter = (
                letter_from_answer(
                    question.correct_answer,
                    question.options,
                )
            )


            user_letter = (
                st.session_state
                .user_answers
                .get(index)
            )


            if (
                user_letter
                and correct_letter
                and user_letter
                == correct_letter
            ):

                score += 1


        percentage = int(
            (
                score
                / total_questions
            )
            * 100
        )


        score_html = (

            '<div class="score-box">'

            '🏆 Your Score'
            '<br>'

            f'{score} / {total_questions}'

            '<br>'

            f'<span style="'
            'font-size: 0.9rem; '
            'font-weight: 500; '
            'opacity: 0.85;'
            '">'

            f'{percentage}% Correct'

            '</span>'

            '</div>'

        )


        st.markdown(
            score_html,
            unsafe_allow_html=True,
        )


# =============================================================================
# Empty State
# =============================================================================

else:

    empty_state_html = (

        '<div class="empty-state">'

        '<div class="empty-icon">'
        '🎯'
        '</div>'

        '<div class="empty-title">'
        'Ready to test your sports knowledge?'
        '</div>'

        '<div class="empty-text">'
        'Choose your sport and difficulty '
        'from the sidebar, then generate '
        'your AI-powered quiz.'
        '</div>'

        '</div>'

    )


    st.markdown(
        empty_state_html,
        unsafe_allow_html=True,
    )