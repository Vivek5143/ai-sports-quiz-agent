# AI-Powered Sports Quiz Generation Agent

An AI-powered sports quiz generation dashboard that creates engaging, factually grounded multiple-choice quizzes using **Retrieval-Augmented Generation (RAG)**, **ChromaDB**, an **LLM**, and optional **web search**.

---

## Project Overview

This project demonstrates a production-style AI application pipeline: user inputs are transformed into retrieval queries, relevant knowledge is fetched from a local vector database (with optional web search for freshness), and an LLM generates structured quiz output that is validated before display in a Streamlit dashboard.

Supported sports: **Cricket**, **Football**, **Tennis**, **Badminton**, **Basketball**.

---

## Problem Statement

Sports quiz apps often rely on static question banks or LLMs that hallucinate facts. This project addresses accuracy by grounding generation in retrieved evidence from a curated knowledge base and optional real-time web search, with validation and diversity controls.

---

## Features

- Select sport, difficulty (Easy / Medium / Hard), and number of questions (4 or 5)
- Generate and regenerate quizzes with diversity via exclusion lists
- Multiple-choice questions with exactly four options (A–D)
- Answer selection via radio buttons and **Check Answers** scoring
- Correct answer reveal with concise explanations
- Optional source type display (Knowledge Base / Web Search / Both)
- Graceful handling of missing API keys and web search failures
- Persistent local ChromaDB knowledge base

---

## Architecture

```
User Input (Sport + Difficulty + # Questions)
        ↓
   Query Builder
        ↓
Retrieve from ChromaDB (sport-filtered)
        ↓
Decide if web search needed → Tavily (optional)
        ↓
Combine KB + Web context
        ↓
LLM (Groq or Gemini) → Structured JSON
        ↓
Pydantic Validation + Retry
        ↓
Streamlit Dashboard
```

---

## How RAG Works

1. **Ingestion**: Sports knowledge documents are split into chunks, embedded with `all-MiniLM-L6-v2`, and stored in ChromaDB with metadata (`sport`, `source`, `category`).
2. **Retrieval**: When a user requests a quiz, a query is built from sport and difficulty. Top-k relevant chunks are retrieved with sport filtering.
3. **Augmentation**: Retrieved chunks (and optional web results) are injected into the LLM prompt as evidence.
4. **Generation**: The LLM produces JSON quiz output constrained to use only provided context.

---

## ChromaDB Knowledge Retrieval

- Persistent storage in `./chroma_db/`
- Collection name: `sports_knowledge`
- Metadata filtering by sport
- Fallback to unfiltered search if sport filter returns no results
- Rebuild anytime with `python scripts/ingest_data.py --reset`

---

## Web Search Integration

- Uses **Tavily Search API** when `TAVILY_API_KEY` is configured
- Triggered for freshness keywords and Medium/Hard difficulty
- Failures are logged and the app continues with knowledge base context only
- Optional warning shown in the UI expander

---

## Hallucination Reduction Strategy

1. Retrieve context before generation
2. Include evidence explicitly in the prompt
3. Instruct LLM to use only supported facts
4. Validate output with Pydantic models (exactly 4 options, valid correct answer)
5. Retry on malformed output
6. Reject duplicate questions
7. Associate questions with source type
8. Skip time-sensitive questions unless web context is available

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend | Streamlit |
| Vector DB | ChromaDB |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| LLM | Groq (primary) or Google Gemini |
| Web Search | Tavily (optional) |
| Validation | Pydantic v2 |
| Config | python-dotenv |

---

## Project Structure

```
sports-quiz-agent/
├── app.py                      # Streamlit dashboard
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── src/
│   ├── config.py               # Environment & settings
│   ├── models/quiz.py          # Pydantic models
│   ├── services/
│   │   ├── llm_service.py      # Groq / Gemini abstraction
│   │   ├── vector_store.py     # ChromaDB retrieval
│   │   ├── web_search.py       # Tavily integration
│   │   ├── embeddings.py       # Sentence-transformer wrapper
│   │   └── quiz_generator.py   # RAG orchestration
│   ├── prompts/quiz_prompt.py  # Prompt templates
│   └── utils/helpers.py        # JSON parsing, logging
├── data/                       # Sports knowledge documents
│   ├── cricket.txt
│   ├── football.txt
│   ├── tennis.txt
│   ├── badminton.txt
│   └── basketball.txt
├── scripts/
│   └── ingest_data.py          # ChromaDB ingestion
└── chroma_db/                  # Generated vector DB (gitignored)
```

---

## Installation

### 1. Clone and enter the project

```bash
cd "AI Quiz"
```

### 2. Create virtual environment

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

```bash
copy .env.example .env    # Windows
# cp .env.example .env    # macOS/Linux
```

Edit `.env` and add your API keys (see below).

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes* | Groq API key ([console.groq.com](https://console.groq.com)) |
| `LLM_PROVIDER` | No | `groq` (default) or `google` |
| `LLM_MODEL` | No | Default: `llama-3.3-70b-versatile` |
| `GOOGLE_API_KEY` | Yes* | Required if `LLM_PROVIDER=google` |
| `TAVILY_API_KEY` | No | Enables web search ([tavily.com](https://tavily.com)) |
| `EMBEDDING_MODEL` | No | Default: `all-MiniLM-L6-v2` |

\* At least one LLM provider key is required.

---

## Knowledge Base Ingestion

Initialize or rebuild the ChromaDB vector database:

```bash
python scripts/ingest_data.py
```

To delete and rebuild from scratch:

```bash
python scripts/ingest_data.py --reset
```

This loads all `.txt` files from `data/`, splits them into chunks, generates embeddings, and stores them in `chroma_db/`.

---

## Running the Application

```bash
streamlit run app.py
```

Open the URL shown in the terminal (typically `http://localhost:8501`).

---

## Example Output

**Input:** Sport = Cricket, Difficulty = Easy, Questions = 4

**Sample Question:**
> **Question 1:** Which country won the ICC Cricket World Cup in 2023?
> - A. India
> - B. Australia
> - C. England
> - D. New Zealand

**After checking answers:**
> ✅ Correct! (B. Australia)
> **Explanation:** Australia won the 2023 ODI World Cup, adding to their multiple World Cup titles.
> **Source type:** Knowledge Base

---

## Limitations

- Knowledge base contains stable historical facts; very recent events depend on Tavily web search
- LLM output quality varies by model and API availability
- First run downloads the embedding model (~90MB)
- Free-tier API rate limits may affect generation speed
- Quiz diversity depends on knowledge base breadth and exclusion list size

---

## Future Improvements

- Add more sports and expand knowledge documents
- Implement answer verification against retrieved chunks
- Add user accounts and quiz history persistence
- Support custom question counts and timed quiz mode
- Add admin panel for knowledge base management
- Implement hybrid search (BM25 + vector)
- Add unit and integration tests

---

## License

MIT — suitable for educational and internship submission purposes.
