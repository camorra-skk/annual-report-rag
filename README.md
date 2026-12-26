# Annual Report RAG

> Ask questions about any company's annual report in natural language and get grounded, source-cited answers.

![The app answering a question about Infosys and listing the source pages it used](images/app.png)

## What it does

Upload any PDF annual report → type a question → get a precise answer with the exact pages it came from.

Built to demonstrate a production-quality RAG (Retrieval-Augmented Generation) pipeline using real financial documents.

## Features

- **Any PDF** — upload any annual report, not just Infosys
- **Grounded answers** — Claude only uses the document, never its training data
- **Source attribution** — every answer shows which pages were used
- **Honest about gaps** — says "I don't know" when the answer isn't in the document
- **Error handling** — catches oversized PDFs, empty PDFs, and API failures

![The app declining to answer an unrelated question, with no sources used](images/app-no-answer.png)

## Architecture

```
PDF upload
    ↓
sentence-aware chunking (500 chars, 50 char overlap)
    ↓
embeddings via sentence-transformers (all-MiniLM-L6-v2)
    ↓
ChromaDB vector store (in-memory)
    ↓
semantic retrieval (top 3 chunks by cosine similarity)
    ↓
Claude answers using only retrieved context
    ↓
answer + source pages shown to user
```

## Tech stack

| Layer | Tool |
| --- | --- |
| UI | Streamlit |
| LLM | Anthropic Claude (claude-haiku) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector DB | ChromaDB |
| PDF parsing | pypdf |
| Language | Python 3.11 |

## Run locally

```bash
# Clone the repo
git clone https://github.com/camorra-skk/annual-report-rag.git
cd annual-report-rag

# Install dependencies
pip install -r requirements.txt

# Set your Anthropic API key
export ANTHROPIC_API_KEY=your_key_here   # Mac/Linux
set ANTHROPIC_API_KEY=your_key_here      # Windows

# Run the app
streamlit run fri_app.py --server.fileWatcherType none
```

Open `http://localhost:8501` in your browser.

## Example queries

Tested on the Infosys FY2026 Integrated Annual Report (383 pages, 3,444 chunks):

- *"How does Infosys plan to use AI in its operations?"*
- *"What are the key business risks?"*
- *"Who is the CEO of Infosys?"*

## Known limitations

Retrieval is strongest on descriptive, topic-level questions and weaker on exact figures. On a five-question test set against the Infosys report, three questions found the answer in the top 3 chunks and two did not: total revenue for FY2026 and the employee attrition rate. Both answers sit in tables or number-heavy passages, which a small embedding model (all-MiniLM-L6-v2) matches poorly. Raising `top_k` from 3 to 10 did not fix the attrition miss and surfaced the revenue answer only at rank 7.

Likely next steps: hybrid keyword + semantic search, and table-aware chunking.

## Key design decisions

**Sentence-aware chunking over fixed-size** — sentences are never split mid-way, preserving semantic coherence within each chunk.

**Chunk overlap (50 chars)** — prevents answers from being lost at chunk boundaries.

**Score threshold filtering** — chunks with a cosine similarity score of 0.1 or lower are dropped before reaching Claude, reducing noise.

**Ephemeral ChromaDB** — in-memory storage means no persistence between sessions, keeping the app stateless and easy to deploy.

## Project context

Built as part of a 12-week self-directed AI learning plan covering Python, prompt engineering, embeddings, vector databases, RAG pipelines, and Streamlit deployment.