# Document Q&A Bot (RAG)

A Retrieval-Augmented Generation (RAG) application that answers questions from PDF and DOCX documents using Google Gemini and ChromaDB.

## Setup

1. **Install dependencies**
   ```
   pip install -r requirements.txt
   ```

2. **Add your Gemini API key** in `.env`:
   ```
   GEMINI_API_KEY=your_api_key_here
   ```
   Get a key at https://aistudio.google.com/

3. **Place documents** (PDF/DOCX) in the `data/` folder.

## Usage

### Step 1 — Ingest documents
```
python src/ingest.py
```
This extracts text, chunks it, generates embeddings, and stores them in ChromaDB (`db/`).

### Step 2 — Ask questions (CLI)
```
python src/main.py
```
Type your question and press Enter. Type `exit` to quit.

## Project Structure

```
document-qa-bot/
├── .env
├── .gitignore
├── README.md
├── requirements.txt
├── data/          ← place PDF/DOCX files here
├── db/            ← ChromaDB vector store (auto-generated)
└── src/
    ├── __init__.py
    ├── config.py  ← configuration & env vars
    ├── ingest.py  ← document ingestion pipeline
    ├── query.py   ← RAG query pipeline
    └── main.py    ← CLI entry point
```
