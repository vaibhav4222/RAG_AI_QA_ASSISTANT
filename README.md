# AI QA Testing Assistant

A local RAG application for QA engineers: index requirements, chat with documents, generate test cases, analyze coverage, create bug reports, and draft Playwright Python scripts.

## Requirements
- Python 3.10+
- OpenAI API key (API usage may incur charges)

## Setup (Windows)
1. Install Python 3.10 or newer.
2. Extract this project folder.
3. Open Command Prompt/PowerShell in the project folder.
4. Create a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
5. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
6. Launch the app:
   ```powershell
   streamlit run app.py
   ```
7. Enter your OpenAI API key in the sidebar.
8. Upload requirements (PDF, DOCX, TXT or Markdown) and index them.

## Features
- Document ingestion and chunking
- OpenAI embeddings + local ChromaDB persistent storage
- Retrieval-grounded QA chat
- Test case generation
- Requirement coverage analysis
- Structured bug report generation
- Playwright Python script generation

## Notes
- The application is a learning prototype. Validate all AI output before using it in project work.
- ChromaDB files are stored in `data/chroma/`.
- Documents are indexed locally, but extracted text is sent to the embedding provider and retrieved context is sent to the chat provider when you use AI features.
- Do not upload confidential company documents unless you are authorized to share them with the configured AI provider.
- To clear the knowledge base, use the sidebar button.
