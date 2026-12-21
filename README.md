# Network Chatbot — NetSage

A RAG assistant ("NetSage") that answers questions about networking topics from PDF documents. Answers are streamed token-by-token and traced back to their source document and page.

## How it works

1. **Ingestion** (`ingestion/run_ingestion.py`)
   - `load_pdf.py` extracts text with `pypdf` and runs OCR (OpenCV preprocessing + Pytesseract) on images embedded in the PDFs.
   - `chunking.py` splits the extracted content into chunks.
   - `embedding.py` embeds chunks with `HuggingFaceEmbeddings` (default model in the ingestion script: `BAAI/bge-large-en-v1.5`) and stores them in a FAISS index under `vector_store/faiss_index/` (generated locally, gitignored).
2. **Retrieval & QA** (`core/`)
   - `retrieval.py` loads the FAISS index and returns the most relevant chunks with their source/page metadata.
   - `qa_chain.py` formats the retrieved context, emits the source list (filename + page) to the UI, and streams the answer.
   - `llm_handler.py` calls Google Gemini (`ChatGoogleGenerativeAI`, model configurable via the `LLM_MODEL_NAME` environment variable) with instructions to cite sources as `[Source: filename, Page: X]`.
3. **API** (`api/main.py`, FastAPI)
   - `POST /stream_query/` — streams the answer as Server-Sent Events (`text/event-stream`); each event carries either a token or the sources list.
   - `GET /metrics` — performance metrics endpoint.
4. **UI** (`app.py`, Streamlit) — chat interface that consumes the SSE stream.

## Setup

```bash
git clone https://github.com/yassine-cmd/network-chatbot.git
cd network-chatbot
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

You will also need:

- A Google AI API key: create a `.env` file with `GOOGLE_API_KEY=...` (see `core/llm_handler.py`).
- Tesseract installed locally for OCR (`pytesseract`); on Windows the loader looks for `C:\Program Files\Tesseract-OCR\tesseract.exe` by default.
- PDF documents placed in `data/`.

## Run

```bash
# 1. Build the FAISS index from the PDFs in data/
python ingestion/run_ingestion.py

# 2. Start the API (from the project root)
uvicorn api.main:app --reload

# 3. Start the Streamlit UI (separate terminal)
streamlit run app.py
```

## Project structure

```
app.py                  Streamlit UI ("NetSage")
api/main.py             FastAPI app: POST /stream_query/ (SSE), GET /metrics
core/
  qa_chain.py           Retrieval -> context formatting -> streamed answer + sources
  retrieval.py          FAISS loading and similarity search (source/page metadata)
  llm_handler.py        Gemini handler; citation instructions [Source: ..., Page: X]
ingestion/
  load_pdf.py           pypdf text extraction + OCR (OpenCV + Pytesseract) of embedded images
  chunking.py           Document chunking
  embedding.py          HuggingFace embeddings + FAISS index construction
  run_ingestion.py      End-to-end ingestion entry point (writes vector_store/faiss_index/)
data/                   Input PDFs
vector_store/           Generated FAISS index (gitignored)
```
