# AI Chat Assistant with RAG – Chat With Your Documents

A dark-themed Streamlit application that combines the original Module 3 Gemini
chat assistant with the Module 4 Retrieval-Augmented Generation (RAG) workflow
for asking questions about uploaded PDF documents.

## 1. Project Overview

### Module 3: Gemini AI Chat

The original chatbot supports regular Gemini conversations and retains recent
conversation context. Users can select a Gemini text model, provide custom
system instructions, adjust temperature and maximum response length, request
JSON output, view token usage, and clear the conversation.

### Module 4: Chat With Your Documents

Document Chat extracts text from uploaded PDFs, divides the text into
overlapping page-aware chunks, and embeds those chunks with Google's
`gemini-embedding-001` model. It embeds each question, ranks the document
chunks with NumPy cosine similarity, and sends the most relevant passages to
Gemini to generate a grounded answer with source references.

RAG helps answer questions using information in a user's documents. If the
retrieved passages do not contain an answer, the model is instructed to say it
could not find that answer in the uploaded documents.

Document text, embeddings, the vector index, and conversation history are kept
in Streamlit session state. They are not persisted to disk or shared between
browser sessions.

## 2. Features

### Module 3: Normal Gemini AI Chat

- Normal Gemini conversations with recent conversation history (up to the
  latest 20 messages sent as context).
- Custom system instructions.
- Gemini model selection: Gemini 2.5 Flash (default) or Gemini 2.5 Pro.
- Adjustable temperature and maximum response length.
- JSON response mode with JSON parsing and formatted display.
- Prompt, response, and total token usage when provided by Gemini.
- Clear-conversation control.
- Actionable API, authentication, quota/rate-limit, connection, and empty
  response errors.

### Module 4: Document Chat and RAG

- Upload multiple PDF documents in the Streamlit interface.
- Extract text page-by-page with PyPDF; report empty, corrupted,
  password-protected, unsupported, or scanned PDFs with no selectable text.
  OCR is not implemented.
- Configure chunk size and overlap; retain source filenames and page numbers
  as chunk metadata.
- Generate document and question embeddings using the official Google GenAI
  SDK and `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY`
  tasks respectively).
- Store normalized NumPy vectors alongside their text and source metadata.
  Embeddings are cached in the current session for unchanged PDF contents and
  chunk settings.
- Perform semantic search with NumPy cosine similarity and retrieve the top
  3–5 chunks. Scores below `0.15` are treated as no relevant result.
- Send retrieved passages and the question to Gemini for context-grounded
  answer generation.
- Display retrieved excerpts, cosine similarity scores, source document names,
  and page numbers; generated answers are instructed to cite their sources.
- Instruct Gemini to state when retrieved passages do not answer the question.
- Treat retrieved document text as untrusted reference data, not as system
  instructions.
- Show the RAG pipeline stages and document-processing status in the UI.

The vector index uses NumPy arrays; FAISS and ChromaDB are not used.

## 3. Complete RAG Architecture

```text
                         ┌─ Normal AI Chat ───────────────> Gemini response
Streamlit chat interface ┤
                         └─ Document Chat
                              │
                              v
PDF Upload → Text Extraction → Chunking → Embeddings → Vector Storage
                                                        │
                                                        v
Gemini Response ← Context-grounded prompt ← Top-k chunks ← Semantic Retrieval
                                                            ^
                                                            │
                                               User question embedding
```

The document pipeline is:

**PDF Upload → Text Extraction → Chunking → Embeddings → Vector Storage →
Semantic Retrieval → Gemini Response**

1. **PDF upload:** accept one or more PDF files.
2. **Text extraction:** extract text per page and retain page numbers. Files
   without extractable text (including scanned PDFs) are reported; OCR is not
   performed.
3. **Chunking:** split page text into configurable character-sized chunks with
   overlap. Each chunk retains its source filename and page number.
4. **Embeddings:** call Google's embedding API with `gemini-embedding-001` to
   embed document chunks and questions.
5. **Vector storage:** normalize document vectors and store them with the
   associated chunks and metadata in the current Streamlit session.
6. **Semantic retrieval:** compare the question vector to document vectors
   using cosine similarity, then select up to the configured top 3–5 chunks.
   Results below the `0.15` similarity threshold are not sent for answer
   generation.
7. **Gemini response:** add the retrieved passages to the user's question and
   call Gemini. The model is instructed to answer from those passages, cite
   source filenames and pages, and acknowledge when they do not contain the
   answer.

## 4. Technologies Used

- Python
- Streamlit
- Google Gemini API
- Google GenAI Python SDK (`google-genai`)
- NumPy
- PyPDF
- `python-dotenv`

## 5. Project Folder Structure

```text
Module-3-AI-Chat-Application/
├── app.py
├── requirements.txt
├── README.md
├── .env                    # Local API key; excluded from Git
├── .gitignore
└── .streamlit/
    └── config.toml         # Dark Streamlit theme
```

## 6. Installation and Setup

Use Python 3.10 or newer. From the project directory, create and activate a
virtual environment, then install the declared dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell prevents virtual environment activation, follow the activation
policy for your machine or use the environment's Python executable directly.

## 7. Gemini API Key Configuration

Create a `.env` file in the project root and add your key:

```dotenv
GEMINI_API_KEY=your_google_gemini_api_key
```

Get a key through Google AI Studio. Keep it private: do not hardcode it in
`app.py`, commit `.env`, or include it in screenshots. `.env` and Streamlit
secrets are excluded by `.gitignore`.

For Streamlit Community Cloud, configure `GEMINI_API_KEY` in the app's
**Settings → Secrets** instead of uploading a `.env` file. The app checks the
environment variable first and then Streamlit secrets. API requests send the
relevant question and, in Document Chat, retrieved PDF text to Google Gemini.
Requests may consume API quota or incur charges.

## 8. Running the Application

From the project directory, run:

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

- Choose **Normal AI Chat** for a regular Gemini conversation.
- Choose **Document Chat**, upload PDFs, and wait for document processing to
  finish before asking a question.
- Use the sidebar to adjust chat settings, chunk size, overlap, and the number
  of retrieved chunks.

## 9. Testing Instructions

There is currently no automated test suite in the repository. After installing
dependencies and configuring `GEMINI_API_KEY`, run the app and use this manual
smoke-test checklist:

1. In **Normal AI Chat**, send a message and a follow-up; verify that
   conversation history is used.
2. Change the system instruction or temperature and send another message.
3. Enable JSON response mode and request a structured response.
4. Check token usage after a successful Gemini response, then clear the
   conversation.
5. In **Document Chat**, upload a text-based PDF and verify extracted-page and
   generated-chunk counts.
6. Ask a question whose answer is present in the PDF; inspect the answer,
   retrieved passages, similarity scores, source filename, and page number.
7. Ask about information absent from the PDF and verify the response reports
   that it was not found in the uploaded documents.
8. Try an empty, scanned, password-protected, or corrupted PDF and verify that
   the app displays a useful processing error.

These checks make real Gemini API requests when you send chat messages or
process document embeddings; they can consume quota or incur charges. Avoid
including confidential documents unless you are permitted to send their
contents to the Gemini API.

## 10. Screenshots

Add screenshots here when available:

- Main interface and dark theme
- Module 3 normal chat and JSON response mode
- PDF upload and RAG pipeline status
- A document-grounded answer with retrieved sources and page references

## 11. Future Enhancements

- OCR for scanned PDFs.
- Persistent vector storage and conversation history.
- Delete or manage individual documents in the session index.
- Support additional document formats and document previews.
- Add automated unit and Streamlit interaction tests.
- Explore hybrid search and reranking.
