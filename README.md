# InsightPulse

InsightPulse is an interactive Retrieval-Augmented Generation (RAG) system built using Streamlit, FAISS, LangChain, and OpenAI.
It enables users to upload documents directly from the UI, automatically ingest and embed them, and query the generated knowledge base through a conversational interface.
All ingestion happens through the UI, and no local or manual ingestion is required.

---

## Features

### Document Ingestion

* Upload PDF, DOCX, TXT, or MD files directly from the user interface.
* Two ingestion modes:

  * Add to existing vector store.
  * Rebuild a fresh vector store by deleting previous embeddings.
* Automatic chunking of documents.
* Automatic embedding using OpenAI embeddings.
* FAISS is used as the local vector store.
* No ingestion from local directories; ingestion is fully UI-driven.

### Retrieval and Question Answering

* Uses FAISS similarity search to retrieve top relevant chunks.
* Retrieved passages are shown in a collapsible section.
* Answers are generated with OpenAI Chat models, augmented with retrieved context.
* Persistent chat history during the session.
* Displays retrieved sources and similarity scores.

### User Interface

* Clean Streamlit UI with sidebar controls.
* Single-button system for building/updating the knowledge base.
* Graceful handling when the vector store is empty.
* Chat-style interface for questions and responses.

---

## Project Structure

```
project/
├── app.py                      # Streamlit application
├── utils.py                    # File handlers, loaders, temp storage
├── config.py                   # Configuration (paths, model names, etc.)
├── ingest.py                   # Legacy ingestion script (optional)
├── vector_store/               # FAISS index directory (auto-created)
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Create and activate a virtual environment

```
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Set OpenAI API key

```
export OPENAI_API_KEY="your_api_key_here"
```

or add it to your shell profile.

---

## Running the Application

Start the Streamlit application with:

```
streamlit run app.py
```

The web UI will open in your default browser.

---

## Usage

### Building the Knowledge Base

1. Open the sidebar.
2. Upload one or more of the supported file types (PDF, DOCX, TXT, MD).
3. Select an ingestion mode:

   * Add to existing store.
   * Rebuild fresh store.
4. Press "Build Knowledge Base".
5. The system will:

   * Save uploaded files temporarily.
   * Load and parse documents.
   * Chunk them using a text splitter.
   * Embed them using OpenAI.
   * Save/update FAISS index.

### Asking Questions

1. Type a question into the chat input.
2. The system retrieves the most relevant document chunks from the FAISS index.
3. Retrieved passages are shown in a collapsible area.
4. The model generates a response based only on the retrieved passages.
5. Chat history is kept persistent for the duration of the session.

---

## Notes and Recommendations

* Ensure that the internet connection is stable while processing embeddings.
* The first indexing might take time depending on the file sizes.
* If the FAISS index folder is deleted manually, you must rebuild the knowledge base through the UI.
* Only UI-based ingestion is supported; ingestion from local directories is intentionally removed.

---

## Future Enhancements (Optional)

* Delete or manage specific documents in the vector store.
* Display list of stored documents and chunk counts.
* Offline embeddings using local models (e.g., bge-small).
* Streaming responses from the LLM.
* Highlight matched text segments in retrieved chunks.

---

This completes the full `README.md` file. Let me know if you want a version formatted for GitHub releases, documentation sites, or internal engineering handbooks.
