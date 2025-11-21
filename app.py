import os
import streamlit as st
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

from utils import save_uploaded_file, load_any_file
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    VECTOR_STORE_DIR,
    OPENAI_API_KEY,
    TOP_K,
    LLM_MODEL,
    LLM_TEMPERATURE
)

# ---------------------------------------------------
# Environment Setup
# ---------------------------------------------------
if OPENAI_API_KEY:
    os.environ.setdefault("OPENAI_API_KEY", OPENAI_API_KEY)

INDEX_PATH = VECTOR_STORE_DIR / "faiss_index"
EMBEDDINGS = OpenAIEmbeddings()

# ---------------------------------------------------
# Page Config
# ---------------------------------------------------
st.set_page_config(page_title="InsightPulse", layout="wide")
st.title("InsightPulse — Your AI Knowledge Engine")

# ---------------------------------------------------
# Persistent Chat Session
# ---------------------------------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Display history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


# ---------------------------------------------------
# File Upload → Chunk → Embeddings → FAISS
# ---------------------------------------------------
def process_uploaded_files(files, mode):
    local_paths = [save_uploaded_file(f) for f in files]

    all_docs = []
    for p in local_paths:
        docs = load_any_file(p)
        for d in docs:
            d.metadata = {"source": p.name}
        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(all_docs)

    # Fresh or add mode
    if mode == "Rebuild (fresh store)" or not INDEX_PATH.exists():
        vs = FAISS.from_documents(chunks, EMBEDDINGS)
    else:
        vs = FAISS.load_local(
            str(INDEX_PATH),
            EMBEDDINGS,
            allow_dangerous_deserialization=True
        )
        vs.add_documents(chunks)

    vs.save_local(str(INDEX_PATH))


# ---------------------------------------------------
# Sidebar (UI-based ingestion only)
# ---------------------------------------------------
with st.sidebar:
    st.header("Knowledge Base Builder")

    uploaded_files = st.file_uploader(
        "Upload PDF / DOCX / TXT / MD",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True
    )

    ingest_mode = st.radio(
        "Ingestion Mode:",
        ["Add to existing store", "Rebuild (fresh store)"]
    )

    if st.button("📥 Build Knowledge Base"):
        if not uploaded_files:
            st.warning("Upload at least one document first.")
        else:
            with st.spinner("Processing and embedding documents..."):
                process_uploaded_files(uploaded_files, ingest_mode)
            st.success("Knowledge base updated successfully!")

    st.divider()

    top_k = st.number_input(
        "Top K results",
        min_value=1,
        max_value=10,
        value=TOP_K
    )


# ---------------------------------------------------
# Load Vector Store
# ---------------------------------------------------
vectorstore = None

if INDEX_PATH.exists():
    try:
        vectorstore = FAISS.load_local(
            str(INDEX_PATH),
            EMBEDDINGS,
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        st.error(f"Failed to load vector store: {e}")
else:
    st.warning("⚠ No knowledge base found. Upload documents to create one.")


# ---------------------------------------------------
# Chat Input
# ---------------------------------------------------
query = st.chat_input("Ask your question...")

if query:
    st.session_state["messages"].append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.write(query)

    if not vectorstore:
        with st.chat_message("assistant"):
            st.write("⚠ No knowledge base available. Upload documents first.")
        st.stop()

    # Retrieve top-K related chunks
    with st.spinner("Searching knowledge base..."):
        results = vectorstore.similarity_search_with_score(query, k=top_k)

    contexts = []
    with st.expander("📄 Show Retrieved Passages"):
        for i, (doc, score) in enumerate(results):
            snippet = doc.page_content[:1000]
            src = doc.metadata.get("source", "Unknown")
            st.markdown(f"### {i+1}. Source: `{src}` — Score: {score:.4f}")
            st.code(snippet)
            contexts.append(snippet)

    # Construct augmented prompt
    prompt = (
        "Use only the information from the retrieved passages to answer the question.\n"
        "If the answer is not found, say you don't know.\n\n"
        "Retrieved Passages:\n"
        + "\n\n---\n\n".join(contexts)
        + f"\n\nQuestion: {query}\n\nAnswer:"
    )

    # Generate answer
    with st.spinner("Generating answer..."):
        llm = ChatOpenAI(model_name=LLM_MODEL, temperature=LLM_TEMPERATURE)
        response = llm.invoke([HumanMessage(content=prompt)])
        answer = response.content

    st.session_state["messages"].append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.write(answer)
