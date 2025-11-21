import os
import streamlit as st
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

from config import VECTOR_STORE_DIR, OPENAI_API_KEY, TOP_K, LLM_MODEL, LLM_TEMPERATURE
from ingest import build_vector_store

# Ensure OPENAI_API_KEY in env
if OPENAI_API_KEY:
    os.environ.setdefault("OPENAI_API_KEY", OPENAI_API_KEY)

INDEX_PATH = VECTOR_STORE_DIR / "faiss_index"
EMBEDDINGS = OpenAIEmbeddings()

st.set_page_config(page_title="PDT_ANALYZER", layout="wide")
st.title("InsightPulse")

# -----------------------------
# Persistent Chat Session
# -----------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []  # list of {"role": "user/assistant", "content": text}

# Show conversation history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# -----------------------------
# Sidebar for ingestion
# -----------------------------
with st.sidebar:
    st.header("Controls")
    if st.button("(Re)ingest documents from data dir"):
        with st.spinner("Ingesting documents (this may take a while)..."):
            build_vector_store(recreate=True)
            st.success("Ingested and saved vector store.")
    top_k = st.number_input("Top K documents to retrieve", min_value=1, max_value=10, value=TOP_K)

# Load vectorstore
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
    st.info("No vector store found — please ingest documents first.")

# -----------------------------
# Chat Input
# -----------------------------
query = st.chat_input("Ask me anything about your documents...")

if query:
    # Add to session history
    st.session_state["messages"].append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.write(query)

    if not vectorstore:
        st.error("Vector store not loaded. Please ingest documents.")
    else:
        # Retrieve documents
        with st.spinner("Searching for relevant passages..."):
            results = vectorstore.similarity_search_with_score(query, k=top_k)

        contexts = []
        with st.expander("📄 Show Retrieved Passages"):
            for i, (doc, score) in enumerate(results):
                src = doc.metadata.get("source", "unknown")
                snippet = doc.page_content[:1200]
                st.markdown(f"**{i+1}. Source:** {src} — _score_: {score:.4f}")
                st.code(snippet, language="text")
                contexts.append(snippet)

        # Build augmented prompt
        prompt = (
            "You are a helpful assistant. Use the following retrieved passages from a knowledge base "
            "to answer the question. If the answer is not contained in the passages, say you don't know.\n\n"
            "Retrieved passages:\n\n"
            + "\n\n---\n\n".join(contexts)
            + f"\n\nQuestion: {query}\n\nAnswer concisely."
        )

        # LLM call
        with st.spinner("Thinking..."):
            llm = ChatOpenAI(model_name=LLM_MODEL, temperature=LLM_TEMPERATURE)
            response = llm.invoke([HumanMessage(content=prompt)])
            answer = response.content

        # Add assistant msg to session
        st.session_state["messages"].append({"role": "assistant", "content": answer})

        # Display assistant response
        with st.chat_message("assistant"):
            st.write(answer)
