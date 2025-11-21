"""
Ingest files from data/ -> chunk -> embeddings -> FAISS vector store.

Usage:
    python ingest.py
"""
import os
import pickle
from pathlib import Path
from tqdm import tqdm

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

from config import DATA_DIR, VECTOR_STORE_DIR, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL, OPENAI_API_KEY
from utils import load_file, iterate_files_in_dir

# Ensure OPENAI_API_KEY present in environment
if OPENAI_API_KEY:
    os.environ.setdefault("OPENAI_API_KEY", OPENAI_API_KEY)

EMBEDDINGS = OpenAIEmbeddings(model=EMBEDDING_MODEL)

SPLITTER = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

INDEX_PATH = VECTOR_STORE_DIR / "faiss_index"
METADATA_PATH = VECTOR_STORE_DIR / "docstore.pkl"

def build_vector_store(recreate: bool = False):
    # 1) load docs
    docs_all = []
    for fpath in iterate_files_in_dir(DATA_DIR):
        docs = load_file(fpath)
        docs_all.extend(docs)

    if not docs_all:
        print("No documents found in data directory:", DATA_DIR)
        return None

    # 2) chunk
    chunks = []
    for d in tqdm(docs_all, desc="Chunking docs"):
        parts = SPLITTER.split_documents([d])
        chunks.extend(parts)

    # 3) build or add to FAISS
    try:
        if recreate or not INDEX_PATH.exists():
            print("Creating new FAISS index...")
            vectorstore = FAISS.from_documents(chunks, EMBEDDINGS)
        else:
            print("Loading existing FAISS index and adding documents...")
            vectorstore = FAISS.load_local(
    str(INDEX_PATH),
    EMBEDDINGS,
    allow_dangerous_deserialization=True
)
            # NOTE: No deduplication - duplicates may be added if ingesting same files twice
            vectorstore.add_documents(chunks)
    except Exception as e:
        print("Error while creating/loading FAISS. Rebuilding. Error:", e)
        vectorstore = FAISS.from_documents(chunks, EMBEDDINGS)

    # 4) persist
    vectorstore.save_local(str(INDEX_PATH))
    with open(METADATA_PATH, "wb") as f:
        pickle.dump({"num_chunks": len(chunks)}, f)

    print(f"Saved vectorstore to {INDEX_PATH} (num chunks: {len(chunks)})")
    return vectorstore

if __name__ == "__main__":
    # By default do not recreate; set recreate=True to force rebuild
    build_vector_store(recreate=False)
