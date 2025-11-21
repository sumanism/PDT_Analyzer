from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from typing import List
from langchain_core.documents import Document

def load_file(filepath: Path) -> List[Document]:
    """
    Load a single file into a list of LangChain Document objects.
    Supports: .pdf, .txt, .md, .docx
    """
    suffix = filepath.suffix.lower()
    try:
        if suffix == ".pdf":
            loader = PyPDFLoader(str(filepath))
            docs = loader.load()
        elif suffix in {".txt", ".md"}:
            loader = TextLoader(str(filepath), encoding="utf-8")
            docs = loader.load()
        elif suffix == ".docx":
            loader = Docx2txtLoader(str(filepath))
            docs = loader.load()
        else:
            # Try text loader as fallback
            loader = TextLoader(str(filepath), encoding="utf-8")
            docs = loader.load()
    except Exception as e:
        print(f"Failed to load {filepath}: {e}")
        docs = []
    # Attach source metadata
    for d in docs:
        if d.metadata is None:
            d.metadata = {}
        d.metadata["source"] = str(filepath)
    return docs

def iterate_files_in_dir(base_dir: Path):
    """
    Yield supported files under base_dir recursively.
    """
    for p in base_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md", ".docx"}:
            yield p
