import tempfile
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

def save_uploaded_file(uploaded_file):
    """
    Save an uploaded Streamlit file to a temporary file
    and return the local temporary file path.
    """
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        return Path(tmp.name)


def load_any_file(file_path: Path) -> List[Document]:
    """
    Load PDF/DOCX/TXT/MD using correct loader.
    Used for uploaded files.
    """
    ext = file_path.suffix.lower()

    try:
        if ext == ".pdf":
            docs = PyPDFLoader(str(file_path)).load()
        elif ext in [".txt", ".md"]:
            docs = TextLoader(str(file_path), encoding="utf-8").load()
        elif ext == ".docx":
            docs = Docx2txtLoader(str(file_path)).load()
        else:
            raise ValueError(f"Unsupported file type: {file_path}")

        # Add metadata
        for d in docs:
            d.metadata = d.metadata or {}
            d.metadata["source"] = file_path.name

        return docs

    except Exception as e:
        print(f"Failed to load uploaded file {file_path}: {e}")
        return []
