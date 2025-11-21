from pathlib import Path
import os

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # recommend: export OPENAI_API_KEY before running

# Ingestion settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "text-embedding-3-small"   # OpenAI embedding model (change if needed)

# Retrieval / LLM
TOP_K = 4
LLM_MODEL = "gpt-4o-mini"   # replace with model available in your account
LLM_TEMPERATURE = 0.0

# Ensure data dir exists
DATA_DIR.mkdir(exist_ok=True, parents=True)
VECTOR_STORE_DIR.mkdir(exist_ok=True, parents=True)
