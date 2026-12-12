import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
CHROMA_DIR = DATA_DIR / "chroma"
for d in (PDF_DIR, CHROMA_DIR):
    d.mkdir(parents=True, exist_ok=True)

COLLECTION = "papers"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"                 # local, free
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # local cross-encoder
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RRF_K = 60            # reciprocal-rank-fusion constant
DENSE_K = 20          # candidates from vector search
SPARSE_K = 20         # candidates from BM25
