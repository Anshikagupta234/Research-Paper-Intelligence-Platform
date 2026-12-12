"""ChromaDB wrapper + PDF ingestion with page-level metadata."""
import hashlib
from pathlib import Path

import fitz  # PyMuPDF
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


class KnowledgeBase:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBED_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
        self.db = Chroma(
            collection_name=config.COLLECTION,
            embedding_function=self.embeddings,
            persist_directory=str(config.CHROMA_DIR),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " "],
        )

    # ---------- ingestion ----------
    @staticmethod
    def _paper_id(path: Path) -> str:
        return hashlib.sha1(path.read_bytes()).hexdigest()[:10]

    @staticmethod
    def _title(doc: "fitz.Document", fallback: str) -> str:
        t = (doc.metadata or {}).get("title", "").strip()
        if len(t) > 5:
            return t
        for line in doc[0].get_text().splitlines():
            if len(line.strip()) > 10:
                return line.strip()[:120]
        return fallback

    def ingest_pdf(self, path: Path) -> dict:
        pid = self._paper_id(path)
        if pid in self.papers():
            return {"paper_id": pid, "status": "already indexed"}

        doc = fitz.open(path)
        title = self._title(doc, path.stem)
        chunks, ids = [], []
        for page_idx, page in enumerate(doc):
            text = page.get_text("text").strip()
            if not text:
                continue
            # Split PER PAGE so every chunk keeps an exact page number
            for i, piece in enumerate(self.splitter.split_text(text)):
                cid = f"{pid}-p{page_idx + 1}-c{i}"
                chunks.append(Document(
                    page_content=piece,
                    metadata={"paper_id": pid, "title": title,
                              "filename": path.name, "page": page_idx + 1,
                              "chunk_id": cid},
                ))
                ids.append(cid)
        if not chunks:
            return {"paper_id": pid, "status": "no extractable text (scanned PDF? use OCR)"}
        self.db.add_documents(chunks, ids=ids)
        return {"paper_id": pid, "title": title, "pages": len(doc),
                "chunks": len(chunks), "status": "indexed"}

    # ---------- inspection ----------
    def papers(self) -> dict:
        """{paper_id: {'title':..., 'filename':...}}"""
        data = self.db.get(include=["metadatas"])
        out = {}
        for m in data["metadatas"]:
            out.setdefault(m["paper_id"], {"title": m["title"], "filename": m["filename"]})
        return out

    def all_documents(self) -> list[Document]:
        data = self.db.get(include=["documents", "metadatas"])
        return [Document(page_content=t, metadata=m)
                for t, m in zip(data["documents"], data["metadatas"])]

    def delete_paper(self, paper_id: str):
        self.db.delete(where={"paper_id": paper_id})
