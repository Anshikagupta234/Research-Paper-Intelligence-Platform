"""Hybrid search (dense + BM25) -> Reciprocal Rank Fusion -> cross-encoder rerank."""
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

import config
from knowledge_base import KnowledgeBase


def _tok(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self._bm25 = None
        self._docs: list[Document] = []
        self._reranker = None

    def invalidate(self):
        """Call after ingesting/deleting papers so BM25 is rebuilt."""
        self._bm25 = None

    def _ensure_bm25(self):
        if self._bm25 is None:
            self._docs = self.kb.all_documents()
            self._bm25 = BM25Okapi([_tok(d.page_content) for d in self._docs]) if self._docs else None

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = CrossEncoder(config.RERANK_MODEL)
        return self._reranker

    def _dense(self, query, paper_ids):
        flt = {"paper_id": {"$in": paper_ids}} if paper_ids else None
        if paper_ids and len(paper_ids) == 1:
            flt = {"paper_id": paper_ids[0]}
        return self.kb.db.similarity_search(query, k=config.DENSE_K, filter=flt)

    def _sparse(self, query, paper_ids):
        self._ensure_bm25()
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(_tok(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            d = self._docs[i]
            if paper_ids and d.metadata["paper_id"] not in paper_ids:
                continue
            if scores[i] <= 0:
                break
            out.append(d)
            if len(out) >= config.SPARSE_K:
                break
        return out

    def search(self, query: str, paper_ids: list[str] | None = None, top_n: int = 6) -> list[Document]:
        dense = self._dense(query, paper_ids)
        sparse = self._sparse(query, paper_ids)

        # Reciprocal Rank Fusion
        fused, by_id = {}, {}
        for results in (dense, sparse):
            for rank, d in enumerate(results):
                cid = d.metadata["chunk_id"]
                by_id[cid] = d
                fused[cid] = fused.get(cid, 0) + 1.0 / (config.RRF_K + rank + 1)
        candidates = [by_id[c] for c in sorted(fused, key=fused.get, reverse=True)][:30]
        if not candidates:
            return []

        # Cross-encoder rerank
        scores = self.reranker.predict([(query, d.page_content) for d in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [d for d, _ in ranked[:top_n]]
