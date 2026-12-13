import os
import pickle
from typing import List
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from app.config import settings
from app.ingestion import get_vector_store

reranker = CrossEncoder(settings.RERANKER_MODEL, device="cpu")

def multi_query_hybrid_retrieve(queries: List[str], original_query: str, top_k: int = 5) -> List[Document]:
    """
    Runs Hybrid Search (Dense ChromaDB + Sparse BM25) across multiple rewritten queries,
    deduplicates all chunks, and re-ranks against the original query using Cross-Encoder.
    """
    vector_store = get_vector_store()
    seen = set()
    combined_docs: List[Document] = []

    bm25 = None
    all_chunks: List[Document] = []
    if os.path.exists(settings.BM25_PATH):
        with open(settings.BM25_PATH, "rb") as f:
            data = pickle.load(f)
            bm25 = data["bm25"]
            all_chunks = data["chunks"]

    for q in queries:
        # 1. Dense Search
        dense_docs = vector_store.similarity_search(q, k=6)
        for doc in dense_docs:
            h = hash(doc.page_content.strip())
            if h not in seen:
                seen.add(h)
                combined_docs.append(doc)

        # 2. Sparse BM25 Search
        if bm25 and all_chunks:
            tokenized_q = q.lower().split()
            scores = bm25.get_scores(tokenized_q)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:6]
            for i in top_indices:
                if scores[i] > 0:
                    doc = all_chunks[i]
                    h = hash(doc.page_content.strip())
                    if h not in seen:
                        seen.add(h)
                        combined_docs.append(doc)

    if not combined_docs:
        return []

    # 3. Cross-Encoder Re-ranking against original user intent
    pairs = [[original_query, doc.page_content] for doc in combined_docs]
    rerank_scores = reranker.predict(pairs)

    scored_docs = sorted(zip(rerank_scores, combined_docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored_docs[:top_k]]
