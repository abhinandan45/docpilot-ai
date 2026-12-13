import os
import pickle
from typing import List
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from app.config import settings
from app.ingestion import get_vector_store

reranker = CrossEncoder(settings.RERANKER_MODEL, device="cpu")

def hybrid_retrieve_and_rerank(query: str, top_k: int = 4) -> List[Document]:
    vector_store = get_vector_store()
    dense_docs = vector_store.similarity_search(query, k=10)

    sparse_docs: List[Document] = []
    if os.path.exists(settings.BM25_PATH):
        with open(settings.BM25_PATH, "rb") as f:
            data = pickle.load(f)
            bm25 = data["bm25"]
            all_chunks: List[Document] = data["chunks"]
            tokenized_query = query.lower().split()
            scores = bm25.get_scores(tokenized_query)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:10]
            sparse_docs = [all_chunks[i] for i in top_indices if scores[i] > 0]

    seen = set()
    combined_docs: List[Document] = []
    for doc in dense_docs + sparse_docs:
        h = hash(doc.page_content.strip())
        if h not in seen:
            seen.add(h)
            combined_docs.append(doc)

    if not combined_docs:
        return []

    pairs = [[query, doc.page_content] for doc in combined_docs]
    rerank_scores = reranker.predict(pairs)

    scored_docs = sorted(zip(rerank_scores, combined_docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored_docs[:top_k]]
