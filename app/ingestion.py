import os
import pickle
from typing import List
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from app.config import settings

embedding_model = HuggingFaceEmbeddings(
    model_name=settings.EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

def get_vector_store() -> Chroma:
    return Chroma(
        collection_name="enterprise_docs",
        embedding_function=embedding_model,
        persist_directory=settings.CHROMA_DIR
    )

def ingest_document(file_path: str, original_filename: str) -> int:
    loader = PyMuPDFLoader(file_path)
    raw_docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = text_splitter.split_documents(raw_docs)

    for idx, chunk in enumerate(chunks):
        page = chunk.metadata.get("page", 0) + 1
        chunk.metadata["source"] = f"{original_filename} (Page {page})"
        chunk.metadata["chunk_id"] = f"{original_filename}_chunk_{idx}"

    vector_store = get_vector_store()
    vector_store.add_documents(chunks)
    _update_bm25_index(chunks)
    _mark_file_ingested(original_filename)

    return len(chunks)

def _update_bm25_index(new_chunks: List[Document]) -> None:
    existing_chunks: List[Document] = []
    if os.path.exists(settings.BM25_PATH):
        with open(settings.BM25_PATH, "rb") as f:
            data = pickle.load(f)
            existing_chunks = data.get("chunks", [])

    all_chunks = existing_chunks + new_chunks
    tokenized_corpus = [doc.page_content.lower().split() for doc in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    with open(settings.BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": all_chunks}, f)

def _mark_file_ingested(filename: str) -> None:
    with open(settings.INGESTED_LOG, "a", encoding="utf-8") as f:
        f.write(filename + "\n")

def ingest_preloaded_kb() -> None:
    already_ingested = set()
    if os.path.exists(settings.INGESTED_LOG):
        with open(settings.INGESTED_LOG, "r", encoding="utf-8") as f:
            already_ingested = {line.strip() for line in f if line.strip()}

    for fname in os.listdir(settings.KB_DIR):
        if fname.lower().endswith(".pdf") and fname not in already_ingested:
            fpath = os.path.join(settings.KB_DIR, fname)
            print(f"[Startup Ingestion] Indexing: {fname}...")
            count = ingest_document(fpath, fname)
            print(f"[Startup Ingestion] Done {fname} ({count} chunks).")
