import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    GROQ_API_KEY: str = ""
    TAVILY_API_KEY: str = ""

    # Free & Fast Models
    LLM_MODEL: str = "llama-3.3-70b-versatile"
    FAST_LLM_MODEL: str = "llama-3.1-8b-instant"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # RAG Settings
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150

    # Paths
    KB_DIR: str = "knowledge_base"
    DATA_DIR: str = "storage"
    CHROMA_DIR: str = "storage/chroma_db"
    BM25_PATH: str = "storage/bm25_index.pkl"
    SQLITE_DB_PATH: str = "storage/chat_memory.db"
    INGESTED_LOG: str = "storage/ingested_files.txt"

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

os.makedirs(settings.KB_DIR, exist_ok=True)
os.makedirs(settings.DATA_DIR, exist_ok=True)
