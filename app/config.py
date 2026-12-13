import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    GROQ_API_KEY: str = ""
    TAVILY_API_KEY: str = ""

    # Active Groq Models
    LLM_MODEL: str = "openai/gpt-oss-120b"
    FAST_LLM_MODEL: str = "openai/gpt-oss-20b"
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
    UI_HISTORY_DB: str = "storage/ui_sessions.db"
    TICKETS_PATH: str = "storage/tickets.json"
    INGESTED_LOG: str = "storage/ingested_files.txt"

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

os.makedirs(settings.KB_DIR, exist_ok=True)
os.makedirs(settings.DATA_DIR, exist_ok=True)
