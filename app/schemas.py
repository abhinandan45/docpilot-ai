from typing import List, Literal
from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique user session ID")
    query: str = Field(..., min_length=1, description="User query or command")

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: List[str] = []
    route_taken: str
    tools_used: List[str] = []

class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    message: str

class RouteDecision(BaseModel):
    route: Literal["general_chat", "knowledge_or_action"] = Field(
        ...,
        description="Choose 'general_chat' for greetings/chitchat. Choose 'knowledge_or_action' for document questions, web search, calculations, or actions/tools."
    )

class GradeDocuments(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        ...,
        description="'yes' if retrieved documents contain useful info for the query, else 'no'."
    )
