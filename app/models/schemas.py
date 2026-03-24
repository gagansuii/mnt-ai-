from typing import List, Optional

from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    score: float
    text: str
    page: Optional[int] = None
    chunk_id: Optional[int] = None
    question: Optional[str] = None
    answer: Optional[str] = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)


class ChatResponse(BaseModel):
    answer: str
    language: str
    sources: List[SourceChunk]
