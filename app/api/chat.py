from fastapi import APIRouter, HTTPException

from app.core.rag_pipeline import get_pipeline
from app.models.schemas import ChatRequest, ChatResponse

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    pipeline = get_pipeline()
    try:
        answer, sources, language = pipeline.answer(req.message, top_k=req.top_k)
        return ChatResponse(answer=answer, language=language, sources=sources)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
