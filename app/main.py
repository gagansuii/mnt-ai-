from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.api.chat import router as chat_router

app = FastAPI(title="Multilingual RAG Chatbot", version="0.1.0")
app.include_router(chat_router, prefix="/api")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return RedirectResponse(url="/docs")
