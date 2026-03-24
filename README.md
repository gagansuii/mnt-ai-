# Multilingual RAG Chatbot (Local Only)

This is a simple local-only RAG pipeline for Tamil and English. It uses:
- FAISS on-disk index
- Multilingual E5 embeddings
- IndicTrans2 translation (via HuggingFace models)
- Local open-source LLM via llama-cpp (optional, for demo)

## Quick Start

1. Create a virtual environment and install requirements.
2. Build the FAISS index from the English FAQ PDF.
3. Start the FastAPI server.

### Build Index

```powershell
cd rag_bot
python scripts/build_index.py --pdf "D:\mnt ai\MNT_Free_IAS_UPSC_FAQ_English - Draft.pdf"
```

### Run API

```powershell
cd rag_bot
uvicorn app.main:app --reload
```

### Test

```powershell
curl -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" -d '{"message":"What is the course duration?"}'
```

## Docker

Build and run with Docker Compose:

```powershell
cd rag_bot
docker compose up --build
```

This mounts the parent folder (`D:\mnt ai`) to `/workspace` inside the container and points
`PDF_PATH` at `/workspace/MNT_Free_IAS_UPSC_FAQ_English - Draft.pdf`.

Open:
- http://127.0.0.1:8000/ (Swagger UI)

## Notes

- If `LLM_MODEL_PATH` is not set, the system falls back to extractive answers (top chunk) to avoid hallucination.
- If you want real generative answers, provide a local GGUF model path and keep `LLM_BACKEND=llama_cpp`.
- Translation uses IndicTrans2 models. If needed, adjust language codes in `.env.example`.

## Environment Variables

See `.env.example` for all options.
