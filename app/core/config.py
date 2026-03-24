from dataclasses import dataclass
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"


@dataclass(frozen=True)
class Settings:
    embed_model: str = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-base")
    device: str = os.getenv("DEVICE", "cpu")

    vector_index_path: Path = Path(os.getenv("VECTOR_INDEX_PATH", str(DATA_DIR / "faiss.index")))
    vector_meta_path: Path = Path(os.getenv("VECTOR_META_PATH", str(DATA_DIR / "faiss.meta.json")))

    top_k: int = int(os.getenv("TOP_K", "4"))
    score_threshold: float = float(os.getenv("SCORE_THRESHOLD", "0.2"))

    pdf_path: Path = Path(os.getenv("PDF_PATH", r"D:\mnt ai\MNT_Free_IAS_UPSC_FAQ_English - Draft.pdf"))

    indictrans2_backend: str = os.getenv("INDICTRANS2_BACKEND", "hf")
    indictrans2_model_indic_en: str = os.getenv("INDICTRANS2_MODEL_INDIC_EN", "ai4bharat/indictrans2-indic-en")
    indictrans2_model_en_indic: str = os.getenv("INDICTRANS2_MODEL_EN_INDIC", "ai4bharat/indictrans2-en-indic")
    indictrans2_lang_ta: str = os.getenv("INDICTRANS2_LANG_TA", "tam_Taml")
    indictrans2_lang_en: str = os.getenv("INDICTRANS2_LANG_EN", "eng_Latn")

    llm_backend: str = os.getenv("LLM_BACKEND", "llama_cpp")
    llm_model_path: str = os.getenv("LLM_MODEL_PATH", "")
    llm_n_ctx: int = int(os.getenv("LLM_N_CTX", "4096"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "256"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    llm_n_threads: int = int(os.getenv("LLM_N_THREADS", "8"))
    llm_n_gpu_layers: int = int(os.getenv("LLM_N_GPU_LAYERS", "0"))


settings = Settings()
