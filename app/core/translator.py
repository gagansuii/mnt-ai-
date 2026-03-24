from functools import lru_cache
from typing import List
import logging
import re

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.core.config import settings

LANG_CODE = {
    "en": settings.indictrans2_lang_en,
    "ta": settings.indictrans2_lang_ta,
}


class IndicTrans2Translator:
    def __init__(self):
        self.device = settings.device
        self.model_indic_en = settings.indictrans2_model_indic_en
        self.model_en_indic = settings.indictrans2_model_en_indic
        self.logger = logging.getLogger(__name__)

    @lru_cache(maxsize=2)
    def _load(self, model_name: str):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        except Exception as exc:
            msg = (
                "Failed to load IndicTrans2 model/tokenizer. "
                "Make sure dependencies are installed: sentencepiece, protobuf, sacremoses. "
                "If you are offline, download the model first or set HF_HOME/HF_HUB_CACHE."
            )
            self.logger.exception(msg)
            raise RuntimeError(msg) from exc
        model.to(self.device)
        model.eval()
        return tokenizer, model

    def _translate_batch(self, texts: List[str], src: str, tgt: str) -> List[str]:
        model_name = self.model_indic_en if src != "en" else self.model_en_indic
        tokenizer, model = self._load(model_name)

        if hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = LANG_CODE[src]
        if hasattr(tokenizer, "tgt_lang"):
            tokenizer.tgt_lang = LANG_CODE[tgt]

        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=256)
        return tokenizer.batch_decode(outputs, skip_special_tokens=True)

    def translate(self, text: str, src: str, tgt: str) -> str:
        if src == tgt:
            return text
        return self._translate_batch([text], src, tgt)[0]

    def translate_mixed_ta_en(self, text: str) -> str:
        parts = re.split(r"([\u0B80-\u0BFF]+)", text)
        tamil_segments = [p for i, p in enumerate(parts) if i % 2 == 1 and p.strip()]
        if not tamil_segments:
            return text

        translated = self._translate_batch(tamil_segments, "ta", "en")
        t_idx = 0
        for i in range(len(parts)):
            if i % 2 == 1 and parts[i].strip():
                parts[i] = translated[t_idx]
                t_idx += 1

        return "".join(parts)
