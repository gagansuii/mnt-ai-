from functools import lru_cache
from typing import List, Tuple

from app.core.config import settings
from app.core.embeddings import E5Embedder
from app.core.language import detect_language
from app.core.llm import LLMClient
from app.core.translator import IndicTrans2Translator
from app.core.vectordb import FaissVectorDB

PROMPT_TEMPLATE = """You are a QA assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "No relevant content found." Do not add anything else.

Context:
{context}

Question: {question}
Answer:"""


class RagPipeline:
    def __init__(self):
        self.embedder = E5Embedder()
        self.db = FaissVectorDB(settings.vector_index_path, settings.vector_meta_path)
        self.translator = IndicTrans2Translator()
        self.llm = LLMClient()

    def answer(self, user_text: str, top_k: int = None) -> Tuple[str, List[dict], str]:
        lang = detect_language(user_text)

        query_en = user_text
        if lang == "ta":
            query_en = self.translator.translate(user_text, "ta", "en")
        elif lang == "mixed":
            query_en = self.translator.translate_mixed_ta_en(user_text)

        q_emb = self.embedder.embed_queries([query_en])
        results = self.db.search(q_emb, top_k or settings.top_k)

        if not results or results[0]["score"] < settings.score_threshold:
            msg = "No relevant content found."
            if lang == "ta":
                msg = self.translator.translate(msg, "en", "ta")
            return msg, results, lang

        context = "\n\n".join([f"[{i+1}] {r['text']}" for i, r in enumerate(results)])
        prompt = PROMPT_TEMPLATE.format(context=context, question=query_en)

        fallback_answer = results[0].get("answer") or results[0].get("text", "")
        answer_en = self.llm.generate(prompt, fallback_answer=fallback_answer)

        if lang == "ta":
            answer = self.translator.translate(answer_en, "en", "ta")
        else:
            answer = answer_en

        return answer, results, lang


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    return RagPipeline()
