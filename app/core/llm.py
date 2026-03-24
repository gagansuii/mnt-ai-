from app.core.config import settings


class LLMClient:
    def __init__(self):
        self.backend = settings.llm_backend
        self.model_path = settings.llm_model_path
        self.llm = None

        if self.backend == "llama_cpp" and self.model_path:
            from llama_cpp import Llama

            self.llm = Llama(
                model_path=self.model_path,
                n_ctx=settings.llm_n_ctx,
                n_threads=settings.llm_n_threads,
                n_gpu_layers=settings.llm_n_gpu_layers,
            )
        else:
            self.backend = "extractive"

    def generate(self, prompt: str, fallback_answer: str) -> str:
        if self.backend == "extractive":
            return fallback_answer

        output = self.llm(
            prompt,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
        )
        text = output["choices"][0]["text"].strip()
        return text or fallback_answer
