from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings


class E5Embedder:
    def __init__(self):
        self.model = SentenceTransformer(settings.embed_model, device=settings.device)

    def embed_passages(self, texts: List[str]) -> np.ndarray:
        passages = ["passage: " + t for t in texts]
        emb = self.model.encode(
            passages,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return emb.astype("float32")

    def embed_queries(self, texts: List[str]) -> np.ndarray:
        queries = ["query: " + t for t in texts]
        emb = self.model.encode(
            queries,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return emb.astype("float32")
