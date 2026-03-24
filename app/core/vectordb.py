import json
from pathlib import Path
from typing import List, Dict

import faiss
import numpy as np


class FaissVectorDB:
    def __init__(self, index_path: Path, meta_path: Path):
        self.index_path = index_path
        self.meta_path = meta_path
        self.index = None
        self.meta: List[Dict] = []

    def build(self, embeddings: np.ndarray, meta: List[Dict]):
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be 2D")
        if embeddings.shape[0] != len(meta):
            raise ValueError("Embeddings and meta size mismatch")

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, str(self.index_path))

        self.meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self):
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Meta file not found: {self.meta_path}")

        self.index = faiss.read_index(str(self.index_path))
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def search(self, query_embedding: np.ndarray, top_k: int) -> List[Dict]:
        if self.index is None:
            self.load()

        scores, idxs = self.index.search(query_embedding, top_k)
        results: List[Dict] = []

        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            item = dict(self.meta[idx])
            item["score"] = float(score)
            results.append(item)
        return results
