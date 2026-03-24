import argparse
import sys
from pathlib import Path
from typing import List, Dict

# Ensure project root is on sys.path when running as a script.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.chunker import extract_qa_pairs, chunk_paragraphs
from app.core.config import settings
from app.core.embeddings import E5Embedder
from app.core.pdf_loader import extract_pages
from app.core.vectordb import FaissVectorDB


def build_chunks(pdf_path: Path) -> List[Dict]:
    pages = extract_pages(pdf_path)
    chunks: List[Dict] = []

    for i, text in enumerate(pages):
        pairs = extract_qa_pairs(text)
        for pair in pairs:
            qa_text = f"Q: {pair['question']}\nA: {pair['answer']}"
            chunks.append({
                "text": qa_text,
                "question": pair["question"],
                "answer": pair["answer"],
                "page": i + 1,
            })

    if chunks:
        return chunks

    full_text = "\n\n".join(pages)
    for i, chunk in enumerate(chunk_paragraphs(full_text)):
        chunks.append({
            "text": chunk,
            "question": None,
            "answer": None,
            "page": None,
        })

    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", default=str(settings.pdf_path))
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    chunks = build_chunks(pdf_path)
    for idx, c in enumerate(chunks):
        c["chunk_id"] = idx

    texts = [c["text"] for c in chunks]
    embedder = E5Embedder()
    embeddings = embedder.embed_passages(texts)

    db = FaissVectorDB(settings.vector_index_path, settings.vector_meta_path)
    settings.vector_index_path.parent.mkdir(parents=True, exist_ok=True)
    db.build(embeddings, chunks)

    print(f"Built index with {len(chunks)} chunks")
    print(f"Index: {settings.vector_index_path}")
    print(f"Meta:  {settings.vector_meta_path}")


if __name__ == "__main__":
    main()
