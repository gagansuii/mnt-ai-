from pathlib import Path
from typing import List


def extract_pages(pdf_path: Path) -> List[str]:
    try:
        import pdfplumber

        pages: List[str] = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
        return pages
    except Exception:
        pass

    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages: List[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return pages
