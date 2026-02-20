from typing import List
import PyPDF2
import re


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def process_pdf(path: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Extract text from PDF, clean and chunk into overlapping segments.

    Returns list of text chunks.
    """
    reader = PyPDF2.PdfReader(path)
    pages = []
    for p in reader.pages:
        text = p.extract_text() or ""
        pages.append(_clean_text(text))

    full_text = "\n\n".join([p for p in pages if p])
    chunks = []
    length = len(full_text)
    if length == 0:
        return []

    start = 0
    while start < length:
        end = min(start + chunk_size, length)
        chunk = full_text[start:end]
        chunks.append(chunk)
        if end == length:
            break
        start = end - overlap

    return chunks
