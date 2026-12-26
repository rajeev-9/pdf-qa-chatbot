"""Step 1: read a PDF and cut it into small passages."""

from dataclasses import dataclass

from pypdf import PdfReader


@dataclass(frozen=True)
class Passage:
    text: str
    source: str  # file name
    page: int  # starts at 1, like a page number in a PDF viewer


def split_words(text: str, size: int = 180, overlap: int = 40) -> list[str]:
    """Cut text into pieces of `size` words. Neighbours share `overlap` words,
    so a sentence cut at the end of one piece is still whole in the next."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    words = text.split()
    pieces = []
    for start in range(0, len(words), size - overlap):
        pieces.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return pieces


def read_pdf(file, name: str) -> list[Passage]:
    """Return the passages in a PDF. Scanned pages have no text, so they give none."""
    passages = []
    for number, page in enumerate(PdfReader(file).pages, start=1):
        for piece in split_words(page.extract_text() or ""):
            passages.append(Passage(piece, name, number))
    return passages
