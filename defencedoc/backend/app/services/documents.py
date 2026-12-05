"""Document extraction and cleaning. The original upload is never modified."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .textutils import sha256


def extract_pages(path: Path) -> tuple[list[str], str]:
    """Return (pages, method). Tries PyMuPDF, then pdfplumber for PDFs."""
    ext = path.suffix.lower()
    if ext == ".txt":
        return [path.read_text(encoding="utf-8", errors="replace")], "plain-text"
    if ext == ".docx":
        import docx  # python-docx
        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return ["\n".join(parts)], "python-docx"
    if ext == ".pdf":
        try:
            import fitz  # PyMuPDF
            with fitz.open(str(path)) as doc:
                pages = [pg.get_text("text") for pg in doc]
            if sum(len(p.strip()) for p in pages) > 50:
                return pages, "pymupdf"
        except ImportError:
            pass
        try:
            import pdfplumber
            with pdfplumber.open(str(path)) as pdf:
                pages = [(pg.extract_text() or "") for pg in pdf.pages]
            if sum(len(p.strip()) for p in pages) > 50:
                return pages, "pdfplumber"
        except ImportError:
            pass
        raise ValueError("No extractable text layer. The PDF may be scanned; enable optional OCR (pytesseract) "
                         "or install PyMuPDF/pdfplumber.")
    raise ValueError(f"Unsupported file type: {ext}")


_PAGE_NO = re.compile(r"^\s*(page\s+)?\d{1,4}(\s+of\s+\d{1,4})?\s*$", re.I)


_PAGE_WORD = re.compile(r"\b(page|pg|p\.)\s*\d+", re.I)


def _hf_key(line: str) -> str:
    """Exact text, except digits are masked only for 'Page N' style running headers/footers."""
    return re.sub(r"\d+", "#", line) if _PAGE_WORD.search(line) else line


def clean_pages(pages: list[str]) -> tuple[list[str], dict]:
    """Remove repeated headers/footers (lines on >=50% of pages, >=3 pages) and bare page numbers.

    Conservative: only short lines (<=120 chars) are candidates; tables and headings stay.
    """
    removed: Counter = Counter()
    repeated: set[str] = set()
    if len(pages) >= 3:
        c: Counter = Counter()
        for pg in pages:
            lines = [l.strip() for l in pg.splitlines() if l.strip()]
            if len(lines) < 6:
                continue  # too short to tell header/footer from body; leave untouched
            edge = set(lines[:2] + lines[-2:])
            for l in edge:
                if len(l) <= 120 and not _PAGE_NO.match(l):
                    c[_hf_key(l)] += 1
        repeated = {k for k, v in c.items() if v >= max(3, len(pages) * 0.5)}
    out = []
    for pg in pages:
        keep = []
        for l in pg.splitlines():
            s = l.strip()
            if _PAGE_NO.match(s):
                removed["page_numbers"] += 1
                continue
            if s and _hf_key(s) in repeated:
                removed["header_footer"] += 1
                continue
            keep.append(l.rstrip())
        text = "\n".join(keep)
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line wraps
        text = re.sub(r"\n{3,}", "\n\n", text)
        out.append(text.strip())
    return out, dict(removed)


def process_file(path: Path) -> dict:
    pages, method = extract_pages(path)
    cleaned, removed = clean_pages(pages)
    full = "\n\n".join(f"[[page {i+1}]]\n{p}" for i, p in enumerate(cleaned))
    return {"pages": cleaned, "page_count": len(pages), "method": method, "removed": removed,
            "text": full, "content_hash": sha256("\n".join(cleaned))}


def chunk_pages(pages: list[str], max_words: int = 180, overlap: int = 30) -> list[dict]:
    """Split pages into overlapping word chunks keeping page provenance."""
    chunks = []
    for pno, pg in enumerate(pages, start=1):
        toks = pg.split()
        if not toks:
            continue
        step = max_words - overlap
        for start in range(0, len(toks), step):
            piece = toks[start:start + max_words]
            chunks.append({"page": pno, "text": " ".join(piece)})
            if start + max_words >= len(toks):
                break
    return chunks
