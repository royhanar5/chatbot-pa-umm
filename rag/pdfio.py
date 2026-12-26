"""Ekstraksi teks PDF per halaman dan pembersihan header/footer."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path


def read_pages(pdf_path: str | Path) -> list[str]:
    """Teks mentah per halaman (indeks 0 = halaman 1). Memakai PyMuPDF bila ada, jika tidak pypdf."""
    try:
        try:
            import pymupdf as fitz  # PyMuPDF >= 1.24
        except ImportError:
            import fitz
        with fitz.open(str(pdf_path)) as doc:
            return [p.get_text("text") for p in doc]
    except ImportError:
        from pypdf import PdfReader
        return [(p.extract_text() or "") for p in PdfReader(str(pdf_path)).pages]


def _norm_line(s: str) -> str:
    s = re.sub(r"\d+", "#", s.strip().lower())
    return re.sub(r"\s+", " ", s)


def clean_pages(pages: list[str], min_ratio: float = 0.4) -> list[str]:
    """Hapus baris yang berulang di banyak halaman (header/footer), nomor halaman, dan sambungkan
    kata yang terpotong tanda hubung di akhir baris."""
    counts: Counter = Counter()
    for p in pages:
        lines = [l for l in p.splitlines() if l.strip()]
        for l in set(lines[:3] + lines[-3:]):
            counts[_norm_line(l)] += 1
    n = max(1, len(pages))
    keep = re.compile(r"^(pasal\s+#|bab\s+[ivxlc#]+|bagian\s)", re.I)  # judul struktur jangan dibuang
    repeated = {k for k, c in counts.items() if c / n >= min_ratio and len(k) < 120 and not keep.match(k)}
    out = []
    for p in pages:
        lines = []
        for l in p.splitlines():
            s = l.strip()
            if not s:
                lines.append("")
                continue
            if _norm_line(s) in repeated:
                continue
            if re.fullmatch(r"(halaman\s*)?-?\s*\d{1,3}\s*-?|\d{1,3}\s*/\s*\d{1,3}", s.lower()):
                continue
            lines.append(s)
        text = "\n".join(lines)
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # de-hyphenate
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        out.append(text.strip())
    return out


def load_document(pdf_path: str | Path) -> list[str]:
    return clean_pages(read_pages(pdf_path))
