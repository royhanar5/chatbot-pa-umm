"""Ubah PDF hasil scan (gambar) menjadi teks dengan Gemini, per beberapa halaman.

    python -m rag.ocr                 # hasil: <nama PDF>.txt di sebelah PDF
    python -m rag.ocr --pages 4       # jumlah halaman per permintaan

Setelah file .txt ada, program otomatis memakainya sebagai pengganti PDF.
Format .txt: setiap halaman diawali baris "=== Halaman N ===".
"""
from __future__ import annotations

import argparse
import io
import re

from . import config

OCR_PROMPT = """Transkripsikan SELURUH teks pada halaman PDF ini apa adanya (bahasa Indonesia), halaman demi halaman.
Aturan:
- Awali setiap halaman dengan baris "=== Halaman N ===" (N = nomor urut halaman dalam berkas ini, mulai 1).
- Pertahankan baris judul seperti "BAB I", "Pasal 12", dan penomoran ayat "(1)", "(2)" pada baris sendiri.
- Tabel ditulis per baris dengan kolom dipisah " | ".
- Jangan meringkas, jangan menambah komentar."""


def sidecar_txt(pdf) -> "config.Path":
    return config.Path(str(pdf)).with_suffix(".txt")


def read_txt_pages(path) -> list[str]:
    text = config.Path(path).read_text(encoding="utf-8")
    parts = re.split(r"^=== Halaman \d+ ===\s*$", text, flags=re.M)
    return [p.strip() for p in parts[1:]] if len(parts) > 1 else [text]


def main():
    from pypdf import PdfReader, PdfWriter

    from .llm import LLM

    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=4)
    a = ap.parse_args()
    pdf = config.PDF_PATH
    reader = PdfReader(str(pdf))
    n = len(reader.pages)
    llm = LLM("gemini", min_interval=6)
    print(f"OCR {n} halaman dengan {llm.model}, {a.pages} halaman per permintaan")
    out_pages: list[str] = []
    for start in range(0, n, a.pages):
        w = PdfWriter()
        for i in range(start, min(n, start + a.pages)):
            w.add_page(reader.pages[i])
        buf = io.BytesIO()
        w.write(buf)
        text = llm.ask_pdf(buf.getvalue(), OCR_PROMPT, max_tokens=8192)
        want = min(n, start + a.pages) - start
        if "=== Halaman" in text:
            got = [g.strip() for g in re.split(r"^=== Halaman \d+ ===\s*$", text, flags=re.M)[1:]]
        else:
            got = [text.strip()]
        if len(got) > want:  # kelebihan penanda: gabungkan sisanya ke halaman terakhir
            got = got[: want - 1] + ["\n".join(got[want - 1:])]
        got += [""] * (want - len(got))
        out_pages += [g.strip() for g in got]
        print(f"  halaman {start + 1}-{start + want}: {sum(len(g.split()) for g in got)} kata")
    txt = sidecar_txt(pdf)
    txt.write_text("\n".join(f"=== Halaman {i} ===\n{p}" for i, p in enumerate(out_pages, 1)), encoding="utf-8")
    print(f"selesai -> {txt}\nPeriksa sekilas isinya, lalu jalankan: python -m rag.cek")


if __name__ == "__main__":
    main()
