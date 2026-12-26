"""Cek persiapan: PDF terbaca, jumlah pasal/chunk, dan koneksi API LLM.

    python -m rag.cek
    python -m rag.cek --no-llm
"""
from __future__ import annotations

import argparse

from . import config
from .chunking import SCENARIOS
from .pipeline import load_chunks, load_pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    print(f"PDF: {config.PDF_PATH}")
    pages = load_pages()
    words = sum(len(p.split()) for p in pages)
    print(f"  {len(pages)} halaman, {words} kata")
    from .ocr import sidecar_txt
    if sidecar_txt(config.PDF_PATH).exists():
        print(f"  (memakai teks hasil OCR: {sidecar_txt(config.PDF_PATH).name})")
    if words < 1000:
        print("  PERINGATAN: teks sangat sedikit -> PDF kemungkinan hasil scan (gambar).")
        print("  Solusi: pip install pymupdf lalu coba lagi; bila tetap 0 kata, jalankan: python -m rag.ocr")
    for sc, desc in SCENARIOS.items():
        ch = load_chunks(sc)
        print(f"  {sc} ({desc}): {len(ch)} chunk")
    s3 = load_chunks("s3")
    pasal = [c.pasal for c in s3 if c.pasal]
    print(f"  pasal terdeteksi: {len(set(pasal))} (contoh: {', '.join(sorted(set(pasal), key=lambda x: int(''.join(filter(str.isdigit, x)) or 0))[:8])} ...)")
    if not pasal:
        print("  PERINGATAN: tidak ada judul 'Pasal N' yang terdeteksi; skenario s3 akan kurang tepat.")
    if s3:
        print(f"  contoh chunk s3:\n    {s3[min(5, len(s3)-1)].text[:300]!r}")
    if a.no_llm:
        return
    from .llm import LLM
    for prov, key in (("gemini", config.GEMINI_API_KEY), ("groq", config.GROQ_API_KEY)):
        if not key:
            print(f"LLM {prov}: (key belum diisi)")
            continue
        try:
            llm = LLM(prov)
            out = llm.ask("Jawab dengan satu kata: ibu kota Indonesia?", max_tokens=20)
            print(f"LLM {prov}: OK, model {llm.model} -> {out!r}")
        except Exception as e:
            print(f"LLM {prov}: GAGAL -> {e}")


if __name__ == "__main__":
    main()
