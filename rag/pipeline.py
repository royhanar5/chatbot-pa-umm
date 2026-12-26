"""Pipeline RAG: PDF -> chunk -> retriever -> LLM -> jawaban + sumber."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config
from .chunking import Chunk, make_chunks
from .pdfio import load_document
from .prompts import ANSWER_PROMPT, NO_RAG_PROMPT, NOT_FOUND
from .retrievers import build_retrievers

_PAGES_CACHE: dict = {}


def load_pages(pdf: str | Path | None = None) -> list[str]:
    pdf = Path(pdf or config.PDF_PATH)
    if not pdf.exists():
        raise FileNotFoundError(f"PDF tidak ditemukan: {pdf}. Simpan PDF Peraturan Akademik di folder data/ "
                                f"dengan nama peraturan_akademik_umm.pdf atau atur PDF_PATH di .env")
    key = str(pdf.resolve())
    if key not in _PAGES_CACHE:
        from .ocr import read_txt_pages, sidecar_txt
        from .pdfio import clean_pages
        txt = sidecar_txt(pdf)
        if txt.exists():  # hasil OCR (python -m rag.ocr) dipakai bila ada
            _PAGES_CACHE[key] = clean_pages(read_txt_pages(txt))
        else:
            _PAGES_CACHE[key] = load_document(pdf)
    return _PAGES_CACHE[key]


def load_chunks(scenario: str, pdf: str | Path | None = None) -> list[Chunk]:
    chunks = make_chunks(load_pages(pdf), scenario)
    out = config.INDEX_DIR / f"chunks_{scenario}.json"
    out.write_text(json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8")
    return chunks


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] ({c.label()})\n{c.text}" for i, c in enumerate(chunks, 1))


class RAG:
    def __init__(self, scenario: str = "s3", method: str = "m3", llm=None, k: int = 5,
                 pdf: str | Path | None = None, encoders: dict | None = None, scorer=None):
        self.scenario, self.method, self.k = scenario, method, k
        self.chunks = load_chunks(scenario, pdf)
        self.retriever = build_retrievers([c.text for c in self.chunks], scenario, [method], encoders, scorer)[method]
        self.llm = llm

    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        return [(self.chunks[i], s) for i, s in self.retriever.search(question, k or self.k)]

    def answer(self, question: str) -> dict:
        t0 = time.time()
        hits = self.retrieve(question)
        t1 = time.time()
        ctx = format_context([c for c, _ in hits])
        text = self.llm.ask(ANSWER_PROMPT.format(context=ctx, question=question, not_found=NOT_FOUND)) if self.llm else ""
        return {"answer": text, "sources": [c.to_dict() | {"score": s} for c, s in hits], "context": ctx,
                "t_retrieve": t1 - t0, "t_total": time.time() - t0}


def answer_without_rag(llm, question: str) -> dict:
    t0 = time.time()
    text = llm.ask(NO_RAG_PROMPT.format(question=question, not_found=NOT_FOUND))
    return {"answer": text, "sources": [], "context": "", "t_retrieve": 0.0, "t_total": time.time() - t0}
