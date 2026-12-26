"""Konfigurasi dari file .env (lihat .env.example)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:  # python-dotenv opsional
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


PDF_PATH = Path(get("PDF_PATH", str(ROOT / "data" / "peraturan_akademik_umm.pdf")))
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"

LLM_PROVIDER = get("LLM_PROVIDER", "gemini")          # gemini | groq
JUDGE_PROVIDER = get("JUDGE_PROVIDER", LLM_PROVIDER)  # penilai jawaban
GEMINI_API_KEY = get("GEMINI_API_KEY")
GEMINI_MODEL = get("GEMINI_MODEL")                    # kosong = pilih otomatis (flash-lite)
GROQ_API_KEY = get("GROQ_API_KEY")
GROQ_MODEL = get("GROQ_MODEL")                        # kosong = pilih otomatis

DENSE_MODEL = get("DENSE_MODEL", "intfloat/multilingual-e5-base")
REF_MODEL = get("REF_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
RERANK_MODEL = get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_MAXLEN = int(get("RERANK_MAXLEN", "384"))      # token per pasangan; makin kecil makin cepat

for d in (DATA_DIR, INDEX_DIR, CACHE_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
