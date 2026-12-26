
"""Konfigurasi aplikasi dari .env dan Streamlit Cloud Secrets."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ============================================================
# 1. LOAD ENVIRONMENT FILE (.env)
# ============================================================

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")

except ImportError:
    env = ROOT / ".env"

    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()

            if "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(
                    key.strip(),
                    value.strip().strip('"').strip("'")
                )


# ============================================================
# 2. FUNGSI MEMBACA KONFIGURASI
# ============================================================

def get(name: str, default: str | None = None) -> str | None:
    """
    Urutan pembacaan konfigurasi:
    1. Environment variable / .env
    2. Streamlit Cloud Secrets
    3. Default value
    """

    # Prioritas pertama: environment variable
    value = os.environ.get(name)

    if value not in (None, ""):
        return value

    # Prioritas kedua: Streamlit Secrets
    try:
        import streamlit as st
        from streamlit.errors import StreamlitSecretNotFoundError
    except ImportError:
        st = None

    if st is not None:
        try:
            value = st.secrets.get(name)
        except StreamlitSecretNotFoundError:
            value = None

        if value not in (None, ""):
            return str(value)

    # Prioritas ketiga: default
    return default


# ============================================================
# 3. PATH DIREKTORI
# ============================================================

PDF_PATH = Path(
    get(
        "PDF_PATH",
        str(ROOT / "data" / "peraturan_akademik_umm.pdf")
    )
)

DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"


# ============================================================
# 4. KONFIGURASI LLM
# ============================================================

LLM_PROVIDER = get("LLM_PROVIDER", "gemini")
JUDGE_PROVIDER = get("JUDGE_PROVIDER", LLM_PROVIDER)

# Gemini
GEMINI_API_KEY = get("GEMINI_API_KEY")
GEMINI_MODEL = get("GEMINI_MODEL")

# Groq
GROQ_API_KEY = get("GROQ_API_KEY")
GROQ_MODEL = get("GROQ_MODEL")


# ============================================================
# 5. KONFIGURASI MODEL RETRIEVAL
# ============================================================

DENSE_MODEL = get(
    "DENSE_MODEL",
    "intfloat/multilingual-e5-base"
)

REF_MODEL = get(
    "REF_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

RERANK_MODEL = get(
    "RERANK_MODEL",
    "BAAI/bge-reranker-v2-m3"
)

RERANK_MAXLEN = int(
    get("RERANK_MAXLEN", "384")
)


# ============================================================
# 6. MEMBUAT DIREKTORI OTOMATIS
# ============================================================

for directory in (
    DATA_DIR,
    INDEX_DIR,
    CACHE_DIR,
    RESULTS_DIR
):
    directory.mkdir(parents=True, exist_ok=True)
