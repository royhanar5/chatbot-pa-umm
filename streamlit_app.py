"""Streamlit Community Cloud entry point."""
from __future__ import annotations

import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

def main() -> None:
    try:
        for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY", "GROQ_MODEL",
                    "LLM_PROVIDER", "JUDGE_PROVIDER", "PDF_PATH"):
            value = st.secrets.get(key)
            if value:
                os.environ[key] = str(value)
    except StreamlitSecretNotFoundError:
        pass

    from rag.app import main as run_app

    run_app()


main()
