"""Streamlit UI for the TanyaPA academic-regulations chatbot."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from . import config
from .llm import LLM
from .pipeline import RAG
from .retrievers import warmup

EXAMPLES = [
    "Berapa SKS maksimal yang boleh saya ambil dalam satu semester?",
    "Berapa IPK minimal untuk lulus dengan predikat cumlaude?",
    "Cuti studi paling lama berapa semester?",
    "Kapan mahasiswa mendapat sanksi akademik?",
]

ROOT = Path(__file__).resolve().parent.parent
MASCOT_PATH = Path(__file__).resolve().parent / "assets" / "logo-umm.png"
BUILDING_PATH = ROOT / "gedung.png"


@st.cache_resource(show_spinner=False)
def load_rag(scenario: str = "s3", method: str = "m3", candidates: int = 10) -> RAG:
    rag = RAG(scenario, method, LLM(min_interval=0))
    if hasattr(rag.retriever, "n"):
        rag.retriever.n = candidates
    warmup(rag.retriever)
    return rag


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        st.caption("Sumber tidak tersedia.")
        return
    with st.container(border=True):
        st.markdown("**RUJUKAN PASAL**")
        for source in sources[:3]:
            label = source.get("pasal") or f"Halaman {source['page_start']}"
            st.markdown(f"**{label}** · halaman {source['page_start']}")
            st.caption(source["text"][:350].replace("\n", " "))


def _render_message(message: dict) -> None:
    is_assistant = message["role"] == "assistant"
    avatar = str(MASCOT_PATH) if is_assistant and MASCOT_PATH.is_file() else ("🎓" if is_assistant else "👤")
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if is_assistant and message.get("sources") is not None:
            _render_sources(message["sources"])
            st.caption(message.get("timing", ""))


def _welcome_message() -> dict:
    return {
        "role": "assistant",
        "content": (
            "Halo! 👋 Saya TanyaPA, asisten akademik UMM.\n\n"
            "Tanyakan apa saja tentang aturan akademik—saya akan membantu "
            "menemukan jawabannya beserta sumber pasal."
        ),
        "sources": None,
    }


def main() -> None:
    st.set_page_config(
        page_title="TanyaPA · Asisten Akademik UMM",
        page_icon=str(MASCOT_PATH) if MASCOT_PATH.is_file() else "🎓",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');
        :root { --umm-red:#96352e; --umm-ink:#282324; --umm-muted:#71696a; }
        html { color-scheme:light; }
        html, body, [class*="st-"] { font-family:'DM Sans',sans-serif; }
        .stApp { background:#faf9f8; color:var(--umm-ink); }
        [data-testid="stHeader"] { background:rgba(250,249,248,.94); }
        [data-testid="stMainBlockContainer"] {
            width:100% !important; max-width:none !important;
            padding:12px clamp(16px,3vw,52px) 40px !important;
        }
        .topbar { display:flex; align-items:center; justify-content:space-between; padding:8px 4px 15px;
            border-bottom:1px solid #eee9e7; margin-bottom:18px; }
        .brand { display:flex; align-items:center; gap:11px; color:var(--umm-ink); }
        .brand-mark { display:grid; place-items:center; width:39px; height:39px; border-radius:50%;
            background:linear-gradient(145deg,#b2443b,#852c27); color:#fff; font-weight:800;
            box-shadow:0 5px 12px #862d2726; }
        .brand-title { color:#282324; font:800 16px Manrope,sans-serif; }
        .brand-subtitle { display:block; margin-top:2px; color:#7a7171; font-size:9px;
            font-weight:600; letter-spacing:.5px; text-transform:uppercase; }
        .topbar-right { display:flex; align-items:center; gap:18px; }
        .topbar-caption { color:#645b5c; font-size:11px; font-weight:600; }
        .status { display:flex; align-items:center; gap:8px; padding:7px 10px; border:1px solid #e5eee7;
            border-radius:9px; background:#f6faf7; color:#514949; font-size:10px; font-weight:700; }
        .status i { width:7px; height:7px; border-radius:50%; background:#48a879; }
        .side-card, .topic-card, .doc-card, .source-card {
            border:1px solid #eee9e7; border-radius:13px; background:#fff;
            box-shadow:0 7px 22px rgba(52,34,33,.05); }
        .side-card { position:relative; overflow:hidden; margin-bottom:13px; padding:17px;
            border:0; color:#fff; background:linear-gradient(145deg,#7f2b27,#a53a32 58%,#b3473e); }
        .side-card:after { content:""; position:absolute; width:170px; height:170px; right:-72px; bottom:-95px;
            border:1px solid #ffffff20; border-radius:50%; box-shadow:0 0 0 16px #ffffff08,0 0 0 34px #ffffff06; }
        .side-kicker { color:#f7d8d2; font-size:10px; font-weight:700; }
        .side-card h2 { margin:8px 0; color:#fff; font:800 18px/1.3 Manrope,sans-serif; }
        .side-card p { position:relative; z-index:1; margin:0; color:#f8e9e6; font-size:10px; line-height:1.65; }
        .topic-card { margin-bottom:13px; padding:15px; }
        .side-label { margin:0 0 11px; color:#625b5b; font-size:9px; font-weight:800;
            letter-spacing:.85px; text-transform:uppercase; }
        .topic { display:flex; align-items:center; gap:9px; margin:7px 0; color:#514849; font-size:10px; font-weight:600; }
        .topic-icon { display:grid; place-items:center; width:27px; height:27px; border-radius:9px;
            background:#fbefed; color:#a5423a; font-size:13px; }
        .source-card { display:flex; align-items:flex-start; gap:10px; margin-bottom:11px;
            padding:13px; border-color:#f2e5e2; background:#fff7f6; }
        .source-icon { display:grid; place-items:center; flex:none; width:29px; height:29px;
            border-radius:50%; background:#f9e9e6; color:#a5423a; }
        .source-card strong, .doc-card strong { display:block; margin-bottom:4px; color:#493f40; font-size:10px; }
        .source-card span, .doc-card span { color:#716768; font-size:9px; line-height:1.55; }
        .doc-card { display:flex; align-items:center; gap:10px; padding:11px 13px; }
        .doc-icon { display:grid; place-items:center; flex:none; width:29px; height:29px;
            border-radius:8px; background:#f5f4f3; color:#7c7373; }
        .welcome-copy { position:relative; z-index:1; }
        .hero-kicker { color:#a5433b; font-size:9px; font-weight:800; letter-spacing:.8px;
            text-transform:uppercase; }
        .hero h1 { margin:8px 0 7px; color:#242021; font:800 clamp(25px,2.7vw,34px)/1.12 Manrope,sans-serif; }
        .hero h1 span { color:var(--umm-red); }
        .hero p { margin:0; color:#686061; font-size:10px; line-height:1.6; }
        [data-testid="stVerticalBlockBorderWrapper"] { margin-top:14px; padding:10px;
            border-color:#eee9e7; border-radius:14px; background:#fff;
            box-shadow:0 8px 24px rgba(52,34,33,.05); }
        .chat-toolbar-label { color:#817777; font-size:9px; font-weight:700; letter-spacing:.5px; text-transform:uppercase; }
        .note { margin:7px 3px 1px; color:#766d6d; font-size:9px; line-height:1.5; text-align:center; }
        .section-label { margin:14px 0 8px; color:#373132; font-size:11px; font-weight:800; }
        [data-testid="stChatMessage"] { border:1px solid #eee9e7; border-radius:14px;
            background:#fff; box-shadow:0 5px 16px rgba(52,34,33,.035); padding:7px 10px; }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] * {
            color:#282324 !important; -webkit-text-fill-color:#282324 !important; }
        [data-testid="stChatMessage"] [data-testid="stCaptionContainer"] { color:#71696a !important; }
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] > p:first-child {
            color:#96352e; font-size:10px; font-weight:800; letter-spacing:.55px;
        }
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stCaptionContainer"] {
            color:#716768 !important; font-size:12px;
        }
        [data-testid="stChatInput"] { border:1px solid #e8e3e1; border-radius:11px; background:#fff !important; }
        [data-testid="stChatInput"] textarea {
            color:#282324 !important; -webkit-text-fill-color:#282324 !important;
            background:#fff !important; font-size:14px !important; }
        [data-testid="stChatInput"] textarea::placeholder {
            color:#807777 !important; -webkit-text-fill-color:#807777 !important; opacity:1 !important; }
        div.stButton > button { border-color:#eee3e1; border-radius:11px; color:#514849;
            background:#fff; text-align:left; white-space:normal; min-height:58px;
            font-size:12px !important; line-height:1.45 !important; }
        div.stButton > button p { display:block !important; overflow:visible !important;
            white-space:normal !important; overflow-wrap:anywhere; text-overflow:clip !important;
            font-size:12px !important; line-height:1.45 !important; }
        div.stButton > button:hover { border-color:#c9958f; color:#8d302a; }
        .st-key-clear-chat button { min-height:32px !important; padding:4px 10px !important;
            border-radius:8px !important; font-size:10px !important; }
        @media (max-width: 740px) {
            .topbar-caption { display:none; }
            .hero h1 { font-size:25px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<header class="topbar"><div class="brand"><div class="brand-mark">PA</div><div>'
        '<span class="brand-title">TanyaPA</span>'
        '<span class="brand-subtitle">Asisten Akademik UMM</span></div></div>'
        '<div class="topbar-right"><span class="topbar-caption">Pusat informasi akademik mahasiswa</span>'
        '<span class="status"><i></i> Asisten aktif</span></div></header>',
        unsafe_allow_html=True,
    )
    side, main_panel = st.columns([0.85, 3.15], gap="medium", vertical_alignment="top")
    with side:
        st.markdown(
            '<div class="side-card"><div class="side-kicker">RUANG AKADEMIKMU</div>'
            '<h2>Aturan jelas,<br>kuliah lebih tenang.</h2>'
            '<p>TanyaPA bantu kamu memahami aturan akademik UMM dengan cepat dan terpercaya.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="topic-card"><div class="side-label">Topik yang bisa ditanyakan</div>'
            '<div class="topic"><span class="topic-icon">▤</span> Beban studi &amp; SKS</div>'
            '<div class="topic"><span class="topic-icon">⌁</span> IPK &amp; kelulusan</div>'
            '<div class="topic"><span class="topic-icon">▣</span> Cuti akademik</div>'
            '<div class="topic"><span class="topic-icon">⬡</span> Sanksi akademik</div>'
            '<div class="topic"><span class="topic-icon">✿</span> Beasiswa &amp; bantuan</div>'
            '<div class="topic"><span class="topic-icon">···</span> Lainnya</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="source-card"><span class="source-icon">♧</span><div>'
            '<strong>Berbasis dokumen resmi</strong><span>Jawaban disertai rujukan pasal agar kamu '
            'bisa memeriksa informasi lebih lanjut.</span></div></div>'
            '<div class="doc-card"><span class="doc-icon">▤</span><div>'
            '<strong>Informasi terpercaya</strong><span>Bersumber dari Peraturan Akademik UMM.</span>'
            '</div></div>',
            unsafe_allow_html=True,
        )

    with main_panel:
        with st.container(border=True):
            welcome_copy, welcome_image = st.columns([1.7, 1], vertical_alignment="center")
            with welcome_copy:
                st.markdown(
                    '<div class="welcome-copy"><div class="hero-kicker">'
                    'PANDUAN AKADEMIK RESMI</div><div class="hero"><h1>Ada yang ingin<br>'
                    '<span>kamu tanyakan?</span></h1><p>Mulai percakapan tentang perkuliahan, '
                    'aturan kampus, dan perjalanan akademikmu.</p></div></div>',
                    unsafe_allow_html=True,
                )
            with welcome_image:
                if BUILDING_PATH.is_file():
                    st.image(str(BUILDING_PATH), width="stretch")
        if not config.PDF_PATH.is_file():
            st.error(f"PDF peraturan belum ditemukan: `{config.PDF_PATH}`")
            st.info("Sertakan `data/peraturan_akademik_umm.pdf` di repository GitHub agar aplikasi dapat dimuat.")
            st.stop()
        if config.LLM_PROVIDER == "gemini" and not config.GEMINI_API_KEY:
            st.error("`GEMINI_API_KEY` tidak terbaca oleh aplikasi.")
            st.info(
                "Di Streamlit Cloud → App settings → Secrets, tambahkan "
                '`GEMINI_API_KEY = "..."` sebagai TOML tingkat teratas. '
                "Pastikan app memakai `streamlit_app.py`, simpan Secrets, lalu reboot."
            )
            st.stop()
        if config.LLM_PROVIDER == "groq" and not config.GROQ_API_KEY:
            st.error("`GROQ_API_KEY` tidak terbaca oleh aplikasi.")
            st.info(
                "Di Streamlit Cloud → App settings → Secrets, tambahkan "
                '`GROQ_API_KEY = "..."` sebagai TOML tingkat teratas, lalu reboot app.'
            )
            st.stop()
        if config.LLM_PROVIDER == "gemini":
            st.success("Gemini API Key berhasil terbaca.")

        with st.spinner("Menyiapkan pencarian dokumen dan model..."):
            rag = load_rag()

        if "messages" not in st.session_state:
            st.session_state.messages = [_welcome_message()]
        with st.container(border=True):
            toolbar_label, clear_area = st.columns([1, 0.3], vertical_alignment="center")
            with toolbar_label:
                st.markdown(
                    '<div class="chat-toolbar-label">TanyaPA · Asisten Akademik</div>',
                    unsafe_allow_html=True,
                )
            with clear_area:
                clear_clicked = st.button("Bersihkan", key="clear-chat", width="stretch")

            if clear_clicked:
                st.session_state.messages = [_welcome_message()]
                st.rerun()
            for message in st.session_state.messages:
                _render_message(message)
            st.markdown(
                '<p class="note">🔒 Jawaban AI dapat keliru. Periksa kembali pasal sumber '
                'untuk keputusan akademik.</p>',
                unsafe_allow_html=True,
            )

        if len(st.session_state.messages) == 1:
            st.markdown('<div class="section-label">Coba tanyakan ini</div>', unsafe_allow_html=True)
            example_columns = st.columns(2)
            for index, example in enumerate(EXAMPLES):
                if example_columns[index % 2].button(
                    example, key=f"example-{index}", width="stretch"
                ):
                    st.session_state.pending_question = example
                    st.rerun()

        typed_question = st.chat_input("Ketik pertanyaan akademikmu di sini...")
        question = st.session_state.pop("pending_question", None) or typed_question
        if question and question.strip():
            question = question.strip()
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user", avatar="👤"):
                st.markdown(question)
            with st.chat_message(
                "assistant",
                avatar=str(MASCOT_PATH) if MASCOT_PATH.is_file() else "🎓",
            ):
                with st.spinner("Mencari jawaban dan pasal yang relevan..."):
                    result = rag.answer(question)
                st.markdown(result["answer"])
                _render_sources(result["sources"])
                st.caption(
                    f"Pencarian {result['t_retrieve']:.1f} dtk · "
                    f"Jawaban {result['t_total'] - result['t_retrieve']:.1f} dtk"
                )
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "timing": (
                        f"Pencarian {result['t_retrieve']:.1f} dtk · "
                        f"Jawaban {result['t_total'] - result['t_retrieve']:.1f} dtk"
                    ),
                }
            )
