"""Klien LLM lewat HTTP: Gemini (Google AI Studio) dan Groq. Ada cache di disk dan coba-ulang saat kena batas.

Jawaban yang sama untuk prompt yang sama diambil dari cache, sehingga menjalankan ulang evaluasi
tidak menghabiskan kuota API gratis.
"""
from __future__ import annotations

import hashlib
import json
import re
import time

import requests

from . import config

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GROQ_BASE = "https://api.groq.com/openai/v1"


class QuotaExceeded(RuntimeError):
    pass


class ServerBusy(RuntimeError):
    pass


def _pick(names: list[str], prefer: list[str], avoid: list[str]) -> str | None:
    cands = [n for n in names if not any(a in n for a in avoid)]
    for p in prefer:
        hit = [n for n in cands if p in n]
        if hit:
            # versi terbaru dulu: urutkan berdasarkan angka versi di nama
            def ver(n):
                return [int(x) for x in re.findall(r"\d+", n)[:2]] or [0]
            return sorted(hit, key=ver, reverse=True)[0]
    return cands[0] if cands else None


def list_gemini_models(key: str) -> list[str]:
    r = requests.get(f"{GEMINI_BASE}/models", headers={"x-goog-api-key": key}, timeout=30)
    r.raise_for_status()
    return [m["name"].split("/", 1)[1] for m in r.json().get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])]


def list_groq_models(key: str) -> list[str]:
    r = requests.get(f"{GROQ_BASE}/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
    r.raise_for_status()
    return [m["id"] for m in r.json().get("data", [])]


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None, min_interval: float = 4.0):
        self.provider = provider or config.LLM_PROVIDER
        self.min_interval = min_interval  # jeda antar-permintaan (detik) agar tidak kena limit per menit
        self._last = 0.0
        self.cache_path = config.CACHE_DIR / f"llm_{self.provider}.jsonl"
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(line)
                    self.cache[d["k"]] = d["v"]
                except Exception:
                    pass
        if self.provider == "gemini":
            self.key = config.GEMINI_API_KEY
            if not self.key:
                raise RuntimeError(
                    "GEMINI_API_KEY belum dikonfigurasi. Isi Streamlit Cloud "
                    "App settings → Secrets atau variabel environment/.env untuk lokal."
                )
            self.model = model or config.GEMINI_MODEL or _pick(
                list_gemini_models(self.key), ["flash-lite", "flash"],
                ["preview", "tts", "image", "live", "audio", "embedding", "thinking", "exp"])
        elif self.provider == "groq":
            self.key = config.GROQ_API_KEY
            if not self.key:
                raise RuntimeError(
                    "GROQ_API_KEY belum dikonfigurasi. Isi Streamlit Cloud "
                    "App settings → Secrets atau variabel environment/.env untuk lokal."
                )
            self.model = model or config.GROQ_MODEL or _pick(
                list_groq_models(self.key), ["llama-3.3-70b", "70b", "llama", "qwen", "gpt-oss"],
                ["whisper", "guard", "tts", "vision", "embed"])
        else:
            raise ValueError(self.provider)
        if not self.model:
            raise RuntimeError(f"Tidak menemukan model {self.provider} yang cocok; isi {self.provider.upper()}_MODEL di .env")

    def _key(self, prompt: str, temperature: float, max_tokens: int) -> str:
        return hashlib.sha256(f"{self.model}|{temperature}|{max_tokens}|{prompt}".encode("utf-8")).hexdigest()

    def _post(self, prompt: str, temperature: float, max_tokens: int) -> str:
        if self.provider == "gemini":
            url = f"{GEMINI_BASE}/models/{self.model}:generateContent"
            body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}}
            r = requests.post(url, headers={"x-goog-api-key": self.key}, json=body, timeout=120)
        else:
            url = f"{GROQ_BASE}/chat/completions"
            body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature, "max_tokens": max_tokens}
            r = requests.post(url, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=120)
        if r.status_code == 429:
            raise QuotaExceeded(r.text[:500])
        if r.status_code in (500, 502, 503, 504):
            raise ServerBusy(f"{self.provider} HTTP {r.status_code}: server sibuk")
        if r.status_code >= 400:
            raise RuntimeError(f"{self.provider} HTTP {r.status_code}: {r.text[:500]}")
        d = r.json()
        if self.provider == "gemini":
            cands = d.get("candidates") or []
            if not cands:
                return ""
            return "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))
        return d["choices"][0]["message"]["content"] or ""

    def ask(self, prompt: str, temperature: float = 0.0, max_tokens: int = 1024, retries: int = 8) -> str:
        k = self._key(prompt, temperature, max_tokens)
        if k in self.cache:
            return self.cache[k]
        wait = 15
        for attempt in range(retries):
            dt = time.time() - self._last
            if dt < self.min_interval:
                time.sleep(self.min_interval - dt)
            try:
                self._last = time.time()
                out = self._post(prompt, temperature, max_tokens).strip()
                break
            except QuotaExceeded as e:
                if "PerDay" in str(e) or "per day" in str(e).lower() or attempt == retries - 1:
                    raise QuotaExceeded(f"Kuota {self.provider} habis. Lanjutkan besok atau ganti provider. {e}")
                print(f"  batas per menit tercapai, menunggu {wait} s ...")
                time.sleep(wait)
                wait = min(wait * 2, 120)
            except (requests.ConnectionError, requests.Timeout, ServerBusy) as e:
                if attempt == retries - 1:
                    raise ServerBusy(f"Server {self.provider} masih sibuk setelah {retries} percobaan: {e}")
                print(f"  {type(e).__name__}: server sibuk/terputus, mencoba lagi dalam {wait} s ...")
                time.sleep(wait)
                wait = min(wait * 2, 120)
        self.cache[k] = out
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": out}, ensure_ascii=False) + "\n")
        return out


def _ask_pdf(self, pdf_bytes: bytes, prompt: str, max_tokens: int = 8192) -> str:
    """Kirim PDF (inline) + prompt ke Gemini. Dipakai untuk OCR PDF hasil scan."""
    import base64
    if self.provider != "gemini":
        raise RuntimeError("OCR PDF hanya didukung provider gemini")
    k = hashlib.sha256(pdf_bytes + prompt.encode("utf-8") + self.model.encode()).hexdigest()
    if k in self.cache:
        return self.cache[k]
    body = {"contents": [{"role": "user", "parts": [
        {"inline_data": {"mime_type": "application/pdf", "data": base64.b64encode(pdf_bytes).decode()}},
        {"text": prompt}]}], "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens}}
    wait = 20
    for attempt in range(5):
        dt = time.time() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.time()
        r = requests.post(f"{GEMINI_BASE}/models/{self.model}:generateContent",
                          headers={"x-goog-api-key": self.key}, json=body, timeout=300)
        if r.status_code == 429 and attempt < 4 and "PerDay" not in r.text:
            print(f"  batas per menit tercapai, menunggu {wait} s ...")
            time.sleep(wait)
            wait = min(wait * 2, 120)
            continue
        if r.status_code == 429:
            raise QuotaExceeded(r.text[:300])
        if r.status_code >= 400:
            raise RuntimeError(f"gemini HTTP {r.status_code}: {r.text[:500]}")
        cands = r.json().get("candidates") or []
        out = "".join(p.get("text", "") for p in (cands[0].get("content", {}).get("parts", []) if cands else []))
        break
    self.cache[k] = out
    with self.cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"k": k, "v": out}, ensure_ascii=False) + "\n")
    return out


LLM.ask_pdf = _ask_pdf


def extract_json(text: str):
    """Ambil JSON dari keluaran LLM (boleh dibungkus ```json)."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text or "", re.S)
    s = m.group(1) if m else (text or "")
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = s.find(opener), s.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(s[i:j + 1])
            except Exception:
                continue
    return None
