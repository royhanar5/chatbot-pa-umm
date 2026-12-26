"""Dataset uji TanyaPA: muat dari Excel/CSV, bagi dev/uji, dan tentukan relevansi chunk."""
from __future__ import annotations

import difflib
import hashlib
import re
from pathlib import Path

COLUMNS = ["id", "pertanyaan", "jawaban", "pasal", "halaman", "kutipan_bukti", "jenis", "split",
           "status", "kutipan_ok", "catatan"]
JENIS = ["faktual", "parafrase", "prosedural", "di_luar"]
STATUS = ["perlu_cek", "ok", "buang"]


def norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"(\w)-\s+(\w)", r"\1\2", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def evidence_in(kutipan: str, chunk_text: str, min_cover: float = 0.6) -> bool:
    """True jika kutipan bukti ada di chunk (persis, atau >= min_cover bagian berurutan bila kutipan
    terpotong batas chunk)."""
    k, c = norm(kutipan), norm(chunk_text)
    if not k:
        return False
    if k in c:
        return True
    kt, ct = k.split(), c.split()
    if len(kt) < 6:
        return False
    m = difflib.SequenceMatcher(None, kt, ct, autojunk=False).find_longest_match(0, len(kt), 0, len(ct))
    return m.size / len(kt) >= min_cover


def default_split(qid: str) -> str:
    return "dev" if int(hashlib.md5(str(qid).encode()).hexdigest(), 16) % 6 == 0 else "test"


def load(path: str | Path, only_ok: bool = True) -> list[dict]:
    import pandas as pd

    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(p, dtype=str)
    else:
        df = pd.read_csv(p, dtype=str, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    rows = []
    for _, r in df.fillna("").iterrows():
        d = {c: str(r.get(c, "")).strip() for c in COLUMNS}
        if not d["pertanyaan"]:
            continue
        if only_ok and d["status"] and d["status"].lower() in ("buang", "perlu_cek"):
            continue
        d["jenis"] = d["jenis"].lower() or "faktual"
        d["split"] = d["split"].lower() or default_split(d["id"] or d["pertanyaan"])
        rows.append(d)
    return rows
