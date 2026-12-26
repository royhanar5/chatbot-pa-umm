"""Tiga strategi pemotongan dokumen (Skenario 1-3 proposal).

s1: ukuran tetap 250 kata, tanpa overlap
s2: ukuran tetap 250 kata, overlap 50 kata
s3: struktural, satu chunk per pasal (+ judul bab); pasal > 400 kata dipecah per ayat
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

SCENARIOS = {"s1": "250 kata", "s2": "250 kata + overlap 50", "s3": "per pasal"}

RE_BAB = re.compile(r"^\s*BAB\s+([IVXLC]+|\d+)\b\.?\s*(.*)$", re.I)
RE_PASAL = re.compile(r"^\s*Pasal\s+(\d+[A-Za-z]?)\s*$", re.I)
RE_AYAT = re.compile(r"^\s*\((\d+)\)\s+")


@dataclass
class Chunk:
    id: str
    text: str
    page_start: int
    page_end: int
    pasal: str = ""
    bab: str = ""

    def to_dict(self):
        return asdict(self)

    def label(self) -> str:
        loc = f"hlm. {self.page_start}" + (f"–{self.page_end}" if self.page_end != self.page_start else "")
        return f"{self.pasal}, {loc}" if self.pasal else loc


def _words_with_pages(pages: list[str]) -> list[tuple[str, int]]:
    out = []
    for i, p in enumerate(pages, 1):
        out += [(w, i) for w in p.split()]
    return out


def _pasal_index(pages: list[str]) -> list[tuple[int, int, str]]:
    """Posisi (kata ke-, halaman, label pasal) setiap judul pasal, untuk memberi label chunk tetap."""
    idx, pos = [], 0
    for i, p in enumerate(pages, 1):
        for line in p.splitlines():
            m = RE_PASAL.match(line)
            if m:
                idx.append((pos, i, f"Pasal {m.group(1)}"))
            pos += len(line.split())
    return idx


def fixed_chunks(pages: list[str], size: int = 250, overlap: int = 0, prefix: str = "s1") -> list[Chunk]:
    words = _words_with_pages(pages)
    pidx = _pasal_index(pages)
    step = max(1, size - overlap)
    chunks = []
    for k, start in enumerate(range(0, max(1, len(words)), step)):
        part = words[start:start + size]
        if not part:
            break
        pasal = ""
        for pos, _, lab in pidx:  # pasal terakhir yang dimulai sebelum akhir chunk
            if pos < start + len(part):
                pasal = lab
        chunks.append(Chunk(f"{prefix}_{k:04d}", " ".join(w for w, _ in part), part[0][1], part[-1][1], pasal))
        if start + size >= len(words):
            break
    return chunks


def structural_chunks(pages: list[str], max_words: int = 400, prefix: str = "s3") -> list[Chunk]:
    """Satu chunk per pasal. Teks sebelum pasal pertama (konsiderans) menjadi chunk tersendiri."""
    segs: list[dict] = []
    cur = {"bab": "", "pasal": "", "lines": [], "p0": 1, "p1": 1}
    bab = ""
    pending_bab_title = False
    for pi, page in enumerate(pages, 1):
        for line in page.splitlines():
            s = line.strip()
            mb = RE_BAB.match(s)
            if mb:
                bab = f"BAB {mb.group(1).upper()}" + (f" {mb.group(2).strip()}" if mb.group(2).strip() else "")
                pending_bab_title = not mb.group(2).strip()
                continue
            if pending_bab_title and s and not RE_PASAL.match(s):
                bab = f"{bab} {s}"
                pending_bab_title = False
                continue
            mp = RE_PASAL.match(s)
            if mp:
                if cur["lines"]:
                    segs.append(cur)
                cur = {"bab": bab, "pasal": f"Pasal {mp.group(1)}", "lines": [], "p0": pi, "p1": pi}
                pending_bab_title = False
                continue
            if s:
                if not cur["lines"]:
                    cur["p0"] = pi
                cur["lines"].append(s)
                cur["p1"] = pi
    if cur["lines"]:
        segs.append(cur)

    chunks: list[Chunk] = []
    for seg in segs:
        header = " > ".join(x for x in (seg["bab"], seg["pasal"]) if x)
        body_lines = seg["lines"]
        groups: list[list[str]] = [body_lines]
        if sum(len(l.split()) for l in body_lines) > max_words:
            groups, g = [], []
            for l in body_lines:  # pecah per ayat, gabungkan ayat kecil sampai max_words
                if RE_AYAT.match(l) and g and sum(len(x.split()) for x in g) >= max_words * 0.5:
                    groups.append(g)
                    g = []
                g.append(l)
                if sum(len(x.split()) for x in g) >= max_words:
                    groups.append(g)
                    g = []
            if g:
                groups.append(g)
        for g in groups:
            text = (header + "\n" if header else "") + " ".join(g)
            chunks.append(Chunk(f"{prefix}_{len(chunks):04d}", text, seg["p0"], seg["p1"], seg["pasal"], seg["bab"]))
    return chunks


def make_chunks(pages: list[str], scenario: str) -> list[Chunk]:
    if scenario == "s1":
        return fixed_chunks(pages, 250, 0, "s1")
    if scenario == "s2":
        return fixed_chunks(pages, 250, 50, "s2")
    if scenario == "s3":
        return structural_chunks(pages, 400, "s3")
    raise ValueError(scenario)
