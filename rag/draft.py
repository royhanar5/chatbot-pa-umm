"""Buat draf dataset TanyaPA dari PDF dengan bantuan LLM, lalu simpan ke Excel untuk diperiksa manual.

    python -m rag.draft                       # 2 pertanyaan per pasal -> data/tanyapa_draft.xlsx
    python -m rag.draft --n 3 --max-pasal 10  # uji kecil dulu
    python -m rag.draft --template-only       # hanya template Excel kosong + contoh

Setiap baris berstatus "perlu_cek". Periksa, perbaiki, lalu ubah status menjadi "ok" (atau "buang").
Hanya baris berstatus "ok" yang dipakai evaluasi.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import config
from .dataset import COLUMNS, JENIS, STATUS, evidence_in

DI_LUAR = [
    "Jam berapa perpustakaan pusat UMM buka di hari Sabtu?",
    "Berapa biaya parkir motor di kampus UMM?",
    "Bagaimana cara mengganti password WiFi kampus?",
    "Berapa harga jas almamater UMM?",
    "Apa saja menu kantin di dekat GKB hari ini?",
    "Bagaimana cara mendaftar UKM musik?",
    "Di mana tempat fotokopi terdekat dari fakultas teknik?",
    "Apakah ada bus kampus dari UMM ke Kota Batu?",
    "Berapa kuota internet gratis untuk mahasiswa per bulan?",
    "Siapa juara lomba debat mahasiswa tahun lalu?",
    "Berapa ukuran kamar di asrama mahasiswa UMM?",
    "Bagaimana cara meminjam lapangan futsal kampus?",
    "Apakah dosen boleh memberi tugas lewat WhatsApp di malam hari?",
    "Berapa tarif laundry di sekitar kampus?",
    "Kapan konser musik di dome UMM diadakan?",
]


def write_excel(rows: list[dict], path: Path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "TanyaPA"
    ws.append(COLUMNS)
    for r in rows:
        ws.append([r.get(c, "") for c in COLUMNS])
    widths = {"id": 9, "pertanyaan": 45, "jawaban": 45, "pasal": 12, "halaman": 9, "kutipan_bukti": 60,
              "jenis": 12, "split": 7, "status": 11, "kutipan_ok": 11, "catatan": 30}
    for i, c in enumerate(COLUMNS, 1):
        col = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[col].width = widths.get(c, 12)
        ws.cell(row=1, column=i).font = Font(bold=True)
        ws.cell(row=1, column=i).fill = PatternFill("solid", fgColor="D9E2F3")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    n = max(len(rows) + 50, 200)
    for col_name, opts in (("jenis", JENIS), ("status", STATUS), ("split", ["dev", "test"])):
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True)
        col = ws.cell(row=1, column=COLUMNS.index(col_name) + 1).column_letter
        dv.add(f"{col}2:{col}{n}")
        ws.add_data_validation(dv)
    info = wb.create_sheet("Petunjuk")
    for line in [
        "Cara memeriksa setiap baris:",
        "1. Baca pasal di PDF (lihat kolom pasal & halaman). Pastikan jawaban BENAR menurut dokumen.",
        "2. kutipan_bukti harus disalin PERSIS dari PDF (copy-paste). kutipan_ok=FALSE berarti tidak ditemukan persis -> perbaiki.",
        "3. Ubah kalimat pertanyaan agar terdengar seperti mahasiswa sungguhan bila perlu.",
        "4. Isi status: ok (dipakai), buang (tidak dipakai).",
        "5. Baris jenis di_luar: pastikan jawabannya memang TIDAK ada di dokumen; jawaban = 'tidak ada di dokumen'.",
        "6. Target: sekitar 120 baris berstatus ok (±40 faktual, ±40 parafrase, ±25 prosedural, ±15 di_luar).",
        "7. Kolom split boleh dikosongkan; program membaginya otomatis (±1/6 dev, sisanya test).",
    ]:
        info.append([line])
    info.column_dimensions["A"].width = 120
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2, help="pertanyaan per pasal")
    ap.add_argument("--max-pasal", type=int, default=None)
    ap.add_argument("--min-words", type=int, default=25)
    ap.add_argument("--out", default=str(config.DATA_DIR / "tanyapa_draft.xlsx"))
    ap.add_argument("--template-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)

    rows: list[dict] = []
    if not a.template_only:
        from .llm import LLM, QuotaExceeded, ServerBusy, extract_json
        from .pipeline import load_chunks
        from .prompts import DRAFT_PROMPT

        llm = LLM()
        print(f"LLM: {llm.provider} / {llm.model}")
        chunks = [c for c in load_chunks("s3") if c.pasal and len(c.text.split()) >= a.min_words]
        if a.max_pasal:
            chunks = chunks[: a.max_pasal]
        print(f"{len(chunks)} pasal akan dibuatkan draf pertanyaan")
        for i, c in enumerate(chunks, 1):
            label = " > ".join(x for x in (c.bab, c.pasal) if x) + f" (halaman {c.page_start})"
            try:
                resp = llm.ask(DRAFT_PROMPT.format(label=label, text=c.text, n=a.n), temperature=0.3, max_tokens=1500)
            except (QuotaExceeded, ServerBusy) as e:
                print(f"\n{e}\nDraf yang sudah jadi tetap disimpan. Jalankan perintah yang sama lagi nanti: "
                      f"pasal yang sudah selesai diambil dari cache (tidak memakai kuota).")
                break
            items = extract_json(resp) or []
            if isinstance(items, dict):
                items = [items]
            for it in items:
                if not isinstance(it, dict) or not it.get("pertanyaan"):
                    continue
                kut = str(it.get("kutipan_bukti", "")).strip()
                rows.append({"pertanyaan": it["pertanyaan"].strip(), "jawaban": str(it.get("jawaban", "")).strip(),
                             "pasal": c.pasal, "halaman": c.page_start, "kutipan_bukti": kut,
                             "jenis": str(it.get("jenis", "faktual")).lower(), "status": "perlu_cek",
                             "kutipan_ok": evidence_in(kut, c.text, min_cover=0.95) if kut else False})
            print(f"  [{i}/{len(chunks)}] {c.pasal}: {len(items)} pertanyaan")
    else:
        rows.append({"pertanyaan": "Berapa SKS maksimal yang boleh saya ambil kalau IPS saya 3,2?",
                     "jawaban": "(isi dari dokumen)", "pasal": "Pasal ...", "halaman": "",
                     "kutipan_bukti": "(salin persis 1 kalimat dari PDF)", "jenis": "parafrase", "status": "perlu_cek",
                     "catatan": "contoh - hapus baris ini"})
    for q in DI_LUAR:
        rows.append({"pertanyaan": q, "jawaban": "tidak ada di dokumen", "jenis": "di_luar", "status": "perlu_cek",
                     "kutipan_bukti": "", "catatan": "pastikan memang tidak ada di dokumen"})
    for i, r in enumerate(rows, 1):
        r["id"] = f"pa_{i:03d}"
    write_excel(rows, out)
    ok = sum(1 for r in rows if r.get("kutipan_ok") is True)
    print(f"\n{len(rows)} baris -> {out}")
    if not a.template_only:
        print(f"kutipan_ok=TRUE: {ok}; sisanya perlu dicek kutipannya.")


if __name__ == "__main__":
    main()
