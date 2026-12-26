"""Evaluasi jawaban (Tabel 4 proposal): akurasi, faithfulness, ketepatan sitasi, waktu respons.

    python -m rag.eval_answers --data data/tanyapa.xlsx --best s3:m3 --bm25 s3:m1
Konfigurasi yang diuji:
    tanpa_rag : LLM tanpa pencarian
    referensi : RAG ala referensi utama (MiniLM, 250 kata + overlap = s2:ref)
    bm25      : RAG Model 1 pada skenario terbaiknya   (--bm25)
    usulan    : RAG konfigurasi terbaik                 (--best)
Jawaban & penilaian disimpan per baris, jadi bila kuota habis jalankan ulang besok: yang sudah ada dilewati.
Setelah selesai, results/manual_check.xlsx berisi 40 sampel untuk dinilai manual (lalu jalankan rag.kappa).
"""
from __future__ import annotations

import argparse
import json
import random
import re

from . import config, dataset
from .llm import LLM, QuotaExceeded, ServerBusy, extract_json
from .pipeline import RAG, answer_without_rag
from .prompts import JUDGE_PROMPT, NOT_FOUND

NAMES = {"tanpa_rag": "LLM tanpa pencarian", "referensi": "RAG konfigurasi referensi utama",
         "bm25": "RAG Model 1 (BM25)", "usulan": "RAG Model 3 (usulan)"}


def pasal_nums(text: str) -> set[str]:
    return {m.lower() for m in re.findall(r"pasal\s+(\d+[a-z]?)", text or "", re.I)}


def citation_ok(answer: str, q: dict) -> bool | None:
    if q["jenis"] == "di_luar":
        return None
    gold = pasal_nums(q["pasal"])
    return bool(gold) and bool(gold & pasal_nums(answer))


def is_refusal(answer: str) -> bool:
    a = (answer or "").lower()
    return "tidak ditemukan" in a or "tidak tersedia" in a or NOT_FOUND.lower()[:30] in a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR / "tanyapa.xlsx"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--best", default="s3:m3", help="skenario:model terbaik dari eval_retrieval")
    ap.add_argument("--bm25", default="s3:m1", help="skenario terbaik untuk BM25")
    ap.add_argument("--configs", default="tanpa_rag,referensi,bm25,usulan")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    qs = [q for q in dataset.load(a.data) if a.split == "all" or q["split"] == a.split][: a.limit]
    llm = LLM()
    judge = LLM(config.JUDGE_PROVIDER) if config.JUDGE_PROVIDER != llm.provider else llm
    print(f"{len(qs)} pertanyaan | penjawab {llm.provider}/{llm.model} | penilai {judge.provider}/{judge.model}")
    specs = {"referensi": "s2:ref", "bm25": a.bm25, "usulan": a.best}
    out_path = config.RESULTS_DIR / "answers.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done.add((d["config"], d["id"]))
    try:
        for cfg in a.configs.split(","):
            rag = None
            if cfg != "tanpa_rag":
                sc, m = specs[cfg].split(":")
                rag = RAG(sc, m, llm)
            todo = [q for q in qs if (cfg, q["id"]) not in done]
            print(f"\n== {NAMES[cfg]} ({specs.get(cfg, '-')}) : {len(todo)} pertanyaan tersisa")
            with out_path.open("a", encoding="utf-8") as f:
                for i, q in enumerate(todo, 1):
                    r = answer_without_rag(llm, q["pertanyaan"]) if rag is None else rag.answer(q["pertanyaan"])
                    jr = extract_json(judge.ask(JUDGE_PROMPT.format(
                        question=q["pertanyaan"], reference=q["jawaban"], context=r["context"] or "(tidak ada konteks)",
                        answer=r["answer"]), max_tokens=300)) or {}
                    row = {"config": cfg, "id": q["id"], "jenis": q["jenis"], "pertanyaan": q["pertanyaan"],
                           "acuan": q["jawaban"], "pasal_acuan": q["pasal"], "jawaban": r["answer"],
                           "benar": int(jr.get("benar", 0) or 0),
                           "faithfulness": None if cfg == "tanpa_rag" else float(jr.get("faithfulness", 0) or 0),
                           "sitasi_ok": citation_ok(r["answer"], q), "menolak": is_refusal(r["answer"]),
                           "alasan_penilai": jr.get("alasan", ""), "t_total": r["t_total"],
                           "sumber": [s["pasal"] or f"hlm {s['page_start']}" for s in r["sources"]]}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"  [{i}/{len(todo)}] {q['id']} benar={row['benar']} sitasi={row['sitasi_ok']}")
    except (QuotaExceeded, ServerBusy) as e:
        print(f"\n{e}\nHasil yang sudah ada tersimpan; jalankan perintah yang sama lagi nanti untuk melanjutkan.")

    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines()]
    ids = {q["id"] for q in qs}
    md = ["| Konfigurasi | Akurasi (%) | Faithfulness | Sitasi benar (%) | Waktu respons (s) | n |",
          "|---|---|---|---|---|---|"]
    for cfg in a.configs.split(","):
        rs = [r for r in rows if r["config"] == cfg and r["id"] in ids]
        if not rs:
            continue
        acc = 100 * sum(r["benar"] for r in rs) / len(rs)
        fa = [r["faithfulness"] for r in rs if r["faithfulness"] is not None]
        ci = [r["sitasi_ok"] for r in rs if r["sitasi_ok"] is not None]
        md.append(f"| {NAMES[cfg]} | {acc:.1f} | {(sum(fa)/len(fa)) if fa else float('nan'):.3f} | "
                  f"{100*sum(ci)/len(ci) if ci else 0:.1f} | {sum(r['t_total'] for r in rs)/len(rs):.2f} | {len(rs)} |")
    (config.RESULTS_DIR / "answers.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))

    # sampel 40 untuk penilaian manual (kesepakatan dengan LLM penilai)
    pool = [r for r in rows if r["config"] in ("usulan", "bm25") and r["id"] in ids]
    if pool:
        from openpyxl import Workbook
        random.Random(7).shuffle(pool)
        wb = Workbook()
        ws = wb.active
        cols = ["config", "id", "pertanyaan", "acuan", "jawaban", "benar_manual", "benar_llm"]
        ws.append(cols)
        for r in pool[:40]:
            ws.append([r["config"], r["id"], r["pertanyaan"], r["acuan"], r["jawaban"], "", r["benar"]])
        for col, w in zip("ABCDEFG", (10, 9, 45, 45, 60, 13, 10)):
            ws.column_dimensions[col].width = w
        wb.save(config.RESULTS_DIR / "manual_check.xlsx")
        print("\nIsi kolom benar_manual (1/0) di results/manual_check.xlsx, lalu jalankan: python -m rag.kappa")


if __name__ == "__main__":
    main()
