"""Evaluasi pencarian (Tabel 3 proposal). TIDAK memakai LLM, jadi tidak menghabiskan kuota API.

    python -m rag.eval_retrieval --data data/tanyapa.xlsx
    python -m rag.eval_retrieval --data data/tanyapa.xlsx --methods m1,m2,m3,m3_norerank,m2_rerank,ref --split all

Hasil: results/retrieval.csv, results/retrieval.md, dan results/retrieval_detail_<s>_<m>.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import time

from . import config, dataset
from .pipeline import load_chunks
from .retrievers import Hybrid, build_retrievers

NAMES = {"m1": "Model 1 (BM25)", "m2": "Model 2 (E5)", "m3": "Model 3 (usulan)",
         "m3_norerank": "Ablasi: hybrid tanpa rerank", "m2_rerank": "Ablasi: E5 + rerank",
         "ref": "Referensi utama (MiniLM)"}


def evaluate(questions: list[dict], chunks, retriever, ks=(1, 3, 5)) -> tuple[dict, list[dict]]:
    texts = [c.text for c in chunks]
    hits = {k: 0 for k in ks}
    rr, times, detail, n = 0.0, [], [], 0
    if isinstance(retriever, Hybrid) and retriever.rerank:
        t0 = time.perf_counter()
        search_results = retriever.search_many([q["pertanyaan"] for q in questions], max(ks))
        avg_ms = 1000 * (time.perf_counter() - t0) / max(1, len(questions))
        times = [avg_ms] * len(questions)
    else:
        search_results = []
        for q in questions:
            t0 = time.perf_counter()
            search_results.append(retriever.search(q["pertanyaan"], max(ks)))
            times.append(time.perf_counter() - t0)

    for q, res in zip(questions, search_results):
        rel = {i for i, t in enumerate(texts) if dataset.evidence_in(q["kutipan_bukti"], t)}
        ranked = [i for i, _ in res]
        first = next((r for r, i in enumerate(ranked, 1) if i in rel), None)
        detail.append({"id": q["id"], "pertanyaan": q["pertanyaan"], "relevan": sorted(rel), "hasil": ranked,
                       "rank": first, "pasal_hasil": [chunks[i].pasal for i in ranked]})
        if not rel:
            continue  # kutipan tidak ditemukan di chunk mana pun -> perbaiki dataset
        n += 1
        for k in ks:
            hits[k] += int(first is not None and first <= k)
        rr += 1.0 / first if first else 0.0
    out = {f"hit@{k}": hits[k] / n if n else 0.0 for k in ks}
    out.update({"mrr@5": rr / n if n else 0.0, "n": n, "ms": 1000 * sum(times) / max(1, len(times))})
    return out, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR / "tanyapa.xlsx"))
    ap.add_argument("--split", default="test", help="test / dev / all")
    ap.add_argument("--scenarios", default="s1,s2,s3")
    ap.add_argument("--methods", default="m1,m2,m3")
    a = ap.parse_args()

    qs = [q for q in dataset.load(a.data) if q["jenis"] != "di_luar" and q["kutipan_bukti"]]
    if a.split != "all":
        qs = [q for q in qs if q["split"] == a.split]
    print(f"{len(qs)} pertanyaan ({a.split}) dengan kutipan bukti")
    methods = a.methods.split(",")
    rows = []
    for sc in a.scenarios.split(","):
        chunks = load_chunks(sc)
        rets = build_retrievers([c.text for c in chunks], sc, methods)
        missing = [q["id"] for q in qs if not any(dataset.evidence_in(q["kutipan_bukti"], c.text) for c in chunks)]
        if missing:
            print(f"  [{sc}] PERINGATAN: kutipan tidak ditemukan di dokumen untuk {len(missing)} soal: {missing[:10]}")
        for m in methods:
            res, detail = evaluate(qs, chunks, rets[m])
            row = {"skenario": sc, "model": NAMES.get(m, m), "chunk": len(chunks), **res}
            rows.append(row)
            print(f"  [{sc}] {row['model']:<28} Hit@1 {res['hit@1']:.3f}  Hit@3 {res['hit@3']:.3f}  "
                  f"Hit@5 {res['hit@5']:.3f}  MRR@5 {res['mrr@5']:.3f}  {res['ms']:.0f} ms")
            with (config.RESULTS_DIR / f"retrieval_detail_{sc}_{m}.jsonl").open("w", encoding="utf-8") as f:
                for d in detail:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
    keys = ["skenario", "model", "chunk", "hit@1", "hit@3", "hit@5", "mrr@5", "ms", "n"]
    with (config.RESULTS_DIR / "retrieval.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = ["| Skenario | Model | Jumlah chunk | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | MRR@5 | Waktu cari (ms) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['skenario'].upper()} | {r['model']} | {r['chunk']} | {100*r['hit@1']:.1f} | {100*r['hit@3']:.1f} | "
                  f"{100*r['hit@5']:.1f} | {r['mrr@5']:.3f} | {r['ms']:.0f} |")
    (config.RESULTS_DIR / "retrieval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    best = max(rows, key=lambda r: (r["hit@5"], r["mrr@5"]))
    print("\n" + "\n".join(md))
    print(f"\nKonfigurasi terbaik: {best['skenario']} + {best['model']}  -> hasil di folder results/")


if __name__ == "__main__":
    main()
