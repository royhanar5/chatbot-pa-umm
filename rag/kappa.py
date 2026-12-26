"""Kesepakatan penilaian manual vs LLM penilai (Cohen's kappa).

    python -m rag.kappa                       # membaca results/manual_check.xlsx
"""
from __future__ import annotations

import argparse
from collections import Counter

from . import config


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(config.RESULTS_DIR / "manual_check.xlsx"))
    a = ap.parse_args()
    df = pd.read_excel(a.file).dropna(subset=["benar_manual"])
    m = df["benar_manual"].astype(int).tolist()
    l = df["benar_llm"].astype(int).tolist()
    agree = sum(x == y for x, y in zip(m, l))
    print(f"{len(m)} sampel, sepakat {agree} ({100*agree/max(1,len(m)):.1f}%), Cohen's kappa = {cohen_kappa(m, l):.3f}")
    print(f"akurasi menurut penilaian manual = {100*sum(m)/max(1,len(m)):.1f}%, menurut LLM = {100*sum(l)/max(1,len(l)):.1f}%")


if __name__ == "__main__":
    main()
