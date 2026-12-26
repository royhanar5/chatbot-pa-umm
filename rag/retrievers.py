"""Metode pencarian: BM25 (Model 1), dense E5 (Model 2), hybrid RRF + reranking (Model 3).

Semua retriever punya antarmuka: search(query, k) -> list[(index_chunk, skor)].
Model embedding & reranker dimuat lewat sentence-transformers dan jalan di CPU.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import config

STOPWORDS = set("""ada adalah agar akan aku anda apa apabila atas atau bagaimana bagi bahwa baik bahkan
banyak beberapa begitu belum berapa berupa bila bisa boleh cara dalam dan dapat dari dengan di dia
dimaksud harus hingga ia ialah ini itu jadi jika juga kalau kami kamu kapan karena ke kepada ketika
kita lagi lain maka mana masih melalui menjadi mereka merupakan meski mungkin nya oleh pada para
paling per perlu saat saja sama sampai saya se sebagai sebagaimana sebelum sedang sehingga sekarang
selama seluruh semua sendiri seperti serta setelah setiap sudah supaya tanpa tapi telah tentang
terhadap tersebut tetapi tidak untuk usai waktu yaitu yakni yang nggak gak ga dong sih kah lah ya""".split())


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]


class BM25:
    """BM25Okapi tanpa dependensi luar."""
    name = "bm25"

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lens) / max(1, len(self.lens))
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (d, L) in enumerate(zip(self.docs, self.lens)):
            s = 0.0
            for w in q:
                f = d.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avgdl))
            out[i] = s
        return out

    def search(self, query: str, k: int = 5):
        sc = self.scores(query)
        order = np.argsort(-sc)[:k]
        return [(int(i), float(sc[i])) for i in order]


_MODEL_CACHE: dict = {}


def _st_model(name: str):
    if name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer
        _MODEL_CACHE[name] = SentenceTransformer(name, device="cpu")
    return _MODEL_CACHE[name]


def warmup(retriever) -> None:
    """Muat model (embedding & reranker) di awal supaya pertanyaan pertama tidak lambat."""
    retriever.search("tes", 3)


def _cross_encoder(name: str):
    key = "ce:" + name
    if key not in _MODEL_CACHE:
        from sentence_transformers import CrossEncoder
        _MODEL_CACHE[key] = CrossEncoder(name, device="cpu", max_length=config.RERANK_MAXLEN)
    return _MODEL_CACHE[key]


class Dense:
    """Dense retrieval. Model E5 memakai awalan 'query: ' dan 'passage: '."""

    def __init__(self, texts: list[str], model_name: str = config.DENSE_MODEL, cache_tag: str = "", encoder=None):
        self.model_name = model_name
        self.name = "dense:" + model_name.split("/")[-1]
        self.e5 = "e5" in model_name.lower()
        self.encoder = encoder  # untuk pengujian: fungsi list[str] -> np.ndarray
        h = hashlib.md5(("\n".join(texts) + model_name).encode("utf-8")).hexdigest()[:12]
        cache = config.INDEX_DIR / f"emb_{cache_tag}_{h}.npy"
        if cache.exists():
            self.emb = np.load(cache)
        else:
            self.emb = self._encode([("passage: " + t) if self.e5 else t for t in texts])
            np.save(cache, self.emb)

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.encoder is not None:
            v = np.asarray(self.encoder(texts), dtype=np.float32)
        else:
            v = _st_model(self.model_name).encode(texts, batch_size=16, normalize_embeddings=True,
                                                  show_progress_bar=len(texts) > 32)
        v = np.asarray(v, dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def search(self, query: str, k: int = 5):
        q = self._encode([("query: " + query) if self.e5 else query])[0]
        sc = self.emb @ q
        order = np.argsort(-sc)[:k]
        return [(int(i), float(sc[i])) for i in order]

    def search_many(self, queries: list[str], k: int = 5) -> list[list[tuple[int, float]]]:
        if not queries:
            return []
        inputs = [("query: " + query) if self.e5 else query for query in queries]
        query_embeddings = self._encode(inputs)
        scores = query_embeddings @ self.emb.T
        return [
            [(int(i), float(scores[row, i])) for i in np.argsort(-scores[row])[:k]]
            for row in range(len(queries))
        ]


def rrf(rankings: list[list[int]], c: int = 60) -> list[tuple[int, float]]:
    s: dict[int, float] = {}
    for r in rankings:
        for rank, i in enumerate(r, 1):
            s[i] = s.get(i, 0.0) + 1.0 / (c + rank)
    return sorted(s.items(), key=lambda x: -x[1])


class Hybrid:
    """BM25 + dense digabung dengan RRF, opsional diurutkan ulang cross-encoder (Model 3)."""

    def __init__(self, texts: list[str], bm25: BM25, dense: Dense, rerank: bool = True,
                 n_candidates: int = 20, reranker_name: str = config.RERANK_MODEL, scorer=None):
        self.texts, self.bm25, self.dense = texts, bm25, dense
        self.rerank, self.n = rerank, n_candidates
        self.reranker_name = reranker_name
        self.scorer = scorer  # untuk pengujian: fungsi list[(q, doc)] -> skor
        self.name = "hybrid+rerank" if rerank else "hybrid"

    def search(self, query: str, k: int = 5):
        a = [i for i, _ in self.bm25.search(query, self.n)]
        b = [i for i, _ in self.dense.search(query, self.n)]
        fused = rrf([a, b])[: self.n]
        if not self.rerank:
            return fused[:k]
        pairs = [(query, self.texts[i]) for i, _ in fused]
        sc = self.scorer(pairs) if self.scorer else _cross_encoder(self.reranker_name).predict(pairs, batch_size=8)
        order = np.argsort(-np.asarray(sc))[:k]
        return [(fused[j][0], float(sc[j])) for j in order]

    def search_many(self, queries: list[str], k: int = 5) -> list[list[tuple[int, float]]]:
        """Rerank multiple queries together to avoid repeated model setup and tokenization."""
        fused_by_query = []
        pairs = []
        ranges = []
        dense_rankings = self.dense.search_many(queries, self.n)
        for query, dense_ranking in zip(queries, dense_rankings):
            a = [i for i, _ in self.bm25.search(query, self.n)]
            b = [i for i, _ in dense_ranking]
            fused = rrf([a, b])[: self.n]
            fused_by_query.append(fused)
            start = len(pairs)
            pairs.extend((query, self.texts[i]) for i, _ in fused)
            ranges.append((start, len(pairs)))

        if not pairs:
            return [[] for _ in queries]

        if self.scorer:
            scores = self.scorer(pairs)
        else:
            scores = _cross_encoder(self.reranker_name).predict(
                pairs, batch_size=8, show_progress_bar=True
            )
        scores = np.asarray(scores).reshape(-1)
        if len(scores) != len(pairs):
            raise ValueError(f"Reranker returned {len(scores)} scores for {len(pairs)} query-document pairs")

        results = []
        for fused, (start, end) in zip(fused_by_query, ranges):
            query_scores = scores[start:end]
            order = np.argsort(-query_scores)[:k]
            results.append([(fused[j][0], float(query_scores[j])) for j in order])
        return results


class DenseRerank:
    """Ablasi: dense + reranking tanpa BM25."""

    def __init__(self, texts, dense: Dense, n_candidates: int = 20, scorer=None):
        self.texts, self.dense, self.n, self.scorer = texts, dense, n_candidates, scorer
        self.name = "dense+rerank"

    def search(self, query: str, k: int = 5):
        cand = self.dense.search(query, self.n)
        pairs = [(query, self.texts[i]) for i, _ in cand]
        sc = self.scorer(pairs) if self.scorer else _cross_encoder(config.RERANK_MODEL).predict(pairs, batch_size=8)
        order = np.argsort(-np.asarray(sc))[:k]
        return [(cand[j][0], float(sc[j])) for j in order]


def build_retrievers(texts: list[str], cache_tag: str, which: list[str], encoders: dict | None = None,
                     scorer=None) -> dict:
    """which: subset dari m1, m2, m3, m3_norerank, m2_rerank, ref."""
    encoders = encoders or {}
    out = {}
    t0 = time.time()
    bm25 = BM25(texts) if any(w in which for w in ("m1", "m3", "m3_norerank")) else None
    dense = None
    if any(w in which for w in ("m2", "m3", "m3_norerank", "m2_rerank")):
        dense = Dense(texts, config.DENSE_MODEL, cache_tag + "_e5", encoders.get("e5"))
    if "m1" in which:
        out["m1"] = bm25
    if "m2" in which:
        out["m2"] = dense
    if "m3" in which:
        out["m3"] = Hybrid(texts, bm25, dense, True, scorer=scorer)
    if "m3_norerank" in which:
        out["m3_norerank"] = Hybrid(texts, bm25, dense, False)
    if "m2_rerank" in which:
        out["m2_rerank"] = DenseRerank(texts, dense, scorer=scorer)
    if "ref" in which:
        out["ref"] = Dense(texts, config.REF_MODEL, cache_tag + "_ref", encoders.get("ref"))
    print(f"indeks {cache_tag}: {len(texts)} chunk, {', '.join(out)} siap ({time.time() - t0:.1f} s)")
    return out
