import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TMP = Path(tempfile.mkdtemp())
os.environ["PDF_PATH"] = str(TMP / "pa.pdf")
os.environ["GEMINI_API_KEY"] = "dummy"
os.environ["GEMINI_MODEL"] = "gemini-test-flash-lite"

from rag import chunking, config, dataset, llm, pdfio, retrievers  # noqa: E402

config.INDEX_DIR = TMP / "index"; config.INDEX_DIR.mkdir()
config.CACHE_DIR = TMP / "cache"; config.CACHE_DIR.mkdir()
config.RESULTS_DIR = TMP / "results"; config.RESULTS_DIR.mkdir()
config.DATA_DIR = TMP

PASAL = {
    1: ("BAB I", "KETENTUAN UMUM", "Dalam peraturan ini yang dimaksud dengan mahasiswa adalah peserta didik pada jenjang pendidikan tinggi di Universitas."),
    2: (None, None, "(1) Beban studi mahasiswa program sarjana pada semester pertama dan kedua ditetapkan sebanyak 20 SKS. (2) Beban studi semester berikutnya ditentukan berdasarkan IPS semester sebelumnya dengan ketentuan IPS di atas 3,00 boleh mengambil paling banyak 24 SKS."),
    3: ("BAB II", "PENILAIAN", "(1) Mahasiswa yang memiliki IPK paling sedikit 3,51 dan masa studi tidak lebih dari delapan semester lulus dengan predikat dengan pujian. (2) Predikat sangat memuaskan diberikan untuk IPK 3,01 sampai 3,50."),
    4: (None, None, "Mahasiswa yang memperoleh IPS kurang dari 2,00 selama dua semester berturut-turut diberikan peringatan akademik secara tertulis oleh dekan."),
    5: ("BAB III", "YUDISIUM", "Syarat mengikuti yudisium adalah telah menyelesaikan seluruh mata kuliah, lulus ujian tugas akhir, dan bebas tanggungan perpustakaan serta keuangan."),
}


def make_pdf(path):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    import textwrap
    c = canvas.Canvas(str(path), pagesize=A4)
    page = 1
    for n, (bab, judul, isi) in PASAL.items():
        y = 800
        c.drawString(50, 820, "Peraturan Akademik Universitas Muhammadiyah Malang")
        if bab:
            c.drawString(50, y, bab); y -= 16
            c.drawString(50, y, judul); y -= 22
        c.drawString(50, y, f"Pasal {n}"); y -= 18
        for line in textwrap.wrap(isi + " " + ("Ketentuan lain diatur dengan keputusan rektor. " * 6), 90):
            c.drawString(50, y, line); y -= 14
        c.drawString(290, 30, str(page))
        c.showPage(); page += 1
    c.save()


def fake_encoder(texts):
    vocab = sorted({w for p in PASAL.values() for w in retrievers.tokenize(p[2])} | {"cumlaude", "sks", "yudisium"})
    idx = {w: i for i, w in enumerate(vocab)}
    out = np.zeros((len(texts), len(vocab)))
    for r, t in enumerate(texts):
        for w in retrievers.tokenize(t.replace("query: ", "").replace("passage: ", "")):
            if w in idx:
                out[r, idx[w]] += 1
    return out + 1e-3


def fake_scorer(pairs):
    return [len(set(retrievers.tokenize(q)) & set(retrievers.tokenize(d))) for q, d in pairs]


class TestRag(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        make_pdf(TMP / "pa.pdf")
        config.PDF_PATH = TMP / "pa.pdf"
        cls.pages = pdfio.load_document(TMP / "pa.pdf")

    def test_pdf_clean(self):
        self.assertEqual(len(self.pages), 5)
        self.assertNotIn("Peraturan Akademik Universitas Muhammadiyah Malang", self.pages[1])
        self.assertTrue(self.pages[0].strip().startswith("BAB I"))

    def test_chunking(self):
        s1 = chunking.make_chunks(self.pages, "s1")
        s2 = chunking.make_chunks(self.pages, "s2")
        s3 = chunking.make_chunks(self.pages, "s3")
        self.assertGreaterEqual(len(s2), len(s1))
        self.assertEqual([c.pasal for c in s3], [f"Pasal {i}" for i in range(1, 6)])
        self.assertTrue(s3[2].text.startswith("BAB II PENILAIAN > Pasal 3"))
        self.assertEqual(s3[2].page_start, 3)
        long = chunking.structural_chunks(["Pasal 9\n" + "\n".join(f"({i}) " + "kata " * 120 for i in range(1, 6))], 400)
        self.assertGreater(len(long), 1)
        self.assertTrue(all(c.pasal == "Pasal 9" for c in long))

    def test_evidence(self):
        s3 = chunking.make_chunks(self.pages, "s3")
        k = "IPK paling sedikit 3,51 dan masa studi tidak lebih dari delapan semester"
        rel = [c.pasal for c in s3 if dataset.evidence_in(k, c.text)]
        self.assertEqual(rel, ["Pasal 3"])
        self.assertTrue(dataset.evidence_in("beban studi semester berikutnya ditentukan berdasarkan IPS semester sebelumnya extra extra extra",
                                            s3[1].text))
        self.assertFalse(dataset.evidence_in("syarat wisuda adalah membayar", s3[1].text))

    def test_retrievers(self):
        texts = [c.text for c in chunking.make_chunks(self.pages, "s3")]
        r = retrievers.build_retrievers(texts, "t", ["m1", "m2", "m3", "m3_norerank", "m2_rerank"],
                                        encoders={"e5": fake_encoder}, scorer=fake_scorer)
        q = "berapa IPK minimal predikat dengan pujian"
        for m in r:
            self.assertEqual(r[m].search(q, 3)[0][0], 2, m)
        self.assertEqual(retrievers.rrf([[1, 2, 3], [3, 1]])[0][0], 1)

    def test_hybrid_batch_search_matches_single_search(self):
        texts = [c.text for c in chunking.make_chunks(self.pages, "s3")]
        calls = []

        def scorer(pairs):
            calls.append(len(pairs))
            return fake_scorer(pairs)

        hybrid = retrievers.build_retrievers(
            texts, "batch-test", ["m3"], encoders={"e5": fake_encoder}, scorer=scorer
        )["m3"]
        queries = ["berapa IPK minimal predikat dengan pujian", "syarat mengikuti yudisium apa"]
        expected = [hybrid.search(query, 3) for query in queries]
        calls.clear()

        actual = hybrid.search_many(queries, 3)

        self.assertEqual([[i for i, _ in results] for results in actual],
                         [[i for i, _ in results] for results in expected])
        for actual_results, expected_results in zip(actual, expected):
            np.testing.assert_allclose(
                [score for _, score in actual_results], [score for _, score in expected_results]
            )
        self.assertEqual(calls, [len(queries) * min(20, len(texts))])

    def test_llm_cache_and_pick(self):
        self.assertEqual(llm._pick(["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
                                    "gemini-3.6-flash-lite-preview"], ["flash-lite", "flash"], ["preview"]),
                         "gemini-3.5-flash-lite")
        m = llm.LLM("gemini", min_interval=0)
        calls = []
        m._post = lambda p, t, n: calls.append(p) or "Jakarta"
        self.assertEqual(m.ask("x"), "Jakarta")
        self.assertEqual(m.ask("x"), "Jakarta")
        self.assertEqual(len(calls), 1)
        self.assertEqual(llm.extract_json('ok ```json\n[{"a": 1}]\n```'), [{"a": 1}])

    def test_draft_eval_flow(self):
        from rag import draft, eval_answers, eval_retrieval, pipeline, prompts

        class FakeLLM:
            provider, model = "gemini", "fake"

            def __init__(self, *a, **k):
                pass

            def ask(self, prompt, **kw):
                if "Buat" in prompt and "pertanyaan" in prompt:
                    text = prompt.split('"""')[1]
                    sent = text.strip().split("\n", 1)[-1][:200]
                    kut = " ".join(sent.split()[:12])
                    return json.dumps([{"pertanyaan": "tanya " + kut[:30], "jawaban": "jawab", "kutipan_bukti": kut,
                                        "jenis": "faktual"}])
                if "Kamu menilai" in prompt:
                    return '{"benar": 1, "faithfulness": 0.9, "alasan": "ok"}'
                return "Jawabannya ada (Pasal 3)."

        orig_llm, orig_ea = llm.LLM, eval_answers.LLM
        self.addCleanup(setattr, llm, "LLM", orig_llm)
        self.addCleanup(setattr, eval_answers, "LLM", orig_ea)
        llm.LLM = FakeLLM
        eval_answers.LLM = FakeLLM
        sys.argv = ["x", "--out", str(TMP / "draft.xlsx")]
        draft.main()
        rows = dataset.load(TMP / "draft.xlsx", only_ok=False)
        self.assertGreaterEqual(len(rows), 5 + 15)
        drafted = [r for r in rows if r["jenis"] != "di_luar"]
        self.assertTrue(all(r["kutipan_ok"] == "True" for r in drafted), drafted)
        # tandai semua ok, simpan, lalu evaluasi
        for r in rows:
            r["status"] = "ok"; r["split"] = "test"
        draft.write_excel(rows, TMP / "tanyapa.xlsx")
        enc = {"e5": fake_encoder, "ref": fake_encoder}
        orig = retrievers.build_retrievers
        retrievers_bt = lambda texts, tag, which, encoders=None, scorer=None: orig(texts, tag, which, enc, fake_scorer)
        self.addCleanup(setattr, eval_retrieval, "build_retrievers", eval_retrieval.build_retrievers)
        self.addCleanup(setattr, pipeline, "build_retrievers", pipeline.build_retrievers)
        eval_retrieval.build_retrievers = retrievers_bt
        pipeline.build_retrievers = retrievers_bt
        sys.argv = ["x", "--data", str(TMP / "tanyapa.xlsx"), "--methods", "m1,m2,m3,ref"]
        eval_retrieval.main()
        self.assertTrue((config.RESULTS_DIR / "retrieval.md").exists())
        sys.argv = ["x", "--data", str(TMP / "tanyapa.xlsx")]
        eval_answers.main()
        out = [json.loads(l) for l in (config.RESULTS_DIR / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(out), 4 * len(rows))
        self.assertTrue((config.RESULTS_DIR / "manual_check.xlsx").exists())
        self.assertIn("RAG Model 3", (config.RESULTS_DIR / "answers.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()


class TestRetry(unittest.TestCase):
    def test_server_busy_retry(self):
        m = llm.LLM.__new__(llm.LLM)
        m.provider, m.model, m.min_interval, m._last = "gemini", "x", 0, 0
        m.cache, m.cache_path = {}, config.CACHE_DIR / "t.jsonl"
        n = []
        def post(p, t, k):
            n.append(1)
            if len(n) < 3:
                raise llm.ServerBusy("503")
            return "ok"
        m._post = post
        import time as _t
        orig = _t.sleep
        llm.time.sleep = lambda s: None
        try:
            self.assertEqual(m.ask("q"), "ok")
        finally:
            llm.time.sleep = orig
        self.assertEqual(len(n), 3)
