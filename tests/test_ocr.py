import os
import sys
import tempfile
import unittest
from pathlib import Path

from rag import config, llm, ocr, pipeline


class TestOCR(unittest.TestCase):
    def test_sidecar_and_ocr(self):
        from reportlab.pdfgen import canvas
        tmp = Path(tempfile.mkdtemp())
        pdf = tmp / "scan.pdf"
        c = canvas.Canvas(str(pdf))
        for i in range(3):
            c.rect(50, 50, 100, 100)  # tanpa teks: meniru PDF hasil scan
            c.showPage()
        c.save()
        config.PDF_PATH = pdf
        config.CACHE_DIR = tmp
        os.environ["GEMINI_API_KEY"] = "x"; config.GEMINI_API_KEY = "x"; config.GEMINI_MODEL = "gemini-x-flash-lite"
        calls = []

        def fake_ask_pdf(self, b, prompt, max_tokens=8192):
            calls.append(len(b))
            if len(calls) == 1:
                return "=== Halaman 1 ===\nBAB I\nUMUM\nPasal 1\nIsi pasal satu tentang SKS.\n=== Halaman 2 ===\nPasal 2\nIsi pasal dua."
            return "=== Halaman 1 ===\nPasal 3\nIsi pasal tiga tentang yudisium.\n=== Halaman 2 ===\nekstra"
        orig = llm.LLM.ask_pdf
        llm.LLM.ask_pdf = fake_ask_pdf
        self.addCleanup(setattr, llm.LLM, "ask_pdf", orig)
        sys.argv = ["x", "--pages", "2"]
        ocr.main()
        self.assertEqual(len(calls), 2)
        pages = pipeline.load_pages(pdf)
        self.assertGreaterEqual(len(pages), 3)
        ch = pipeline.load_chunks("s3", pdf)
        self.assertEqual([x.pasal for x in ch], ["Pasal 1", "Pasal 2", "Pasal 3"])
        self.assertEqual(len(pages), 3)


if __name__ == "__main__":
    unittest.main()
