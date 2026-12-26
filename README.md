# Chatbot Peraturan Akademik UMM (RAG)

Program Final Project: chatbot tanya-jawab Peraturan Rektor UMM No. 63/2026 tentang Peraturan Akademik,
membandingkan **BM25**, **Multilingual-E5**, dan **hybrid RRF + cross-encoder reranking** pada tiga cara
pemotongan dokumen (s1: 250 kata, s2: 250 kata + overlap 50, s3: per pasal).

## Persiapan (sekali saja, PowerShell)
```powershell
cd "C:\Users\ADMIN\Downloads\chatbot-pa"        # sesuaikan lokasi folder
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt                 # ±10 menit (ikut mengunduh PyTorch versi CPU)
Copy-Item .env.example .env
notepad .env                                    # tempel GEMINI_API_KEY=AIza... lalu simpan
```
Salin PDF Peraturan Akademik ke `data\peraturan_akademik_umm.pdf`.

## Langkah kerja
| No | Perintah | Hasil |
|---|---|---|
| 1 | `python -m rag.cek` | cek PDF terbaca, jumlah pasal & chunk, koneksi Gemini |
| 2 | `python -m rag.draft --max-pasal 3` | uji kecil draf pertanyaan |
| 3 | `python -m rag.draft` | **draf TanyaPA** → `data\tanyapa_draft.xlsx` |
| 4 | (manual di Excel) | periksa tiap baris, ubah `status` jadi `ok`/`buang`, simpan sebagai `data\tanyapa.xlsx` |
| 5 | `python -m rag.eval_retrieval` | **Tabel 3** (tanpa LLM) → `results\retrieval.md` |
| 6 | `python -m rag.eval_retrieval --methods m3_norerank,m2_rerank,ref` | ablasi |
| 7 | `python -m rag.eval_answers --best s3:m3 --bm25 s3:m1` | **Tabel 4** → `results\answers.md` (isi `--best` sesuai hasil langkah 5) |
| 8 | isi `results\manual_check.xlsx`, lalu `python -m rag.kappa` | kesepakatan penilaian manual vs LLM |
| 9 | `streamlit run streamlit_app.py` | aplikasi web di http://localhost:8501 |

Langkah 5 pertama kali mengunduh model E5 dan BGE-reranker (±3–4 GB, sekali saja).
Model 3 melakukan reranking secara batch dan menampilkan progress bar; waktu inferensi tetap
bergantung pada CPU yang tersedia dan jumlah pertanyaan uji.
Panggilan LLM disimpan di folder `cache\`, jadi menjalankan ulang tidak menghabiskan kuota.
Bila kuota Gemini harian habis, program berhenti dengan rapi; jalankan perintah yang sama besok,
atau isi `GROQ_API_KEY` dan set `JUDGE_PROVIDER=groq` agar penilaian memakai Groq.

## Deploy ke Streamlit Community Cloud
1. Pastikan `data\peraturan_akademik_umm.pdf` dan `gedung.png` sudah ada dan ikut di-push ke branch GitHub.
2. Buat app di Streamlit Community Cloud dan isi **Main file path** dengan `streamlit_app.py`.
3. Di **App settings → Secrets**, tambahkan API key sebagai TOML tingkat teratas
   (jangan letakkan di dalam section), misalnya:
   ```toml
   GEMINI_API_KEY = "..."
   ```
4. Pastikan **Main file path** adalah `streamlit_app.py`, lalu deploy. Jika Secrets
   baru saja diubah, simpan lalu reboot app. PDF wajib tersedia pada path
   `data\peraturan_akademik_umm.pdf`; jangan masukkan API key ke repository.

## Memeriksa draf TanyaPA (langkah 4)
- `kutipan_bukti` harus **persis sama** dengan teks PDF (copy-paste). `kutipan_ok = FALSE` berarti tidak ditemukan persis.
- Pastikan `jawaban` benar menurut pasalnya, dan kalimat `pertanyaan` terdengar seperti mahasiswa.
- 15 baris `di_luar` sudah disediakan; cek bahwa jawabannya memang tidak ada di dokumen.
- Target ±120 baris `ok`: ±40 faktual, ±40 parafrase, ±25 prosedural, ±15 di_luar.
- Kolom `split` boleh kosong (dibagi otomatis ±1/6 dev, sisanya test).

## Struktur
`rag/pdfio.py` baca & bersihkan PDF · `rag/chunking.py` s1/s2/s3 · `rag/retrievers.py` BM25, E5, hybrid+rerank ·
`rag/llm.py` Gemini/Groq + cache · `rag/draft.py` draf TanyaPA · `rag/eval_retrieval.py` Hit@k & MRR ·
`rag/eval_answers.py` akurasi, faithfulness, sitasi · `rag/kappa.py` · `rag/app.py` UI Streamlit ·
`streamlit_app.py` entry point deploy · `tests/` uji otomatis.
