"""Prompt untuk menjawab, membuat draf pertanyaan, dan menilai jawaban."""

NOT_FOUND = "Informasi tersebut tidak ditemukan dalam Peraturan Akademik."

ANSWER_PROMPT = """Kamu adalah asisten akademik Universitas Muhammadiyah Malang (UMM).
Jawab pertanyaan mahasiswa HANYA berdasarkan kutipan Peraturan Akademik UMM di bawah.

Aturan:
- Jawab singkat dan jelas dalam bahasa Indonesia (1-4 kalimat).
- Sebutkan sumber dalam format (Pasal X) atau (Pasal X ayat Y) di akhir jawaban.
- Jika kutipan tidak memuat jawabannya, jawab persis: "{not_found}"
- Jangan menambahkan informasi yang tidak ada di kutipan.

Kutipan Peraturan Akademik:
{context}

Pertanyaan: {question}
Jawaban:"""

NO_RAG_PROMPT = """Kamu adalah asisten akademik Universitas Muhammadiyah Malang (UMM).
Jawab pertanyaan mahasiswa tentang Peraturan Akademik UMM secara singkat (1-4 kalimat) dalam bahasa Indonesia,
dan sebutkan pasalnya bila kamu tahu. Jika tidak tahu, jawab persis: "{not_found}"

Pertanyaan: {question}
Jawaban:"""

DRAFT_PROMPT = """Berikut satu bagian dari Peraturan Akademik Universitas Muhammadiyah Malang.

{label}
\"\"\"
{text}
\"\"\"

Buat {n} pertanyaan yang mungkin diajukan MAHASISWA tentang bagian ini, beserta jawabannya.
Aturan:
- Pertanyaan memakai bahasa mahasiswa sehari-hari, BUKAN menyalin kalimat dokumen
  (contoh: "kalau IPK saya 2,7 bisa dapat cumlaude?" bukan "apa syarat predikat dengan pujian").
- Jawaban singkat, benar menurut teks di atas.
- "kutipan_bukti" WAJIB disalin persis kata demi kata dari teks di atas (satu kalimat atau frasa, 8-40 kata)
  yang memuat jawabannya.
- "jenis": "faktual" (angka/syarat tertulis langsung), "parafrase" (kata di pertanyaan berbeda dari dokumen),
  atau "prosedural" (langkah/urutan).
- Lewati jika bagian ini hanya berisi definisi umum yang tidak mungkin ditanyakan mahasiswa: kembalikan [].

Jawab HANYA dengan JSON list:
[{{"pertanyaan": "...", "jawaban": "...", "kutipan_bukti": "...", "jenis": "..."}}]"""

JUDGE_PROMPT = """Kamu menilai jawaban chatbot akademik.

Pertanyaan: {question}
Jawaban acuan (benar): {reference}
Konteks yang diberikan ke chatbot:
\"\"\"
{context}
\"\"\"
Jawaban chatbot: {answer}

Nilai dua hal:
1. "benar": 1 jika inti jawaban chatbot sesuai jawaban acuan (boleh beda kata-kata, tidak boleh beda angka/syarat),
   0 jika salah, tidak lengkap pada bagian penting, atau menolak menjawab padahal acuannya ada.
   Jika jawaban acuan menyatakan informasi tidak ada di dokumen, beri 1 hanya bila chatbot juga menyatakan tidak tahu/tidak ditemukan.
2. "faithfulness": proporsi klaim dalam jawaban chatbot yang didukung konteks (0.0 sampai 1.0).
   Jika chatbot menyatakan informasi tidak ditemukan, beri 1.0.

Jawab HANYA dengan JSON: {{"benar": 0 atau 1, "faithfulness": angka, "alasan": "singkat"}}"""
