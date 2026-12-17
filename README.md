# Klasifikasi Toksisitas Teks Berbahasa Indonesia Menggunakan Model BERT dengan Analisis Metadata Anotator pada Dataset IndoDiscourse

*(Indonesian Text Toxicity Classification Using BERT Models with Annotator Metadata Analysis on the IndoDiscourse Dataset)*

Repository kode untuk skripsi ini.

Data Science Program – Teknik Informatika, Universitas Bina Nusantara

## 🌐 Demo Web

👉 **[Link repo web](https://github.com/HaiKitty13/ToxiLens)** <!-- TODO: ganti dengan link repo web -->

👉 **[Link website](https://LINK-WEBSITE)** <!-- TODO: ganti dengan link web yang sudah di-deploy (hapus baris ini kalau tidak ada) -->

📄 **[Link skripsi / paper](https://LINK-SKRIPSI)** <!-- TODO: ganti dengan link skripsi/paper (hapus baris ini kalau tidak ada) -->

## Latar Belakang

Konten toksik seperti hinaan, serangan identitas, dan ancaman banyak beredar di media sosial Indonesia, apalagi menjelang momen politik seperti Pilpres 2024. Jumlahnya terlalu banyak untuk dimoderasi manual, jadi dibutuhkan sistem deteksi otomatis.

Masalahnya, model klasifikasi toksisitas biasanya dilatih dengan satu label hasil **majority vote** dari beberapa anotator. Padahal penilaian toksik atau tidak itu **subjektif** dan dipengaruhi latar belakang penilainya. Perbedaan penilaian antar anotator bukan selalu kesalahan, tapi bisa mencerminkan sudut pandang yang berbeda.

Dataset **IndoDiscourse** (28.477 teks) menyimpan label dari setiap anotator beserta **metadata demografisnya**, sehingga bisa dipakai untuk membangun model yang tidak hanya melihat isi teks, tetapi juga siapa yang menilainya.

## Tujuan

1. Mengidentifikasi **atribut metadata anotator yang paling berpengaruh** terhadap pelabelan toksisitas menggunakan GLMM (ICC, Odds Ratio, dan Wald Test Type III).
2. Membandingkan model klasifikasi **dua tahap** berbasis BERT (IndoBERTweet dan NusaBERT): tahap 1 biner (toxic / non-toxic), tahap 2 multilabel (jenis toksisitas), dengan 3 strategi input:
   - **Text-only**: hanya teks
   - **Metadata terpilih**: teks + atribut metadata hasil analisis GLMM
   - **Metadata seluruh atribut**: teks + semua atribut metadata anotator
3. Mengembangkan **aplikasi web** klasifikasi toksisitas menggunakan model terbaik (lihat bagian Demo Web).

## Hasil Utama

- **Preferensi politik** adalah atribut metadata yang paling konsisten berpengaruh terhadap pelabelan toksisitas.
- Strategi **metadata seluruh atribut** mendapat skor tertinggi, tapi keunggulannya hilang saat diuji pada anotator baru. Strategi **metadata terpilih** adalah yang paling stabil.
- Model terbaik: **IndoBERTweet + metadata terpilih**, dengan macro F1 **0.77** (klasifikasi toksisitas) dan **0.58** (klasifikasi jenis toksisitas). Hasil ini lebih baik daripada LLM zero-shot pada klasifikasi toksisitas (0.77 vs 0.72) dan setara pada klasifikasi jenis toksisitas (0.58 vs 0.59).

## Struktur Folder

```
├── dataset/                 # Data yang dipakai
│   ├── data_thesis_full.csv                          # Dataset IndoDiscourse lengkap
│   ├── explode_dataset_using_latest_cleaned_text.csv # 1 baris = 1 label dari 1 anotator (teks sudah dibersihkan)
│   ├── annotator_demographic.csv                     # Metadata/demografi anotator
│   └── splits_grouped.csv                            # Pembagian train/val/test
│
├── Metadata Analysis/       # Analisis GLMM untuk memilih atribut metadata
│   └── metadata_analysis_wald.ipynb
│
├── Modeling/                # Training model (IndoBERTweet & NusaBERT)
│   ├── TextOnly/                # Strategi text-only
│   ├── MetadataTerpilih/        # Strategi metadata terpilih
│   └── MetadataSeluruhAtribut/  # Strategi metadata seluruh atribut
│
└── ModelEvaluation/         # Evaluasi dan perbandingan model
    ├── komparasi_model_3_strategi.ipynb             # Perbandingan 3 strategi
    ├── pengujian_model_pada_anotator_baru.ipynb     # Uji pada anotator yang tidak ikut training
    └── performa_LLM_dengan_metadata_pilihan.ipynb   # Perbandingan dengan LLM
```

## Alur Menjalankan

Jalankan notebook sesuai urutan berikut:

1. `Metadata Analysis/metadata_analysis_wald.ipynb` → menghasilkan atribut metadata terpilih
2. Notebook di `Modeling/` → training model untuk tiap strategi
3. Notebook di `ModelEvaluation/` → evaluasi dan perbandingan hasil

> **Catatan:** Notebook dibuat untuk dijalankan di **Google Colab** / **Kaggle** (memakai GPU). Sesuaikan path dataset di dalam notebook (misalnya `/content/drive/MyDrive/data/...` atau `/kaggle/input/...`) dengan lokasi file `dataset/` kamu.

## Library Utama

`transformers`, `torch`, `datasets`, `scikit-learn`, `optuna`, `pandas`, `numpy`, `scipy`, `matplotlib`, `pymer4` / `statsmodels` (untuk GLMM)

## Tim Penulis

- Evelyn Caristy Untariady
- Ni Komang Gayatri Kusuma Wardhani
- Audrey Theodora Phang
