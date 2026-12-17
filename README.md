# Klasifikasi Toksisitas Teks Berbahasa Indonesia dengan Metadata Anotator

Repository kode untuk skripsi:

> **Klasifikasi Toksisitas Teks Berbahasa Indonesia Menggunakan Model BERT dengan Analisis Metadata Anotator pada Dataset IndoDiscourse**
> *(Indonesian Text Toxicity Classification Using BERT Models with Annotator Metadata Analysis on the IndoDiscourse Dataset)*

Data Science Program – Teknik Informatika, Universitas Bina Nusantara

## 🌐 Demo Web

👉 **[Link repo web](https://github.com/USERNAME/NAMA-REPO-WEB)** <!-- TODO: ganti dengan link repo web -->

👉 **[Link website](https://LINK-WEBSITE)** <!-- TODO: ganti dengan link web yang sudah di-deploy (hapus baris ini kalau tidak ada) -->

## Ringkasan

Penilaian apakah sebuah teks "toxic" itu subjektif dan bisa berbeda antar anotator. Penelitian ini:

1. **Mencari atribut metadata anotator yang paling berpengaruh** terhadap pelabelan toksisitas menggunakan GLMM (ICC, Odds Ratio, dan Wald Test Type III). Hasilnya: **preferensi politik** adalah atribut yang paling konsisten.
2. **Membandingkan 3 strategi pemodelan** dengan IndoBERTweet dan NusaBERT dalam klasifikasi dua tahap (toxic / tidak toxic, lalu jenis toksisitas):
   - **Text-only**: hanya teks
   - **Metadata terpilih**: teks + atribut metadata hasil analisis GLMM
   - **Metadata seluruh atribut**: teks + semua atribut metadata anotator
3. **Mengevaluasi** model dengan uji paired bootstrap, termasuk pada anotator baru yang tidak ikut training, serta membandingkannya dengan LLM (zero-shot).

**Hasil utama:** model terbaik adalah **IndoBERTweet + metadata terpilih**, dengan macro F1 **0.77** (klasifikasi toksisitas) dan **0.58** (klasifikasi jenis toksisitas).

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
