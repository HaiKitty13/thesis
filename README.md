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

1. Memilih **satu atribut metadata anotator** yang paling berkaitan dengan pelabelan toksisitas menggunakan uji **Kruskal–Wallis** dan ukuran efek **η²H**.
2. Membandingkan model klasifikasi **dua tahap** berbasis BERT (IndoBERTweet dan NusaBERT): tahap 1 biner (toxic / non-toxic), tahap 2 multilabel (jenis toksisitas), dengan 3 strategi input:
   - **Text-only**: hanya teks
   - **Metadata terpilih**: teks + atribut metadata hasil analisis Kruskal–Wallis (preferensi politik)
   - **Metadata seluruh atribut**: teks + semua atribut metadata anotator
3. Mengembangkan **aplikasi web** klasifikasi toksisitas menggunakan model terbaik (lihat bagian Demo Web).

## Hasil Utama

### Pemilihan atribut metadata

Uji dilakukan pada persentase label toxic dari 32 anotator, memakai data latih tahap 1 sebelum *undersampling* (18.336 teks). Sepuluh atribut diuji dengan kategori aslinya; hanya Golput dan "-" yang digabung menjadi `Tidak_Memilih`.

| Atribut | H | p | η²H |
| --- | --- | --- | --- |
| **Preferensi politik** | 6,96 | 0,073 | **0,142** |
| Etnis | 15,38 | 0,353 | 0,081 |
| Disabilitas | 2,31 | 0,129 | 0,044 |
| 7 atribut lainnya | – | > 0,4 | < 0,01 |

Tidak ada atribut yang signifikan pada α = 0,05. **Preferensi politik dipilih secara eksploratif** karena ukuran efeknya terbesar dan setiap kelompoknya berisi lebih dari satu anotator.

### Perbandingan strategi

Macro F1 pada data uji, dinilai terhadap label mayoritas tiap kelompok preferensi politik:

| Model | Strategi | Tahap 1 (toxic / non-toxic) | Tahap 2 (jenis toksisitas) |
| --- | --- | --- | --- |
| IndoBERTweet | Text-only | 0,67 | 0,55 |
| IndoBERTweet | Metadata terpilih | 0,71 | 0,58 |
| IndoBERTweet | Metadata seluruh atribut | **0,76** | **0,61** |
| NusaBERT | Text-only | 0,68 | 0,51 |
| NusaBERT | Metadata terpilih | 0,70 | 0,56 |
| NusaBERT | Metadata seluruh atribut | 0,76 | 0,55 |
| GPT-6 Luna (zero-shot) | Metadata terpilih | 0,67 | 0,59 |

- Menambahkan metadata meningkatkan skor dibandingkan text-only pada kedua model dan kedua tahap.
- **IndoBERTweet + metadata seluruh atribut** mendapat skor tertinggi.
- **IndoBERTweet + metadata terpilih** lebih baik daripada LLM zero-shot pada tahap 1 (0,71 vs 0,67) dan setara pada tahap 2 (0,58 vs 0,59).

### Pengujian pada anotator baru

IndoBERTweet dilatih ulang tanpa label dari 7 anotator, lalu diuji pada ketujuh anotator tersebut (macro F1 tingkat anotator):

| Strategi | Tahap 1: lama → baru | Tahap 2: lama → baru |
| --- | --- | --- |
| Text-only | 0,69 → 0,69 | 0,50 → 0,43 |
| Metadata terpilih | 0,72 → 0,66 | 0,56 → **0,54** |
| Metadata seluruh atribut | 0,76 → **0,69** | 0,57 → 0,52 |

- **Tahap 1:** keunggulan strategi metadata hampir hilang. Metadata seluruh atribut hanya sedikit di atas text-only, sedangkan metadata terpilih berada di bawahnya.
- **Tahap 2:** metadata terpilih mendapat skor tertinggi dan penurunannya paling kecil.

## Struktur Folder

```
├── dataset/                 # Data yang dipakai
│   ├── data_thesis_full.csv                          # Dataset IndoDiscourse lengkap
│   ├── explode_dataset_using_latest_cleaned_text.csv # 1 baris = 1 label dari 1 anotator (teks sudah dibersihkan)
│   ├── annotator_demographic.csv                     # Metadata/demografi anotator
│   ├── splits_grouped_full.csv                       # Pembagian train/val/test yang dipakai (26.284 teks)
│   └── splits_grouped.csv                            # Pembagian lama (9.588 teks), tidak dipakai lagi
│
├── Metadata Analysis/       # Uji Kruskal–Wallis untuk memilih atribut metadata
│   └── metadata_analysis_kruskal_wallis.ipynb
│
├── Modeling/                # Training model (IndoBERTweet & NusaBERT)
│   ├── TextOnly/                # Strategi text-only
│   ├── MetadataTerpilih/        # Strategi metadata terpilih (preferensi politik)
│   └── MetadataSeluruhAtribut/  # Strategi metadata seluruh atribut
│
└── ModelEvaluation/         # Evaluasi dan perbandingan model
    ├── komparasi_model_3_strategi.ipynb             # Perbandingan 3 strategi
    ├── pengujian_model_pada_anotator_baru.ipynb     # Uji pada anotator yang tidak ikut training
    └── performa-LLM-dengan-metadata-pilihan.ipynb   # Perbandingan dengan LLM
```

## Alur Menjalankan

Jalankan notebook sesuai urutan berikut:

1. `Metadata Analysis/metadata_analysis_kruskal_wallis.ipynb` → menghasilkan atribut metadata terpilih
2. Notebook di `Modeling/` → training model untuk tiap strategi (data latih tahap 1 di-*undersampling* 1:3 setelah split)
3. Notebook di `ModelEvaluation/` → evaluasi dan perbandingan hasil

> **Catatan:**
> - Notebook di `Modeling/` dijalankan di **Kaggle** dengan GPU. Sesuaikan `DATA_DIR` dengan lokasi file `dataset/` kamu (misalnya `/kaggle/input/...`).
> - Notebook analisis metadata tidak membutuhkan GPU dan bisa dijalankan secara lokal. Isi `DATA_DIR` dengan `../dataset`.
> - Notebook di `Modeling/` membutuhkan file `preprocess.py` (fungsi `preprocess_text`) di folder data yang sama.
> - Notebook di `ModelEvaluation/` membaca file prediksi (`preds_*.csv`) hasil training. Sesuaikan path foldernya.

## Library Utama

`transformers`, `torch`, `datasets`, `scikit-learn`, `imbalanced-learn`, `optuna`, `pandas`, `numpy`, `scipy`, `matplotlib`, `emoji`

## Tim Penulis

- Evelyn Caristy Untariady
- Ni Komang Gayatri Kusuma Wardhani
- Audrey Theodora Phang
