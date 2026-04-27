# 🎵 Klasifikasi Suara Lingkungan Menggunakan Pendekatan Multimodal Prototypical Learning pada Dataset ESC-50

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch)
![CLAP](https://img.shields.io/badge/LAION--CLAP-Multimodal-blueviolet?style=for-the-badge)
![ESC-50](https://img.shields.io/badge/Dataset-ESC--50-orange?style=for-the-badge)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab)

**Proyek Deep Learning — Kelompok 7**

Reimplementasi paper *"A Multimodal Prototypical Approach for Unsupervised Sound Classification"* (INTERSPEECH 2023)

</div>

---

## 👥 Anggota Kelompok

| No | Nama | NIM |
|:--:|------|:---:|
| 1 | Aisyah Wilda Fauziah Amanda | 11231005 |
| 2 | Galuh Juliviana Romanita | 11231027 |
| 3 | Mahardika Arka | 11231037 |
| 4 | Muhammad Shadiq Al-Fatiy | 11231065 |
| 5 | Olivia Dafina | 11231077 |

---

## 📋 Deskripsi Proyek

Proyek ini merupakan reimplementasi dari paper:

> **"A Multimodal Prototypical Approach for Unsupervised Sound Classification"**
> Saksham Singh Kushwaha et al., *INTERSPEECH 2023*
> 🔗 [Repositori Paper](https://github.com/sakshamsingh1/audio_text_proto)

### Ide Utama

Metode **Prototypical Learning** ini mengklasifikasikan suara lingkungan **tanpa training loop** sama sekali. Klasifikasi dilakukan menggunakan model **LAION-CLAP** yang sudah pre-trained, dengan pendekatan:

```
FASE 1 — PROTOTYPE BUILDING:
  Tiap kelas → ambil semua audio training → encode → centroid = PROTOTYPE
  Output: 50 prototype, masing-masing vektor 512-dim

FASE 2 — INFERENCE:
  Audio baru → encode → cosine similarity ke 50 prototype → label terdekat
```

> ✅ Tidak ada training loop
> ✅ Tidak ada backpropagation
> ✅ Tidak ada parameter yang di-update
> ✅ Hasilnya setara supervised MLP yang ditraining penuh!

**Akurasi Proto-LC di paper: 96% pada ESC-50 (Table 1)**

---

## 🗂️ Dataset: ESC-50

| Properti | Detail |
|----------|--------|
| Nama | Environmental Sound Classification 50 (ESC-50) |
| Jumlah Kelas | 50 kelas suara lingkungan |
| Total Sampel | 2.000 file audio |
| Durasi per File | 5 detik |
| Format | `.wav` (44.1kHz) |
| Folds | 5 fold (fold 5 = test set) |
| Sumber | [GitHub ESC-50](https://github.com/karoldvl/ESC-50) |

Kategori suara mencakup: hewan, suara alam, suara manusia, efek suara dalam ruangan, dan transportasi perkotaan.

---

## 🧠 Arsitektur Model

### LAION-CLAP (Contrastive Language-Audio Pretraining)

Model yang digunakan adalah **LAION-CLAP** yang terdiri dari dua encoder:

```
┌─────────────────────────────────────────────────────┐
│  Text Encoder (RoBERTa-based)                       │
│  Input  : string teks (prompt kelas)                │
│  Output : vektor 512-dim                            │
└─────────────────────────────────────────────────────┘
              ↕ Joint Embedding Space
┌─────────────────────────────────────────────────────┐
│  Audio Encoder (HTSAT + Feature Fusion)             │
│  Input  : file .wav (48kHz, mono)                   │
│  Output : vektor 512-dim                            │
└─────────────────────────────────────────────────────┘
```

- **Text Encoder**: RoBERTa-based, menghasilkan embedding 512-dim dari prompt teks.
- **Audio Encoder**: HTSAT (Hierarchical Token-Semantic Audio Transformer) + Feature Fusion.
- **Joint Space**: Teks & audio berada di ruang embedding yang sama.
- **Similarity**: Cosine similarity dalam rentang [-1, 1].

### Varian Metode Prototypical

| Metode | Deskripsi | Prototype Source |
|--------|-----------|-----------------|
| **Proto-LC** | Language-guided prototypes (fully unsupervised) | Teks prompt per kelas |
| **Proto-A** | Audio prototypes (supervised) | Centroid audio training |
| **Proto-LA** | Gabungan Language + Audio | Teks + Audio |

---

## 📓 Struktur Notebook

File: `prototype_unsupervised_audio_text.ipynb`

### Segmen 1 — Data Pipeline (STEP 1–11)

| Step | Konten |
|------|--------|
| **STEP 1** | Cek GPU & Setup Environment |
| **STEP 2** | Install Dependencies |
| **STEP 3** | Mount Google Drive |
| **STEP 4** | Download Dataset ESC-50 |
| **STEP 5** | Download Pre-trained CLAP Model |
| **STEP 6** | Eksplorasi Dataset & Metadata |
| **STEP 7** | Preprocessing Audio (resample ke 48kHz) |
| **STEP 8** | Ekstraksi Audio Embedding dengan CLAP |
| **STEP 9** | Ekstraksi Text Embedding dengan CLAP |
| **STEP 10** | Normalisasi & Simpan Embedding |
| **STEP 11** | Visualisasi Embedding (t-SNE/PCA) |

### Segmen 2 — Arsitektur Model (STEP 12A–12C)

| Step | Konten |
|------|--------|
| **STEP 12A** | Load CLAP & Verifikasi Joint Space |
| **STEP 12B** | Demo Cosine Similarity Audio-Teks |
| **STEP 12C** | Eksplorasi Prompt Engineering |

Prompt terbaik: `"This is a sound of {class}"`

### Segmen 3 — Demo Prototype Building & Inference (STEP 13A–13D)

| Step | Konten |
|------|--------|
| **STEP 13A** | Prototype Building (centroid per kelas) |
| **STEP 13B** | Simpan Prototype & Visualisasi Similarity Matrix |
| **STEP 13C** | Inference: Klasifikasi 1 Audio Baru |
| **STEP 13D** | Demo Multi-Kelas dengan Visualisasi |

---

## ⚙️ Teknologi & Library

| Library | Versi | Kegunaan |
|---------|-------|----------|
| `torch` | 2.x | Deep learning framework |
| `numpy` | ≥1.24 | Operasi numerik |
| `pandas` | ≥2.0 | Manajemen metadata |
| `matplotlib` | ≥3.7 | Visualisasi |
| `librosa` | ≥0.10 | Audio processing |
| `laion_clap` | latest | Model CLAP pre-trained |
| `tqdm` | ≥4.65 | Progress bar |
| `scikit-learn` | ≥1.3 | t-SNE, evaluasi |

---

## 🚀 Cara Menjalankan

### Prasyarat

- Akun Google dengan Google Drive
- Google Colab (disarankan dengan GPU T4)
- Koneksi internet untuk download dataset & model

### Langkah-langkah

1. **Upload notebook ke Google Colab**
   - Buka [Google Colab](https://colab.research.google.com)
   - Upload file `prototype_unsupervised_audio_text.ipynb`

2. **Aktifkan GPU Runtime**
   ```
   Runtime → Change runtime type → Hardware accelerator → T4 GPU
   ```

3. **Jalankan sel secara berurutan**
   - Mulai dari STEP 1 (setup environment)
   - Mount Google Drive saat diminta
   - Semua dependency akan diinstall otomatis

4. **Estimasi Waktu Eksekusi**
   | Tahap | Estimasi |
   |-------|----------|
   | Install dependencies | ~3–5 menit |
   | Download ESC-50 dataset | ~5–10 menit |
   | Download CLAP model (~499MB) | ~5–10 menit |
   | Ekstraksi embedding (2000 file) | ~15–30 menit |
   | Prototype building & inference | ~2–5 menit |

---

## 📊 Hasil & Evaluasi

### Ringkasan Komponen

| Komponen | Detail |
|----------|--------|
| **Model** | LAION-CLAP (Proto-LC) |
| **Text Encoder** | RoBERTa-based, output 512-dim |
| **Audio Encoder** | HTSAT + Feature Fusion, output 512-dim |
| **Joint Space** | Teks & audio di ruang yang sama |
| **Similarity Metric** | Cosine similarity |
| **Training** | ❌ Tidak ada — fully unsupervised |
| **Prompt terbaik** | `'This is a sound of {class}'` |
| **Akurasi Paper** | **96%** pada ESC-50 (Proto-LC) |

### Visualisasi Output

- **t-SNE/PCA Plot**: Visualisasi clustering embedding audio per kelas
- **Similarity Matrix 50×50**: Heatmap cosine similarity antar prototype
- **Inference Bar Chart**: Confidence score prediksi per audio

---

## 📁 Struktur Direktori (di Google Drive/Colab)

```
/content/proto_sound/
├── audio_text_proto/          # Repo paper (di-clone otomatis)
│   ├── prototypical.py        # Implementasi prototype building
│   ├── demo.py                # Demo inference
│   └── ...
└── data/
    ├── input/
    │   └── ESC-50/
    │       ├── audio/         # 2000 file .wav
    │       └── meta/
    │           └── esc50.csv  # Metadata (filename, fold, category)
    ├── processed/
    │   ├── audio_embeddings/  # Embedding audio 512-dim (numpy)
    │   └── text_embeddings/   # Embedding teks 512-dim (numpy)
    └── demo/                  # Output visualisasi & demo
```

---

## 📚 Referensi

1. **Paper Utama:**
   Kushwaha, S. S., et al. *"A Multimodal Prototypical Approach for Unsupervised Sound Classification."* INTERSPEECH 2023.
   🔗 https://github.com/sakshamsingh1/audio_text_proto

2. **Dataset ESC-50:**
   Piczak, K. J. *"ESC: Dataset for Environmental Sound Classification."* ACM Multimedia 2015.
   🔗 https://github.com/karoldvl/ESC-50

3. **LAION-CLAP:**
   Wu, Y., et al. *"Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation."* ICASSP 2023.
   🔗 https://github.com/LAION-AI/CLAP

4. **HTSAT:**
   Chen, K., et al. *"HTS-AT: A Hierarchical Token-Semantic Audio Transformer for Sound Classification and Detection."* ICASSP 2022.

---

## 📝 Lisensi

Proyek ini dibuat untuk keperluan akademik — Tugas Proyek Deep Learning, Semester Genap 2024/2025.

---
