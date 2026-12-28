# 🎓 Student Score Predictor

### Prediksi Nilai Ujian Mahasiswa dengan XGBoost & Feedforward Neural Network + Explainable AI (SHAP)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](LINK_LIVE_DEMO_DI_SINI)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Data](https://img.shields.io/badge/data-tabular%20630k%20rows-informational)

**Final Exam (UAP) Machine Learning** — Laboratorium Informatika, Universitas Muhammadiyah Malang
Tema: **Education** · Tipe data: **Tabular** · Deployment: **Streamlit**

---

## 📋 Daftar Isi
1. [Deskripsi Proyek](#-deskripsi-proyek)
2. [Dataset](#-dataset)
3. [Preprocessing](#-preprocessing)
4. [Deskripsi Model](#-deskripsi-model)
5. [Hasil & Analisis](#-hasil--analisis)
6. [Explainable AI (SHAP)](#-explainable-ai-shap)
7. [Fitur Aplikasi Web](#-fitur-aplikasi-web)
8. [Instalasi](#-instalasi)
9. [Cara Menggunakan](#-cara-menggunakan)
10. [Struktur Proyek](#-struktur-proyek)
11. [Live Demo](#-live-demo)
12. [Keterbatasan](#-keterbatasan)
13. [Referensi](#-referensi)

---

## 🎯 Deskripsi Proyek

**Latar belakang.** Prestasi akademik dipengaruhi banyak faktor: waktu belajar, kehadiran, kualitas tidur, metode belajar, hingga fasilitas.
Memahami faktor mana yang paling berpengaruh membantu mahasiswa dan institusi menentukan intervensi yang tepat.

**Tujuan.**
1. Membangun model yang memprediksi `exam_score` (0–100) dari 11 fitur kebiasaan belajar dan lingkungan belajar.
2. Membandingkan dua model pada data tabular: **XGBoost** (tuned) dan **Feedforward Neural Network** (Keras), dengan regresi linear sebagai baseline.
3. Menjelaskan prediksi dengan **SHAP** agar hasil model bisa dipahami, bukan sekadar angka.
4. Mendeploy hasilnya sebagai aplikasi web interaktif (Streamlit).

---

## 📊 Dataset

| | |
|---|---|
| **Sumber** | Kaggle — *Playground Series S6E1: Predicting Student Test Scores* — https://www.kaggle.com/competitions/playground-series-s6e1 |
| **Jenis** | Tabular (numerik + kategorikal), data sintetis |
| **Ukuran** | **630.000 baris × 13 kolom** (`id` + 11 fitur + target) — memenuhi syarat min. 50.000 baris & 12 kolom |
| **Target** | `exam_score` (regresi, rentang 19.6–100) |
| **Kualitas** | 0 nilai kosong, 0 baris duplikat |
| **Augmentasi** | Tidak dipakai (data sudah melebihi syarat) |

| Fitur | Tipe | Keterangan |
|---|---|---|
| `age` | numerik | usia (17–24) |
| `study_hours` | numerik | jam belajar per hari |
| `class_attendance` | numerik | persentase kehadiran kelas |
| `sleep_hours` | numerik | jam tidur per hari |
| `sleep_quality` | ordinal | poor < average < good |
| `facility_rating` | ordinal | low < medium < high |
| `exam_difficulty` | ordinal | easy < moderate < hard |
| `internet_access` | biner | no / yes |
| `gender` | nominal | female / male / other |
| `course` | nominal | b.tech, b.sc, b.com, bca, bba, ba, diploma |
| `study_method` | nominal | coaching, self-study, mixed, group study, online videos |

> Hanya `train.csv` yang memiliki label. `test.csv` dan `sample_submission.csv` dari Kaggle tidak berlabel, sehingga evaluasi
> dilakukan dengan membagi `train.csv` (lihat bawah). Dataset **tidak disertakan** di repo (46 MB); unduh dari Kaggle dan
> letakkan di `data/train.csv`.

**Pembagian data** (seed 42): **453.600 latih · 50.400 validasi · 126.000 uji** (uji = 20%, tidak disentuh saat training/tuning).

**Hasil EDA singkat**

| Distribusi target | Korelasi numerik |
|---|---|
| ![](assets/eda_target_dist.png) | ![](assets/eda_correlation.png) |

Korelasi `study_hours` dengan skor paling kuat (≈0,76), diikuti `class_attendance` (≈0,36) dan `sleep_hours` (≈0,17).

---

## 🧹 Preprocessing

Dibangun dengan `ColumnTransformer` (`src/common.py`) dan **di-fit hanya pada data latih** agar tidak terjadi data leakage:

- Numerik (`age`, `study_hours`, `class_attendance`, `sleep_hours`) → `StandardScaler`
- Ordinal (`sleep_quality`, `facility_rating`, `exam_difficulty`, `internet_access`) → `OrdinalEncoder` dengan urutan eksplisit
- Nominal (`gender`, `course`, `study_method`) → `OneHotEncoder`
- Hasil: 23 fitur numerik siap pakai untuk kedua model.

Untuk metrik klasifikasi (Accuracy & F1), skor diubah menjadi 5 kategori nilai: **E** (≤40), **D** (40–55), **C** (55–70), **B** (70–85), **A** (>85) — distribusinya relatif seimbang (13% / 23% / 28% / 23% / 13%).

---

## 🏗️ Deskripsi Model

### 1️⃣ XGBoost Regressor (tuned)
- **Tuning**: random search 30 kombinasi (`max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_lambda`) pada subsampel 150.000 baris, dinilai dengan RMSE di data validasi dan early stopping.
- **Terpilih**: `max_depth=5`, `min_child_weight=3`, `subsample=1.0`, `colsample_bytree=0.6`, `reg_lambda=10`.
- **Training final**: seluruh data latih, `learning_rate=0.06`, early stopping → **1.487 pohon**.
- Catatan: RMSE validasi masih turun pelan di akhir training (batas 1.500 pohon), jadi ada sedikit ruang perbaikan.

### 2️⃣ Feedforward Neural Network (Keras / TensorFlow)
```
Input (23) → Dense(256) → BatchNorm → ReLU → Dropout(0.2)
           → Dense(128) → BatchNorm → ReLU → Dropout(0.2)
           → Dense(64)  → ReLU → Dense(1)
```
- 48.897 parameter · Adam (lr 1e-3) + `ReduceLROnPlateau` · loss MSE · target diskalakan ke 0–1
- Early stopping (patience 5) → berhenti di epoch ke-21, batch 1.024

### 3️⃣ Pembanding
- **Linear Regression (Ridge)** sebagai baseline.
- **Ensemble** = `w·XGBoost + (1−w)·FNN`, bobot `w` dipilih di **data validasi** (hasil: w = 0,95).

---

## 📈 Hasil & Analisis

Evaluasi pada **126.000 data uji**:

| Model | RMSE ↓ | MAE ↓ | R² ↑ | Accuracy (5 kategori) ↑ | F1-macro ↑ |
|---|---|---|---|---|---|
| Linear Regression (baseline) | 8,882 | 7,082 | 0,7782 | 0,5776 | 0,5847 |
| **XGBoost (tuned)** | **8,742** | **6,968** | **0,7851** | **0,5835** | **0,5921** |
| Feedforward NN (Keras) | 8,915 | 7,142 | 0,7765 | 0,5741 | 0,5752 |
| Ensemble (XGB 0,95 + FNN 0,05) | 8,743 | 6,970 | 0,7851 | 0,5833 | 0,5917 |

![Perbandingan model](assets/model_comparison.png)

![Confusion matrix](assets/confusion_matrices.png)

![Aktual vs prediksi](assets/actual_vs_predicted.png)

![Riwayat training FNN](assets/fnn_training_history.png)

### Analisis
1. **XGBoost adalah model terbaik** di semua metrik, tetapi selisihnya kecil: RMSE hanya 0,14 poin lebih baik daripada regresi linear.
   Artinya hubungan fitur → skor pada dataset ini sebagian besar hampir linear, dan sisa galat (±7 poin MAE) kemungkinan besar noise acak
   yang tidak dapat dijelaskan model apa pun — wajar untuk data sintetis.
2. **FNN sedikit lebih buruk daripada XGBoost dan baseline linear.** Pada data tabular dengan sedikit fitur dan sinyal yang hampir linear,
   jaringan saraf tidak punya keunggulan; model pohon lebih efisien (prediksi 126 ribu baris: ±1,1 dtk XGBoost vs ±0,2 dtk FNN, tetapi XGBoost lebih akurat).
3. **Ensemble tidak memberi peningkatan berarti.** Bobot optimal di validasi condong ke XGBoost (0,95) karena FNN tidak menambah informasi baru.
   Ini hasil nyata percobaan, bukan kesalahan implementasi.
4. **Accuracy 5 kategori ≈ 58%** terlihat rendah, tetapi sekitar **96% kesalahan jatuh ke kategori yang bersebelahan** (mis. B diprediksi C),
   karena galat ±7 poin sering melewati batas kategori. F1 per kategori (XGBoost): E 0,62 · D 0,58 · C 0,56 · B 0,57 · A 0,62 —
   kategori ekstrem sedikit lebih mudah dikenali daripada kategori tengah.
5. **Upaya peningkatan akurasi** yang dilakukan: hyperparameter tuning (random search 30 kombinasi) dan ensemble. Peningkatan terbatas;
   yang belum dieksplorasi: feature engineering (interaksi antar-fitur) dan tuning FNN.

---

## 🧠 Explainable AI (SHAP)

SHAP (TreeSHAP) dihitung dari model XGBoost. Pada aplikasi, tiap prediksi disertai grafik kontribusi per fitur.

| Ringkasan SHAP | Pentingnya fitur |
|---|---|
| ![](assets/shap_summary.png) | ![](assets/shap_importance.png) |

Rata-rata |SHAP| (poin skor): `study_hours` 11,9 · `class_attendance` 4,7 · `sleep_quality` 3,0 · `study_method` 2,9 ·
`facility_rating` 2,4 · `sleep_hours` 2,0 · fitur lain < 0,2 (usia, gender, program studi, kesulitan ujian, akses internet).
Ini hubungan yang dipelajari model dari data, **bukan bukti sebab-akibat**.

---

## ✨ Fitur Aplikasi Web

- 🎯 **Prediksi interaktif**: slider & dropdown, 3 profil contoh, pilihan model (XGBoost / FNN / Ensemble), gauge skor + kategori nilai
- 🧠 **Penjelasan SHAP per prediksi**: faktor apa yang menaikkan / menurunkan skor
- 🔮 **Simulasi what-if**: ubah jam belajar, kehadiran, atau jam tidur dan lihat kurva prediksi
- 📂 **Prediksi batch**: unggah CSV, validasi otomatis, unduh hasil
- 📊 **Perbandingan model**: tabel metrik, grafik, confusion matrix, riwayat training
- 🔍 **Eksplorasi data & XAI global**
- 📱 Antarmuka responsif

---

## 🚀 Instalasi

Prasyarat: Python 3.10+ (diuji dengan 3.12).

```bash
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Model hasil training sudah ada di folder `models/`, sehingga aplikasi bisa langsung dijalankan.

## 💻 Cara Menggunakan

**Menjalankan aplikasi web**
```bash
streamlit run app.py
```
Buka http://localhost:8501.

**Melatih ulang model (opsional)**
```bash
pip install -r requirements-train.txt
# unduh train.csv dari Kaggle ke data/train.csv
python train.py --stage all
```
Atau per tahap: `prep` → `xgb_tune` → `xgb_final` → `fnn` → `eval`.
Hasil: `models/` (model, metrik) dan `assets/` (grafik). Semua tahap memakai seed 42.

**Deploy ke Streamlit Community Cloud**
1. Push repo ke GitHub (pastikan `models/`, `assets/`, `data/sample_test_split.csv` ikut ter-commit).
2. share.streamlit.io → *New app* → pilih repo, branch `main`, file `app.py`.
3. *Advanced settings* → pilih Python 3.12 → Deploy.
4. Tempel URL aplikasi ke badge dan bagian Live Demo di bawah.

---

## 📁 Struktur Proyek

```
.
├── app.py                     # Aplikasi Streamlit
├── train.py                   # Pipeline training & evaluasi (per tahap)
├── src/common.py              # Fitur, preprocessing, kategori nilai (dipakai app & train)
├── models/                    # xgb_model.json, fnn_model.keras, preprocessor.joblib, metrics.json, ...
├── assets/                    # Grafik EDA, evaluasi, SHAP
├── data/sample_test_split.csv # 5.000 baris contoh dari data uji (untuk demo)
├── .streamlit/config.toml
├── requirements.txt           # dependensi aplikasi
├── requirements-train.txt     # dependensi tambahan untuk training
└── README.md
```

---

## 🌐 Live Demo

**https://LINK_LIVE_DEMO_DI_SINI.streamlit.app**

---

## ⚠️ Keterbatasan

- Dataset **sintetis**: pola dan noise-nya buatan, jadi hasil tidak bisa digeneralisasi ke mahasiswa sungguhan.
- Prediksi adalah perkiraan (galat rata-rata ±7 poin); jangan dipakai untuk keputusan akademik nyata.
- Pentingnya fitur (SHAP) menggambarkan korelasi dalam data, bukan hubungan sebab-akibat.
- Tidak ada skor test Kaggle: label `test.csv` tidak tersedia, evaluasi memakai split dari `train.csv`.

## 📚 Referensi

- Kaggle Playground Series S6E1 — *Predicting Student Test Scores*. https://www.kaggle.com/competitions/playground-series-s6e1
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.
- Streamlit documentation — https://docs.streamlit.io/
- Modul Final Exam Machine Learning v2.2, Laboratorium Informatika UMM (2026).

## 👤 Kontributor

- **Muhammad Shaumi Rayyanullah** — Informatika, Universitas Muhammadiyah Malang
