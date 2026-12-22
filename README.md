# Deteksi Penipuan Kartu Kredit pada Data Tidak Seimbang Menggunakan DT-FS-QGNB (M20)

Final Project Mata Kuliah **Machine Learning** — Program Studi Informatika, Universitas Pembangunan Nasional "Veteran" Jawa Timur.

Proyek ini mengimplementasikan dan mengevaluasi metode **DT-FS-QGNB** (*Decision Tree-guided Feature Selection with Regularized Quantile Gaussian Naive Bayes*, kode model `M20`) untuk mendeteksi transaksi penipuan kartu kredit pada dataset dengan ketidakseimbangan kelas ekstrem tanpa melakukan oversampling/undersampling (`SMOTE` maupun `class_weight`), serta membandingkannya terhadap beberapa baseline dan benchmark `XGBoost`.

> **Artikel Ilmiah:** *Optimasi Gaussian Naive Bayes Menggunakan Seleksi Fitur Decision Tree dan Transformasi Kuantil untuk Deteksi Penipuan Kartu Kredit pada Data Tidak Seimbang* (disubmit ke **JISKA — Jurnal Informatika Sunan Kalijaga**).  
> Dokumen artikel tersedia di [`docs/jurnal/Jurnal Machine Learning Kelompok 5.pdf`](docs/jurnal/Jurnal%20Machine%20Learning%20Kelompok%205.pdf).

---

## Daftar Isi

- [Tim Penyusun (Kelompok 5)](#tim-penyusun-kelompok-5)
- [Ringkasan Metode & Pipeline](#ringkasan-metode--pipeline)
- [Dataset & Rekayasa Fitur](#dataset--rekayasa-fitur)
- [Ringkasan Hasil Eksperimen](#ringkasan-hasil-eksperimen)
- [Struktur Proyek](#struktur-proyek)
- [Instalasi & Cara Menjalankan](#instalasi--cara-menjalankan)
- [Konfigurasi Eksperimen](#konfigurasi-eksperimen)
- [Catatan Teknis & Batasan](#catatan-teknis--batasan)

---

## Tim Penyusun (Kelompok 5)

| No | Nama | NPM | Peran Utama |
| :-: | :--- | :--- | :--- |
| 1 | Muhammad Naufal Dzaki Adani | `23081010130` | Arsitektur program, preprocessing, feature engineering, implementasi `DT-FS-QGNB`, baseline classifier, modularisasi & integrasi |
| 2 | Vernando Hian Firmansyah | `23081010296` | Pelatihan model, nested CV, multi-objective threshold optimization, metrik evaluasi, paired bootstrap, ablation study & efisiensi |
| 3 | Akhmad Azrul Arsyadhany | `23081010281` | Konfigurasi dependensi, utilitas pendukung, dokumentasi, pengumpulan referensi, penyusunan artikel (pendahuluan–metodologi) & sitasi |
| 4 | Arjun Permono | `23081010240` | Visualisasi hasil, modul ekspor & pelaporan, penyusunan abstrak, hasil & pembahasan, tabel/grafik serta finalisasi artikel |

**Dosen Pembimbing / Penulis Korespondensi:** Intan Yuniar Purbasari (`intanyuniar.if@upnjatim.ac.id`)

---

## Ringkasan Metode & Pipeline

### Arsitektur DT-FS-QGNB (`M20`)

1. **Imputasi Median** pada fitur numerik (di-fit hanya pada data latih).
2. **Seleksi Fitur Berbasis Decision Tree**: pohon dengan `criterion="entropy"`, `max_depth=6`, `min_samples_leaf=20`, tanpa `class_weight`, memilih maksimal `k = 4` fitur dengan *feature importance* positif (`V17`, `V14`, `V10`, `V4` pada final fit holdout — mereduksi dimensi masukan classifier sebesar **88,24%** dari 34 menjadi 4 fitur).
3. **Transformasi Kuantil**: `QuantileTransformer` ke distribusi marginal normal (`500` kuantil, `subsample=50000`).
4. **Regularized Gaussian Naive Bayes**: GNB dengan `var_smoothing = 3.0`, menggunakan skor log dan normalisasi *log-sum-exp* untuk stabilitas numerik.
5. **Multi-Objective Threshold Optimization**: pemilihan ambang keputusan $s(x) \ge t$ secara independen pada data validasi / *inner out-of-fold* (OOF) untuk 5 skenario (`cost`, `f1`, `f2`, `precision80`, `recall80`).

### Model Pembanding

| Model | Konfigurasi Utama | Peran |
| :--- | :--- | :--- |
| `DT_S1` | 34 fitur, entropy, `max_depth=6`, `min_samples_leaf=50`, `min_samples_split=50` | Baseline Decision Tree |
| `DT_S2` | `DT_S1` dengan `class_weight="balanced"` | Pembanding imbalance |
| `GNB_S1` | 34 fitur terstandardisasi (`StandardScaler`), `var_smoothing=1.0` | Baseline GNB |
| `QGNB_S1` | 34 fitur, `QuantileTransformer` normal, `var_smoothing=1.0` | Kontrol transformasi |
| `M8_QGNB_FS` | Kuantil $\rightarrow$ ANOVA top 10, `var_smoothing=5.0` | Kontrol seleksi fitur |
| `M15_ANOVA` / `M16_MI` | Kuantil $\rightarrow$ ANOVA top 10 (`7.5`) / MI top 12 (`5.0`) | Evaluasi protokol holdout |
| `M17_DT_FS` | DT top 5 $\rightarrow$ kuantil, `var_smoothing=10.0` | Model sebelum optimasi |
| `M20` / `M20_TUNED` | DT top 4 $\rightarrow$ kuantil, `var_smoothing=3.0` (fixed / inner-tuned) | **Metode usulan** |
| `XGB_S2` | 400 pohon, `max_depth=5`, `learning_rate=0.1`, `scale_pos_weight` per fitting | Benchmark utama |

---

## Dataset & Rekayasa Fitur

- **Sumber Dataset:** ULB Credit Card Fraud Detection (`mlg-ulb/creditcardfraud` via KaggleHub).
- **Deduplikasi:** Dari `284.807` transaksi awal (`492` fraud), dibuang `1.081` baris duplikat sehingga tersisa **`283.726` transaksi** (`283.253` normal dan **`473` fraud / `0,1667%`**, rasio `598,84:1`).
- **Rekayasa Fitur (34 kandidat fitur):** 29 fitur asli (`V1`–`V28` hasil PCA dan `Amount`) ditambah 5 fitur turunan deterministik:
  - `amount_log` = $\log(1 + \max(\text{Amount}, 0))$
  - `hour_of_day` = $\lfloor \text{Time} / 3600 \rfloor \bmod 24$
  - `hour_sin` dan `hour_cos` (representasi siklik jam relatif)
  - `pca_norm` = $\sqrt{\sum_{j=1}^{28} V_j^2}$
- **Protokol Validasi:**
  - **Validasi Internal Utama:** Outer `5-fold` Stratified CV + Inner `3-fold` Stratified CV untuk pemilihan threshold OOF (dan pencarian bertahap hyperparameter pada `M20_TUNED`).
  - **Evaluasi Pendukung (Holdout Eksploratif):** Split terstratifikasi 70:15:15 (`198.601` train / `42.566` validation / `42.559` test; fraud `331 / 71 / 71`), ditambah paired bootstrap `1.000` iterasi dan controlled ablation study (`γ` feature weighting & `β` variance shrinkage).

---

## Ringkasan Hasil Eksperimen

Ringkasan performa rata-rata pada **Outer 5-Fold Cross-Validation** (dari artikel jurnal) serta efisiensi batch pada `42.559` transaksi holdout:

| Model | AP (F1-opt) | F1 ± SD (F1-opt) | Recall (Cost-opt) | Biaya / 1.000 (Cost-opt) | Inferensi Batch (detik) | Ukuran Model (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GNB_S1` | `0,1286` | `25,66% ± 2,24%` | `57,92%` | `11,8847` | `0,0507` | `3,260` |
| `QGNB_S1` | `0,7010` | `79,18% ± 3,37%` | `80,33%` | `3,7571` | `0,5942` | `123,052` |
| `DT_S1` | `0,7536` | `79,01% ± 3,81%` | `82,44%` | `3,4364` | `0,0309` | `3,863` |
| `M8_QGNB_FS` | `0,7287` | `80,18% ± 3,41%` | `80,75%` | `3,7677` | `0,4481` | `122,893` |
| `M17_DT_FS` | `0,7297` | `80,09% ± 4,49%` | `80,12%` | `4,0039` | `0,0828` | `25,799` |
| **`M20` (DT-FS-QGNB)** | **`0,7358`** | **`80,02% ± 3,80%`** | **`82,65%`** | **`3,4153`** | **`0,0696`** | **`21,826`** |
| `M20_TUNED` | `0,7385` | `80,09% ± 3,46%` | `82,86%` | `3,4047` | — | — |
| `XGB_S2` | `0,8423` | `85,72% ± 3,11%` | `83,28%` | `3,1439` | `0,3144` | `228,042` |

**Temuan Utama:**
- Dibandingkan `GNB_S1` standar, `M20` meningkatkan Average Precision dari `0,1286` menjadi `0,7358`, menaikkan F1-score dari `25,66%` menjadi `80,02%`, dan menurunkan biaya simulasi (`FN:FP = 10:1`) sebesar **71,26%** (dari `11,8847` menjadi `3,4153` per 1.000 transaksi).
- `XGBoost` tetap unggul pada AP (`0,8423`) dan F1 (`85,72%`), tetapi `M20` menawarkan *throughput* inferensi batch **4,52× lebih cepat** (`0,0696` dtk vs `0,3144` dtk) dengan ukuran file model **90,43% lebih kecil** (`21,826 KB` vs `228,042 KB`) dan **88,24% lebih sedikit fitur masukan classifier**.
- Penambahan *feature weighting* (`γ`) dan *variance shrinkage* (`β`) tidak memberi peningkatan konsisten pada studi ablasi sehingga tidak diaktifkan pada konfigurasi final `M20`.

---

## Struktur Proyek

```text
FP_Machine-Learning/
├── main.py                              # Entrypoint CLI (training, evaluasi, ekspor, reporting)
├── config.py                            # Parameter global eksperimen (seed, folds, bootstrap, dll.)
├── requirements.txt                     # Daftar dependensi Python (scikit-learn 1.6.1, xgboost 3.4.1, dll.)
├── src/
│   ├── common.py                        # Utilitas bersama & logging/helper
│   ├── data.py                          # Unduh/muat dataset ULB, deduplikasi, EDA, feature engineering, split
│   ├── evaluation.py                    # Threshold optimization, evaluasi test, ablation, stabilitas fitur, efisiensi
│   ├── export.py                        # Ekspor artefak raw (.csv, .json, .joblib, .zip)
│   ├── modeling/
│   │   ├── classifier.py                # Implementasi kelas DT-FS-QGNB & komponen transformasi
│   │   ├── models.py                    # Definisi model baseline, benchmark & kontrol numerik
│   │   └── experiment.py                # Training holdout dan nested cross-validation (5x3)
│   └── reporting/
│       ├── statistics.py                # Audit prediksi outer & paired bootstrap CI 95%
│       ├── summary.py                   # Ringkasan tabel CSV & metadata laporan
│       └── visualization.py             # Generasi grafik PNG/PDF (main report & appendix)
├── docs/
│   ├── jurnal/
│   │   ├── Jurnal Machine Learning Kelompok 5.pdf   # Artikel ilmiah proyek (JISKA)
│   │   └── refrence/                                # 5 paper referensi utama ([1]–[5])
│   └── laporan-refleksi/                            # Laporan refleksi anggota kelompok
└── outputs/                             # Hasil run eksperimen & laporan (tabel, grafik, model, arsip raw)
```

---

## Instalasi & Cara Menjalankan

### Prasyarat
- **Python 3.11 atau 3.12 (64-bit)**
- Ruang disk dan RAM memadai untuk cache, prediksi nested CV, serta unduhan dataset (`kagglehub`).

### 1. Setup Virtual Environment (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Menjalankan Eksperimen Penuh

Secara default, dataset diunduh otomatis melalui `kagglehub` (`mlg-ulb/creditcardfraud`), lalu menjalankan training, nested CV (`5x3`), evaluasi test/ablation/efisiensi, ekspor raw, dan pembuatan laporan visual:

```powershell
.\.venv\Scripts\python.exe main.py
```

### 3. Opsi Baris Perintah (CLI)

| Perintah | Fungsi |
| :--- | :--- |
| `.\.venv\Scripts\python.exe main.py --csv "C:/data/creditcard.csv"` | Menggunakan file CSV lokal sebagai sumber dataset |
| `.\.venv\Scripts\python.exe main.py --output hasil_run` | Mengubah direktori induk penyimpanan hasil (default: `outputs`) |
| `.\.venv\Scripts\python.exe main.py --fixed-only` | Melewati pencarian hyperparameter bertahap inner CV (tetap menjalankan outer CV & OOF threshold) |
| `.\.venv\Scripts\python.exe main.py --report-only "outputs/run_YYYYMMDD_HHMMSS_ffffff"` | Menghasilkan ulang folder laporan (`*_report`) dari folder hasil *raw* yang sudah lengkap tanpa melatih ulang model |

> [!TIP]
> Arsip ZIP hasil lama dapat diekstrak terlebih dahulu secara manual untuk dijalankan kembali dengan mode `--report-only`. Tidak diperlukan file ZIP untuk menjalankan eksperimen penuh.

---

## Konfigurasi Eksperimen

Pengaturan default tersimpan di [`config.py`](config.py):

```python
SEED = 42
N_JOBS = 2
OUTER_FOLDS = 5
INNER_FOLDS = 3
BOOTSTRAP_N = 1000
COST_RATIOS = [1, 5, 10, 20, 50, 100]
RUN_STAGED_NESTED = True
```

---

## Catatan Teknis & Batasan

- **Serialisasi Model:** Model baru diserialisasi menggunakan jalur modul `src.modeling.classifier` dan `src.modeling.models`. Untuk memuat ulang file `.joblib`, pastikan direktori proyek (atau salinan `src/` dan `config.py` di dalam arsip *raw*) berada pada `PYTHONPATH`. Jangan memuat file `.joblib` dari sumber yang tidak tepercaya. Mode `--report-only` tidak memuat file `.joblib`.
- **Perbedaan Lingkungan Eksekusi:** Hasil waktu inferensi lokal (Windows) tidak identik dengan hasil benchmark pada lingkungan Google Colab di artikel jurnal.
- **Batasan Validasi:** Seluruh hasil berasal dari evaluasi internal/eksploratif pada satu dataset historis transaksi Eropa selama dua hari dengan komponen PCA anonim (`V1`–`V28`). Rasio biaya kesalahan `10:1` merupakan asumsi simulasi (bukan kerugian finansial aktual), dan skor model digunakan sebagai skor peringkat risiko (belum dikalibrasi sebagai probabilitas).
- **Status Pengujian Revisi Struktur:**
  - Kompilasi sintaks, import modul, CLI, dan kontrol numerik `M20`: **lulus**.
  - *Nested tuning* pada data sintetis (`2` outer / `2` inner folds, subset baseline): **lulus**.
  - Mode `--report-only` dari CSV/JSON hasil eksperimen ULB asli: **lulus**.
  - Full training ULB pada Windows lokal belum diuji ulang setelah modularisasi; tidak ada perubahan yang disengaja pada hyperparameter maupun prosedur eksperimen.
