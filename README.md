# V3 Final — Python modular

Struktur berdasarkan fungsi, bukan nomor cell.

- `src/data.py`: dataset, cleaning, EDA, split.
- `src/modeling/`: definisi classifier, baseline, training, nested CV.
- `src/evaluation.py`: threshold, metrik, test, ablation, feature stability, efisiensi.
- `src/reporting/`: ringkasan, bootstrap, grafik.
- `src/export.py`: ekspor raw dan laporan.
- `config.py`: konfigurasi eksperimen.

# V3 Final lokal
Python 3.11 atau 3.12 (64-bit). Jalankan dari folder ini. Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Dataset otomatis dari KaggleHub. Alternatif: `python main.py --csv "C:/data/creditcard.csv"` (gunakan interpreter venv). Output raw dan report dipisah per run. `--fixed-only` melewati pencarian bertahap, tetapi tetap menjalankan outer CV dan inner OOF threshold. `--report-only PATH` membaca folder raw lengkap, tidak melatih model. ZIP lama dapat diekstrak manual untuk mode report-only. Tidak memerlukan ZIP untuk run penuh. Konfigurasi di config.py; default 2 worker. Gunakan terminal 64-bit dan ruang disk memadai untuk cache dan prediksi. Hasil waktu inferensi lokal tidak sama dengan Colab. Dataset harus cocok dengan jumlah historis. Model diserialisasi menggunakan modul importable; untuk load model gunakan direktori proyek pada Python path. Jangan load joblib tak tepercaya. Hasil internal/eksploratif, bukan validasi eksternal. Tidak mengulang semua eksperimen historis V2–V3.2.



Model baru menggunakan path `src.modeling.classifier` dan `src.modeling.models`. Model joblib lama tetap membutuhkan modul asalnya; jangan memindahkan atau memuatnya dengan asumsi kompatibel. Mode report-only tidak memuat joblib. Paket `src` dan konfigurasi disalin ke arsip raw agar model baru dapat dimuat dengan menambahkan folder raw ke Python path.

## Pengujian revisi struktur
- Kompilasi sintaks, import, CLI, dan kontrol numerik M20: lulus.
- Nested tuning pada data sintetis dengan 2 outer/2 inner folds dan subset baseline: lulus.
- Report-only dari CSV/JSON hasil eksperimen ULB asli: lulus.
- Full training ULB dan Windows belum diuji ulang. Tidak ada perubahan yang disengaja pada hyperparameter atau prosedur eksperimen.
