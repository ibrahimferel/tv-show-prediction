# Car Price Prediction - KCVanguard ML Assignment

Proyek ini berisi solusi kompetisi machine learning untuk memprediksi harga mobil bekas berdasarkan spesifikasi kendaraan dan informasi listing.

## Ringkasan Kompetisi

- Nama kompetisi: KCVanguard Machine Learning Assignment
- Penyelenggara: Lab Komputasi Cerdas dan Visi (KCV)
- Periode: 28 Februari 2026 - 7 Maret 2026
- Task: Regresi (prediksi harga mobil bekas)
- Metrik evaluasi: RMSE (Root Mean Squared Error)

Semakin kecil nilai RMSE, semakin baik performa model.

$$
\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

## Dataset

File utama:

- `train.csv`: data latih (memiliki target `price`)
- `test.csv`: data uji (tanpa target)
- `sample_submission.csv`: contoh format submit

Kolom yang digunakan:

- `id`
- `manufacture_year`
- `brand`
- `model`
- `sub_model`
- `city`
- `state`
- `mileage`
- `exterior_color`
- `interior_color`
- `mpg_city`
- `mpg_hwy`
- `engine_description`
- `transmission_type`
- `drivetrain`
- `fuel_type`
- `features`
- `vehicle_history`
- `price` (target, hanya di train)

## Struktur Proyek

```text
car-price-kcv/
├── ml_kcv.ipynb
└── README.md
```

## Alur Notebook

Notebook utama: `ml_kcv.ipynb`

Pipeline yang diterapkan:

1. Import library
- `pandas`, `numpy`, `re`
- `scikit-learn`
- `xgboost`, `lightgbm`

2. Load data
- Data dibaca dari path:
	- `sample_data/train.csv`
	- `sample_data/test.csv`

3. Exploratory Data Analysis (EDA)
- Cek head data
- Cek jumlah nilai unik per kolom
- Cek missing values

4. Feature engineering
- Fitur baru yang dibuat:
	- `age` = 2026 - `manufacture_year`
	- `num_features` dari jumlah item pada kolom `features`
	- `premium_features` berdasarkan daftar fitur premium tertentu
	- `num_accidents` dari parsing `vehicle_history`
	- `num_owners` dari parsing `vehicle_history`
	- `is_clean_title` (flag)
	- `is_personal_use` (flag)
	- `mpg_avg` dari rata-rata `mpg_city` dan `mpg_hwy`
	- `is_electric` (flag dari `fuel_type`)

5. Transformasi target
- Target menggunakan log transform:
	- `y = log1p(price)`

6. Encoding fitur kategorikal
- Target encoding dengan smoothing untuk:
	- `brand`, `drivetrain`, `fuel_type`, `state`, `transmission_type`

7. Pemrosesan teks kolom model
- Cleaning teks pada `model`
- TF-IDF (`ngram_range=(1,2)`, `max_features=500`, `min_df=3`)
- Reduksi dimensi dengan TruncatedSVD (`n_components=30`)
- Hasil vektor teks digabung ke fitur numerik

8. Penanganan missing values
- Imputasi median untuk fitur numerik terpilih

9. Seleksi model + evaluasi CV
- Validasi: 5-Fold CV (`random_state=42`, `shuffle=True`)
- Hyperparameter tuning `LightGBM` dengan `RandomizedSearchCV`
- Benchmark model lain:
	- Ridge
	- RandomForestRegressor
	- ExtraTreesRegressor
	- HistGradientBoostingRegressor
	- XGBoost (jika tersedia)
	- LightGBM (hasil tuning)
- Memilih satu model terbaik berdasarkan rata-rata RMSE CV (skala log)

10. Prediksi akhir dan submission
- Prediksi test diubah kembali ke skala asli dengan `expm1`
- Nilai negatif dipotong menjadi 0
- File submission dibuat dengan format kolom:
	- `id`
	- `price`

## Dependensi

Minimal library yang digunakan notebook:

- `pandas`
- `numpy`
- `scikit-learn`
- `xgboost`
- `lightgbm`
- `catboost` (opsional, terdapat eksperimen yang dikomentari)

Contoh instalasi:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost
```

## Cara Menjalankan

1. Siapkan environment Python.
2. Install dependensi.
3. Letakkan data sesuai path yang dipakai notebook:
	 - `sample_data/train.csv`
	 - `sample_data/test.csv`
4. Jalankan notebook `ml_kcv.ipynb` dari awal hingga akhir.
5. Ambil file submission yang dihasilkan (contoh: `submission_best_single_model_1000.csv` atau `submission12345.csv`).

## Catatan Implementasi

- Notebook berfokus pada pendekatan single best model (bukan ensemble final).
- Beberapa blok eksperimen (CatBoost dan ensemble) disimpan dalam kondisi komentar sebagai referensi pengembangan.
- Semua evaluasi internal menggunakan CV pada target skala log.

## Pengembangan Lanjutan (Opsional)

- Menambahkan validasi leakage untuk proses target encoding.
- Menambahkan feature importance dan error analysis per segmen kendaraan.
- Mencoba stack/ensemble terkontrol setelah baseline single model stabil.

## Penulis

- Nama: Ibrahim Ferel
- NRP: 5025241049