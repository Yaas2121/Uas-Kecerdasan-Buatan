# Uas-Kecerdasan-Buatan
# UAS Kecerdasan Buatan
## Prediksi Pembatalan Reservasi Hotel Menggunakan Algoritma Decision Tree dan K-Nearest Neighbor (KNN)

Repositori ini berisi laporan dan implementasi kode untuk Ujian Akhir Semester (UAS) mata kuliah **Kecerdasan Buatan**, dengan topik prediksi pembatalan reservasi hotel (*hotel booking cancellation*) menggunakan dua algoritma klasifikasi: **Decision Tree** dan **K-Nearest Neighbor (KNN)**.

**Disusun oleh:**
NAMA (NIM) — 

---

## 📁 Struktur Repository

```
UAS-KecerdasanBuatan/
├── README.md                 # Dokumentasi ini
├── Laporan_uas.md             # Laporan lengkap UAS (format markdown)
├── uas_model.ipynb            # Notebook analisis dan pemodelan
├── data/
│   ├── dataset/
│   │   └── hotel_bookings.csv # Dataset mentah (Hotel Booking Demand)
│   └── Jurnal/                # Kumpulan jurnal referensi (PDF)
└── images/                    # Grafik dan visualisasi hasil analisis
    ├── kode_accuracy.png
    ├── perbandingan_accuracy.png
    ├── tabel_perbandingan_model.png
    ├── visualisasi_decision_tree.png
    ├── confusion_matrix_dt.png
    ├── confusion_matrix_knn.png
    └── classification_report.png
```

---

## 📌 Ringkasan Proyek

Industri perhotelan sering menghadapi kerugian akibat tingginya angka pembatalan reservasi yang sulit diprediksi. Proyek ini bertujuan membangun model klasifikasi yang dapat memprediksi apakah suatu reservasi hotel akan dibatalkan (`is_canceled = 1`) atau tidak (`is_canceled = 0`), menggunakan dataset **Hotel Booking Demand** dari Kaggle (119.390 baris, 32 kolom).

Dua algoritma yang digunakan dan dibandingkan performanya:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Decision Tree | 0.8405 | 0.8250 | 0.7227 | 0.7704 |
| KNN | 0.8352 | 0.7900 | 0.7561 | 0.7727 |

Detail lengkap analisis, metodologi, dan pembahasan hasil dapat dilihat pada [`Laporan_uas.md`](./Laporan_uas.md).

---

## 🧭 Langkah Pengerjaan

Berikut adalah tahapan yang dilakukan dalam menyelesaikan proyek ini, sesuai alur *data science lifecycle*:

### 1. Business Understanding
Mengidentifikasi permasalahan pembatalan reservasi hotel sebagai masalah bisnis nyata, melakukan kajian literatur terhadap penelitian-penelitian terdahulu, serta menetapkan tujuan proyek yaitu membangun dan membandingkan dua model klasifikasi.

### 2. Data Understanding
Mengunduh dataset **Hotel Booking Demand** dari Kaggle, kemudian mempelajari struktur data: jumlah baris/kolom, tipe data setiap fitur, serta proporsi kelas target `is_canceled`.

### 3. Exploratory Data Analysis (EDA)
Melakukan visualisasi distribusi data (histogram, bar chart), analisis korelasi antar fitur menggunakan heatmap, pengecekan ketidakseimbangan kelas, serta menggali insight awal dari pola-pola pada data (misalnya hubungan `lead_time` dan `deposit_type` terhadap pembatalan).

### 4. Data Preparation
- Membersihkan data dari *missing value* (terutama pada kolom `company` dan `agent`) dan data duplikat.
- Melakukan encoding pada fitur kategorik menggunakan *label encoding*.
- Melakukan normalisasi/standardisasi pada fitur numerik untuk mendukung algoritma KNN.
- Membagi dataset menjadi data latih dan data uji dengan proporsi 80:20.

### 5. Modeling
Melatih dua model klasifikasi menggunakan pustaka `scikit-learn`:
- **Decision Tree Classifier**
- **K-Nearest Neighbor Classifier**

Kode implementasi lengkap dapat dilihat pada notebook [`uas_model.ipynb`](./uas_model.ipynb).

### 6. Evaluation
Mengevaluasi performa kedua model menggunakan confusion matrix serta metrik **accuracy, precision, recall,** dan **F1-score**, kemudian membandingkan kelebihan dan kekurangan masing-masing model dari sudut pandang bisnis.

### 7. Kesimpulan dan Rekomendasi
Menyimpulkan bahwa Decision Tree unggul dari sisi akurasi dan interpretabilitas, sementara KNN unggul dari sisi recall dan F1-score. Rekomendasi pengembangan lebih lanjut mencakup penggunaan algoritma ensemble (Random Forest/XGBoost), hyperparameter tuning, dan feature selection.

---

## 🛠️ Tools dan Library

- **Python 3**
- `pandas`, `numpy` — manipulasi dan pengolahan data
- `matplotlib`, `seaborn` — visualisasi data
- `scikit-learn` — pemodelan dan evaluasi (`DecisionTreeClassifier`, `KNeighborsClassifier`, `train_test_split`, `classification_report`, `confusion_matrix`)

## ▶️ Cara Menjalankan

1. Clone repository ini:
   ```bash
   git clone https://github.com/<username>/UAS-KecerdasanBuatan.git
   cd UAS-KecerdasanBuatan
   ```
2. Pastikan dataset `hotel_bookings.csv` tersedia di folder `data/dataset/`.
3. Install dependensi yang dibutuhkan:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
4. Jalankan notebook:
   ```bash
   jupyter notebook uas_model.ipynb
   ```

---

## 📚 Referensi

1. Baroah, H. M. L., & Hakim, L. (2024). Feature selection based on artificial bee colony and gradient boosting decision tree for hotel reservation cancellation prediction using random forest. *MATICS: Jurnal Ilmu Komputer dan Teknologi Informasi*, 16(2). https://doi.org/10.18860/mat.v16i2.28862
2. Herrera, A., Arroyo, Á., Jiménez, A., & Herrero, Á. (2024). Forecasting hotel cancellations through machine learning. *Expert Systems*, 41(9), 1–19. https://doi.org/10.1111/exsy.13608
3. Putra, M. S. T., & Azhar, Y. (2021). Perbandingan model Logistic Regression dan Artificial Neural Network pada prediksi pembatalan hotel. *JISKA*, 6(1), 29–37. https://doi.org/10.14421/jiska.2021.61-04
4. Roihan, A., Sunarya, P. A., & Rafika, A. S. (2020). Pemanfaatan machine learning dalam berbagai bidang: Review paper. *IJCIT*, 5(1), 75–82. https://doi.org/10.31294/ijcit.v5i1.7951
5. Saputro, P. H., & Nanang, H. (2021). Exploratory data analysis & booking cancelation prediction on hotel booking demands datasets. *Journal of Applied Data Sciences*, 2(1), 40–56. https://doi.org/10.47738/jads.v2i1.20

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan akademik (UAS Kecerdasan Buatan) di Institut Teknologi Garut.
