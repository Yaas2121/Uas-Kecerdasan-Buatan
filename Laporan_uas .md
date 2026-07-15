# LAPORAN UAS KECERDASAN BUATAN
## Prediksi Pembatalan Reservasi Hotel Menggunakan Algoritma Decision Tree dan K-Nearest Neighbor (KNN)

---

## 1. Judul Proyek

**Judul:**
Prediksi Pembatalan Reservasi Hotel Menggunakan Algoritma Decision Tree dan K-Nearest Neighbor (KNN)

**Nama Kelompok (maksimal 2 orang):**
1. NAMA (NIM)

**Domain Proyek (Latar Belakang):**

Industri perhotelan merupakan sektor yang sangat bergantung pada perencanaan okupansi kamar secara akurat. Salah satu tantangan terbesar yang dihadapi pihak manajemen hotel adalah tingginya angka pembatalan reservasi (*booking cancellation*) yang terjadi setelah tamu melakukan pemesanan. Pembatalan yang tidak dapat diprediksi menimbulkan sejumlah dampak negatif, di antaranya:

- **Kerugian finansial**, karena kamar yang seharusnya terisi menjadi kosong mendadak tanpa waktu yang cukup untuk dijual kembali.
- **Ketidakefisienan operasional**, terutama dalam pengaturan jadwal housekeeping, staf, dan logistik.
- **Kesulitan perencanaan revenue management**, karena proyeksi pendapatan menjadi tidak akurat akibat selisih antara jumlah reservasi awal dan jumlah tamu yang benar-benar check-in.

Dengan memanfaatkan data historis reservasi, teknik *machine learning* dapat digunakan untuk mempelajari pola-pola yang berkaitan dengan kecenderungan pembatalan, sehingga pihak hotel dapat mengambil langkah antisipatif secara lebih terukur, misalnya:

- Menerapkan kebijakan *overbooking* terkendali pada tanggal-tanggal dengan risiko pembatalan tinggi.
- Menyesuaikan kebijakan deposit atau pembayaran di muka untuk segmen tamu berisiko tinggi membatalkan.
- Menjalankan strategi komunikasi atau konfirmasi ulang secara proaktif kepada tamu yang diprediksi berpotensi membatalkan reservasi.

Proyek ini menggunakan dataset **Hotel Booking Demand**, yang berisi data reservasi dari dua tipe hotel (*Resort Hotel* dan *City Hotel*), untuk membangun model klasifikasi yang mampu memprediksi status pembatalan reservasi (`is_canceled`) berdasarkan karakteristik pemesanan.

---

## 2. Business Understanding

### 2.1 Permasalahan Dunia Nyata dan Literatur Review

Pembatalan reservasi hotel merupakan permasalahan krusial yang berdampak langsung pada pendapatan dan perencanaan operasional hotel. Beberapa penelitian terdahulu telah membahas topik ini menggunakan berbagai pendekatan *machine learning*:

- Putra dan Azhar (2021) membandingkan model *Logistic Regression* dan *Artificial Neural Network* untuk memprediksi pembatalan hotel, dan menemukan bahwa performa kedua model cukup kompetitif tergantung karakteristik data yang digunakan.
- Saputro dan Nanang (2021) melakukan eksplorasi data (EDA) mendalam pada dataset *Hotel Booking Demand* yang sama, dan menunjukkan bahwa fitur seperti `lead_time` dan `deposit_type` memiliki pengaruh besar terhadap keputusan pembatalan.
- Herrera dkk. (2024) menegaskan bahwa pendekatan berbasis pohon keputusan cukup efektif untuk memprediksi pembatalan hotel karena kemampuannya menangkap pola non-linear pada data kategorik dan numerik campuran.
- Baroah dan Hakim (2024) menambahkan bahwa seleksi fitur yang tepat dapat meningkatkan performa algoritma berbasis pohon keputusan secara signifikan.

Berdasarkan kajian literatur tersebut, dapat disimpulkan bahwa pendekatan *machine learning*, khususnya algoritma berbasis pohon keputusan dan algoritma berbasis kemiripan data, telah terbukti relevan dan cukup akurat digunakan pada kasus prediksi pembatalan hotel.

### 2.2 Tujuan Proyek

Membangun dan membandingkan performa dua model klasifikasi, yaitu **Decision Tree** dan **K-Nearest Neighbor (KNN)**, untuk memprediksi apakah suatu reservasi hotel akan dibatalkan atau tidak, berdasarkan atribut-atribut reservasi yang tersedia pada dataset.

### 2.3 Siapa User / Pengguna Sistem

- **Manajemen dan staf revenue management hotel**, yang membutuhkan estimasi awal risiko pembatalan untuk menyusun strategi harga dan okupansi.
- **Staf front office dan reservasi**, yang dapat menggunakan hasil prediksi untuk memprioritaskan konfirmasi ulang kepada tamu berisiko tinggi membatalkan.
- **Tim IT/analis data hotel**, yang membutuhkan sistem pendukung keputusan (*decision support system*) berbasis data historis reservasi.

### 2.4 Solusi dan Manfaat Implementasi AI

Dengan model prediksi ini, pihak hotel dapat mengidentifikasi reservasi berisiko tinggi dibatalkan sejak dini, sehingga dapat menerapkan langkah mitigasi seperti:

- Konfirmasi ulang otomatis (*automated reconfirmation*) kepada tamu dengan skor risiko pembatalan tinggi.
- Penyesuaian kebijakan deposit, misalnya mewajibkan deposit non-refundable untuk segmen berisiko tinggi.
- Strategi *overbooking* terukur yang didasarkan pada probabilitas pembatalan historis, guna menjaga tingkat okupansi kamar tetap optimal tanpa merugikan tamu yang benar-benar datang.

---

## 3. Data Understanding

### 3.1 Sumber Data

Dataset diperoleh dari platform **Kaggle** — *Hotel Booking Demand Dataset*, yang berisi data reservasi historis dari dua hotel (Resort Hotel dan City Hotel) pada periode 2015–2017.

### 3.2 Deskripsi Fitur (Atribut)

| Fitur | Keterangan |
|---|---|
| `hotel` | Jenis hotel (Resort Hotel / City Hotel) |
| `is_canceled` | Target: status pembatalan (0 = tidak batal, 1 = batal) |
| `lead_time` | Jumlah hari antara tanggal pemesanan dan tanggal kedatangan |
| `arrival_date_year/month/week_number/day_of_month` | Informasi tanggal kedatangan tamu |
| `stays_in_weekend_nights`, `stays_in_week_nights` | Jumlah malam menginap pada akhir pekan dan hari kerja |
| `adults`, `children`, `babies` | Jumlah tamu dewasa, anak-anak, dan bayi |
| `meal` | Tipe paket makan yang dipesan |
| `country` | Negara asal tamu |
| `market_segment`, `distribution_channel` | Segmen pasar dan saluran distribusi pemesanan |
| `is_repeated_guest` | Status apakah tamu merupakan pelanggan berulang |
| `previous_cancellations`, `previous_bookings_not_canceled` | Riwayat pembatalan dan non-pembatalan sebelumnya |
| `reserved_room_type`, `assigned_room_type` | Tipe kamar yang dipesan dibandingkan dengan yang diberikan |
| `booking_changes` | Jumlah perubahan yang dilakukan pada pemesanan |
| `deposit_type` | Jenis deposit (No Deposit / Non Refund / Refundable) |
| `agent`, `company` | ID agen atau perusahaan yang melakukan pemesanan |
| `days_in_waiting_list` | Lama hari reservasi berada dalam daftar tunggu |
| `customer_type` | Tipe pelanggan (Transient, Contract, Group, dll.) |
| `adr` | *Average Daily Rate*, yaitu tarif rata-rata harian kamar |
| `required_car_parking_spaces` | Jumlah slot parkir yang diminta |
| `total_of_special_requests` | Jumlah permintaan khusus dari tamu |
| `reservation_status`, `reservation_status_date` | Status akhir reservasi dan tanggal status tersebut ditetapkan |

### 3.3 Ukuran dan Format Data

Dataset berformat `.csv` dengan **119.390 baris** dan **32 kolom**, yang terdiri dari:
- 16 kolom numerik bertipe integer,
- 12 kolom kategorik (teks),
- 4 kolom numerik desimal (*float*).

### 3.4 Tipe Data dan Target Klasifikasi

Target klasifikasi pada proyek ini adalah kolom `is_canceled`, yang bersifat **biner**:
- `0` = reservasi tidak dibatalkan
- `1` = reservasi dibatalkan

Distribusi kelas target menunjukkan proporsi sekitar **63% tidak dibatalkan** dan **37% dibatalkan**. Proporsi ini tergolong relatif seimbang, sehingga tidak diperlukan penanganan *imbalanced class* secara ekstrem seperti oversampling maupun undersampling.

---

## 4. Exploratory Data Analysis (EDA)

Tahapan EDA dilakukan untuk memahami karakteristik data secara menyeluruh sebelum masuk ke tahap pemodelan. Beberapa analisis yang dilakukan meliputi:

### 4.1 Visualisasi Distribusi Data

- **Histogram** digunakan pada fitur numerik seperti `lead_time` dan `adr` untuk melihat sebaran nilainya. Distribusi `lead_time` cenderung *right-skewed*, artinya sebagian besar reservasi dilakukan dengan jarak waktu yang relatif dekat dengan tanggal kedatangan, namun terdapat sejumlah reservasi dengan `lead_time` yang sangat panjang.
- **Bar chart** digunakan pada fitur kategorik seperti `hotel`, `deposit_type`, dan `customer_type` untuk melihat proporsi masing-masing kategori. Tipe `City Hotel` mendominasi jumlah reservasi dibandingkan `Resort Hotel`, dan mayoritas reservasi menggunakan `deposit_type` "No Deposit".

### 4.2 Analisis Korelasi Antar Fitur

Analisis korelasi dilakukan menggunakan *heatmap* korelasi pada fitur-fitur numerik untuk melihat kekuatan hubungan antar fitur terhadap target `is_canceled`. Hasil analisis menunjukkan bahwa:
- `previous_cancellations` memiliki keterkaitan cukup kuat dengan `is_canceled`, yang masuk akal karena tamu dengan riwayat pembatalan cenderung mengulangi pola yang sama.
- `deposit_type` juga menunjukkan keterkaitan yang kuat, terutama pada kategori "Non Refund" yang secara mengejutkan justru berasosiasi dengan tingkat pembatalan yang tinggi.

### 4.3 Deteksi Ketidakseimbangan Kelas

Proporsi target `is_canceled` berada pada rasio sekitar **63:37** antara kelas tidak dibatalkan dan dibatalkan. Rasio ini tergolong cukup seimbang sehingga tidak diperlukan teknik *resampling* khusus seperti SMOTE, meskipun tetap perlu diperhatikan pada tahap evaluasi model melalui metrik precision dan recall, bukan hanya akurasi.

### 4.4 Insight Awal dari Pola Data

Beberapa insight awal yang diperoleh dari eksplorasi data:
- Reservasi dengan `lead_time` yang panjang cenderung memiliki tingkat pembatalan lebih tinggi, kemungkinan karena rentang waktu yang lama memberi peluang lebih besar bagi tamu untuk mengubah rencana.
- Reservasi dengan `deposit_type` "Non Refund" cenderung memiliki tingkat pembatalan yang lebih tinggi dibandingkan tipe deposit lainnya.
- Reservasi dengan `required_car_parking_spaces` lebih dari 0 cenderung lebih jarang dibatalkan, yang mengindikasikan bahwa tamu yang sudah merencanakan kebutuhan parkir cenderung memiliki komitmen kedatangan yang lebih tinggi.

---

## 5. Data Preparation

Tahapan persiapan data dilakukan agar dataset siap digunakan pada proses pemodelan, meliputi:

### 5.1 Pembersihan Data

- Menangani *missing value* pada kolom `company`, yang sebagian besar barisnya kosong, serta kolom `agent`.
- Memeriksa dan menghapus data duplikat untuk menghindari bias pada proses pelatihan model.
- Memeriksa nilai-nilai yang tidak wajar (*outlier* atau anomali), misalnya nilai `adr` negatif atau jumlah tamu (`adults`) bernilai nol pada seluruh baris.

### 5.2 Encoding Data Kategorik

Fitur kategorik seperti `hotel`, `meal`, `market_segment`, `deposit_type`, dan `customer_type` diubah menjadi bentuk numerik menggunakan **label encoding**, agar dapat diproses oleh algoritma *machine learning* yang membutuhkan input numerik.

### 5.3 Normalisasi/Standardisasi Data Numerik

Proses normalisasi/standardisasi dilakukan terutama untuk mendukung algoritma **KNN**, yang sangat sensitif terhadap perbedaan skala antar fitur. Tanpa proses ini, fitur dengan rentang nilai besar seperti `adr` dapat mendominasi perhitungan jarak dibandingkan fitur dengan rentang nilai kecil seperti `lead_time`.

### 5.4 Split Data (Train-Test)

Dataset dibagi menjadi data latih (*train*) dan data uji (*test*) dengan proporsi **80:20**, menghasilkan:
- Data latih: sekitar 95.512 baris
- Data uji: **23.878 baris**

---

## 6. Modeling

### 6.1 Pemilihan Algoritma

Proyek ini menggunakan dua algoritma klasifikasi, yaitu **Decision Tree** dan **K-Nearest Neighbor (KNN)**.

### 6.2 Alasan Pemilihan 2 Algoritma

- **Decision Tree** dipilih karena kemampuannya menangani data campuran (numerik dan kategorik) dengan baik, tidak memerlukan asumsi distribusi data tertentu, serta hasilnya mudah diinterpretasikan secara visual melalui struktur pohon keputusan. Karakteristik ini sangat cocok untuk menjelaskan faktor-faktor penyebab pembatalan kepada pihak manajemen hotel yang bersifat non-teknis.
- **KNN** dipilih sebagai pembanding karena merepresentasikan pendekatan berbasis kemiripan data (*instance-based learning*) yang secara konseptual berbeda dari Decision Tree. Dengan membandingkan kedua pendekatan ini, dapat dilihat apakah pola kedekatan antar data reservasi (berdasarkan jarak fitur) cukup kuat untuk memprediksi pembatalan, atau justru pola berbasis aturan (*rule-based*) pada Decision Tree yang lebih dominan.

### 6.3 Implementasi Model

Kedua model diimplementasikan menggunakan pustaka `scikit-learn` pada Python, dengan tahapan sebagai berikut:
1. Import library (`DecisionTreeClassifier`, `KNeighborsClassifier`, `train_test_split`, serta modul evaluasi dari `sklearn.metrics`).
2. Pelatihan model (*fit*) menggunakan data latih yang telah melalui tahap *data preparation*.
3. Prediksi pada data uji.
4. Perhitungan metrik evaluasi.

Berikut contoh kode perhitungan akurasi model:

![Kode Perhitungan Akurasi](images/kode_accuracy.png)

```
Accuracy Decision Tree : 0.8405
Accuracy KNN            : 0.8352
```

### 6.4 Perbandingan Model

![Perbandingan Accuracy Model](images/perbandingan_accuracy.png)

Tabel ringkasan hasil evaluasi kedua model:

![Tabel Perbandingan Model](images/tabel_perbandingan_model.png)

### 6.5 Visualisasi Model

Berikut visualisasi struktur pohon keputusan (Decision Tree) yang terbentuk dari proses training:

![Visualisasi Decision Tree](images/visualisasi_decision_tree.png)

Dari visualisasi terlihat bahwa fitur `deposit_type`, `lead_time`, dan `required_car_parking_spaces` menjadi simpul (*node*) pemisah utama pada level-level awal pohon keputusan. Hal ini menunjukkan bahwa ketiga fitur tersebut memiliki daya pisah (*information gain*) paling besar dalam menentukan status pembatalan reservasi, dan sejalan dengan insight yang diperoleh pada tahap EDA maupun temuan Saputro dan Nanang (2021).

---

## 7. Evaluation

### 7.1 Confusion Matrix

*Decision Tree*

![Confusion Matrix Decision Tree](images/confusion_matrix_dt.png)

*K-Nearest Neighbor (KNN)*

![Confusion Matrix KNN](images/confusion_matrix_knn.png)

### 7.2 Metrik Evaluasi (Classification Report)

![Classification Report](images/classification_report.png)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Decision Tree | 0.8405 | 0.8250 | 0.7227 | 0.7704 |
| KNN | 0.8352 | 0.7900 | 0.7561 | 0.7727 |

### 7.3 Penjelasan Kinerja Model Berdasarkan Metrik

Kedua model menunjukkan performa yang cukup berimbang, dengan selisih akurasi yang sangat tipis (0,53%).

- **Decision Tree** unggul pada metrik **akurasi** (0,8405) dan **precision** (0,8250). Precision yang lebih tinggi berarti Decision Tree lebih baik dalam meminimalkan kesalahan prediksi positif palsu (*false positive*) — yaitu kasus di mana model memprediksi "batal" padahal sebenarnya reservasi tidak dibatalkan. Hal ini terlihat dari jumlah *false positive* Decision Tree (1.356) yang lebih rendah dibandingkan KNN (1.778).
- **KNN** unggul pada metrik **recall** (0,7561) dan **F1-score** (0,7727). Recall yang lebih tinggi berarti KNN lebih baik dalam menangkap kasus reservasi yang benar-benar dibatalkan (mengurangi *false negative*) — terlihat dari jumlah *false negative* KNN (2.157) yang lebih rendah dibandingkan Decision Tree (2.453).

Perbedaan karakteristik ini penting secara bisnis: kesalahan *false positive* pada Decision Tree berarti hotel mungkin menerapkan mitigasi (misalnya konfirmasi ulang) pada tamu yang sebenarnya tidak akan membatalkan, sedangkan kesalahan *false negative* pada kedua model berarti ada tamu yang diprediksi tidak akan membatalkan namun ternyata membatalkan, sehingga hotel tidak sempat melakukan antisipasi.

### 7.4 Model Terbaik dan Alasannya

- Jika prioritas utama adalah **akurasi keseluruhan dan interpretabilitas** — yang penting bagi pihak manajemen hotel untuk memahami alasan di balik setiap prediksi — maka **Decision Tree dipilih sebagai model terbaik**, karena memiliki akurasi dan precision tertinggi, serta hasilnya dapat divisualisasikan dalam bentuk pohon keputusan yang mudah dijelaskan kepada pemangku kepentingan non-teknis.
- Jika prioritas bisnis adalah **meminimalkan tamu yang benar-benar akan membatalkan namun tidak terdeteksi** (recall lebih penting agar hotel tidak kehilangan potensi pendapatan akibat kamar kosong mendadak), maka **KNN menjadi pilihan yang lebih sesuai**, karena F1-score dan recall-nya sedikit lebih tinggi.

Secara keseluruhan, karena selisih performa antara kedua model sangat kecil dan Decision Tree menawarkan keunggulan tambahan berupa interpretabilitas visual yang bernilai tinggi dalam konteks pengambilan keputusan bisnis, **Decision Tree direkomendasikan sebagai model utama** untuk implementasi pada kasus ini.

---

## 8. Kesimpulan dan Rekomendasi

### 8.1 Ringkasan Hasil Modeling dan Evaluasi

Proyek ini berhasil membangun dua model klasifikasi untuk memprediksi pembatalan reservasi hotel menggunakan algoritma Decision Tree dan KNN. Decision Tree mencapai akurasi 84,05% dengan precision 82,50%, sedangkan KNN mencapai akurasi 83,52% dengan recall 75,61%. Kedua model menunjukkan performa yang cukup baik dan stabil pada data uji sebanyak 23.878 baris.

### 8.2 Apakah Tujuan Proyek Tercapai?

Ya, tujuan proyek untuk membangun dan membandingkan dua model klasifikasi prediksi pembatalan reservasi hotel telah tercapai. Kedua model mampu mengklasifikasikan status pembatalan dengan akurasi di atas 83%, serta memberikan pemahaman mengenai fitur-fitur yang paling berpengaruh terhadap keputusan pembatalan.

### 8.3 Kelebihan dan Keterbatasan Model

**Kelebihan:**
- Decision Tree memberikan interpretabilitas tinggi melalui visualisasi pohon keputusan, sehingga hasilnya mudah dikomunikasikan kepada pihak manajemen non-teknis.
- KNN relatif sederhana untuk diimplementasikan dan cukup kompetitif dari sisi recall, sehingga cocok digunakan sebagai model pembanding.

**Keterbatasan:**
- Decision Tree berpotensi mengalami *overfitting* apabila kedalaman pohon (`max_depth`) tidak dibatasi, karena pohon dapat tumbuh terlalu kompleks dan hanya menghafal pola pada data latih.
- KNN memiliki keterbatasan komputasi pada dataset besar, karena harus menghitung jarak ke seluruh data latih untuk setiap prediksi, serta sensitif terhadap pemilihan nilai *k* dan skala fitur.

### 8.4 Rekomendasi Perbaikan

- Menggunakan algoritma *ensemble* seperti **Random Forest** atau **XGBoost**, yang terbukti pada penelitian sebelumnya mampu meningkatkan akurasi prediksi pembatalan hotel hingga di atas 87–94% (Herrera dkk., 2024).
- Melakukan *hyperparameter tuning* (misalnya `max_depth` pada Decision Tree dan nilai *k* pada KNN) menggunakan `GridSearchCV` untuk meningkatkan performa model secara lebih optimal.
- Menambahkan teknik seleksi fitur (*feature selection*) untuk mengurangi dimensi data dan mempercepat komputasi, khususnya pada algoritma KNN yang sensitif terhadap jumlah fitur.
- Menggunakan dataset yang lebih baru atau mencakup hotel di lokasi lain, guna menguji generalisasi model pada konteks data yang berbeda.

---

## 9. Referensi

Baroah, H. M. L., & Hakim, L. (2024). Feature selection based on artificial bee colony and gradient boosting decision tree for hotel reservation cancellation prediction using random forest. *MATICS: Jurnal Ilmu Komputer dan Teknologi Informasi*, *16*(2). https://doi.org/10.18860/mat.v16i2.28862

Herrera, A., Arroyo, Á., Jiménez, A., & Herrero, Á. (2024). Forecasting hotel cancellations through machine learning. *Expert Systems*, *41*(9), 1–19. https://doi.org/10.1111/exsy.13608

Putra, M. S. T., & Azhar, Y. (2021). Perbandingan model Logistic Regression dan Artificial Neural Network pada prediksi pembatalan hotel. *JISKA (Jurnal Informatika Sunan Kalijaga)*, *6*(1), 29–37. https://doi.org/10.14421/jiska.2021.61-04

Roihan, A., Sunarya, P. A., & Rafika, A. S. (2020). Pemanfaatan machine learning dalam berbagai bidang: Review paper. *IJCIT (Indonesian Journal on Computer and Information Technology)*, *5*(1), 75–82. https://doi.org/10.31294/ijcit.v5i1.7951

Saputro, P. H., & Nanang, H. (2021). Exploratory data analysis & booking cancelation prediction on hotel booking demands datasets. *Journal of Applied Data Sciences*, *2*(1), 40–56. https://doi.org/10.47738/jads.v2i1.20

---

## 10. Lampiran

- Dataset mentah: `data/dataset/hotel_bookings.csv`
- Notebook analisis: `uas_model.ipynb`
- Kumpulan jurnal referensi: `data/Jurnal/`
- Grafik tambahan: folder `images/` (perbandingan akurasi, confusion matrix, visualisasi decision tree, classification report)
