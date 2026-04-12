# 📊 Metrik Evaluasi Penelitian ITIN

Dokumen ini merangkum **semua metrik evaluasi** yang digunakan dalam penelitian klasifikasi emosi berbasis ITIN.

---

## 1. Model ITIN — Klasifikasi Emosi (`train_itin.py`)

| # | Metrik | Tipe | Fungsi / Kegunaan | Folder Output | Nama File |
|---|--------|------|--------------------|---------------|-----------|
| 1 | **Accuracy** | Klasifikasi | Mengukur persentase prediksi yang benar dari seluruh sampel. Memberikan gambaran umum performa model, namun bisa menyesatkan jika distribusi kelas tidak seimbang (imbalanced). | `./Dataset/Results` | `classification_report.txt` |
| 2 | **Precision** (per-class & macro) | Klasifikasi | Mengukur seberapa tepat prediksi positif model — dari semua sampel yang diprediksi sebagai kelas tertentu, berapa persen yang benar-benar kelas tersebut. Penting untuk menghindari **false positive**, misalnya salah mendeteksi emosi Sadness sebagai Happiness. | `./Dataset/Results` | `classification_report.txt`, `per_class_metrics.png` |
| 3 | **Recall** (per-class & macro) | Klasifikasi | Mengukur seberapa lengkap model mendeteksi sampel dari suatu kelas — dari semua sampel yang sebenarnya kelas tertentu, berapa persen yang berhasil dikenali. Penting untuk menghindari **false negative**, misalnya gagal mendeteksi emosi Sadness. | `./Dataset/Results` | `classification_report.txt`, `per_class_metrics.png` |
| 4 | **F1-Score** (per-class, macro, weighted) | Klasifikasi | Harmonic mean dari Precision dan Recall, memberikan keseimbangan antara keduanya. **Macro F1** merata-ratakan F1 per kelas (cocok untuk evaluasi adil antar kelas). **Weighted F1** memperhitungkan jumlah sampel per kelas (cocok jika kelas tidak seimbang). | `./Dataset/Results` | `classification_report.txt`, `per_class_metrics.png` |
| 5 | **ROC-AUC** (Area Under ROC Curve) | Probabilistik | Mengukur kemampuan model membedakan antar kelas pada berbagai threshold. Nilai mendekati 1.0 berarti model mampu memisahkan kelas dengan baik. Tidak bergantung pada threshold tertentu, sehingga cocok untuk mengevaluasi kualitas probabilitas model secara keseluruhan. | `./Dataset/Results` | `roc_curve.png` |
| 6 | **Average Precision (AP)** | Probabilistik | Area di bawah kurva Precision-Recall. Lebih informatif dibanding ROC-AUC ketika distribusi kelas tidak seimbang, karena fokus pada performa terhadap kelas positif. | `./Dataset/Results` | `pr_curve.png` |
| 7 | **ECE** (Expected Calibration Error) | Kalibrasi | Mengukur seberapa terkalibrasi model — apakah confidence yang dihasilkan model sesuai dengan akurasi sebenarnya. ECE rendah (mendekati 0) berarti jika model memprediksi confidence 80%, maka sekitar 80% prediksi tersebut memang benar. Penting agar output model dapat dipercaya untuk pengambilan keputusan. | `./Dataset/Results` | `calibration_bars.png`, `calibration_curve.png` |
| 8 | **Confusion Matrix** | Visual | Matriks yang menampilkan jumlah prediksi benar dan salah untuk setiap pasangan kelas aktual vs prediksi. Membantu mengidentifikasi pola kesalahan spesifik — misalnya apakah model lebih sering salah mengklasifikasikan Sadness sebagai Happiness atau sebaliknya. | `./Dataset/Results` | `confusion_matrix.png` |

**Loss Function:** Cross-Entropy Loss

---

## 2. VA Regressor — Regresi Valence-Arousal (`train_va_regressor.py`)

| # | Metrik | Tipe | Fungsi / Kegunaan | Folder Output | Nama File |
|---|--------|------|--------------------|---------------|-----------|
| 1 | **MSE** (Mean Squared Error) | Error | Mengukur rata-rata kuadrat selisih antara prediksi dan ground truth. Sensitif terhadap outlier karena error dikuadratkan — kesalahan besar akan memiliki pengaruh lebih besar. Digunakan sebagai kriteria pemilihan model terbaik (best epoch dipilih berdasarkan MSE total terendah). | `./Dataset/Checkpoints/va_regressor` | `metrics.json`, `training_history.json` |
| 2 | **RMSE** (Root Mean Squared Error) | Error | Akar kuadrat dari MSE, sehingga memiliki satuan yang sama dengan target (valence/arousal). Lebih mudah diinterpretasikan — misalnya RMSE 0.3 berarti rata-rata prediksi meleset sekitar 0.3 dari nilai sebenarnya. | `./Dataset/Checkpoints/va_regressor` | `metrics.json` |
| 3 | **Pearson Correlation** | Korelasi | Mengukur kekuatan hubungan linear antara prediksi dan ground truth. Nilai mendekati 1 berarti prediksi bergerak searah dengan ground truth. Namun Pearson hanya mengukur tren, bukan akurasi absolut — prediksi bisa berkorelasi tinggi tapi memiliki bias sistematis. | `./Dataset/Checkpoints/va_regressor` | `metrics.json` |
| 4 | **Spearman Correlation** | Korelasi | Mengukur korelasi berdasarkan ranking (urutan), bukan nilai absolut. Lebih robust terhadap outlier dan hubungan non-linear dibanding Pearson. Berguna untuk memastikan model setidaknya mampu mengurutkan sampel dari valence/arousal rendah ke tinggi dengan benar. | `./Dataset/Checkpoints/va_regressor` | `metrics.json` |
| 5 | **CCC** (Concordance Correlation Coefficient) | Agreement | Mengukur agreement antara prediksi dan ground truth — lebih ketat dibanding Pearson karena memperhitungkan bias (selisih mean) dan perbedaan varians. CCC = 1 berarti prediksi persis sama dengan ground truth. Metrik ini standar dalam penelitian afektif computing untuk evaluasi regresi VA. | `./Dataset/Checkpoints/va_regressor` | `metrics.json`, `va_training_curves.png` |

**Loss Function:** Combined CCC + MSE Loss (`0.5·MSE + 0.5·CCC_Loss`)

---

## 3. Extract Region — Ekstraksi Fitur (`extract_regions.py`)

| # | Statistik | Tipe | Fungsi / Kegunaan | Folder Output (visuals) | Nama File |
|---|-----------|------|--------------------|-------------------------|-----------|
| 1 | **Region Count** | Deskriptif | Jumlah region (bounding box) yang terdeteksi per gambar. Membantu memastikan ink detection bekerja dengan baik — terlalu sedikit region berarti ada goresan yang terlewat, terlalu banyak berarti ada noise. | `./Dataset/Bottom/Visuals` | `region_counts_hist.png`, `region_stats.json` |
| 2 | **Region Score** | Deskriptif | Skor pseudo-confidence dari setiap region berdasarkan rasio tinta dan ukuran relatif. Membantu memfilter region yang kurang relevan dan memprioritaskan region yang mengandung banyak tinta. | `./Dataset/Bottom/Visuals` | `region_scores_hist.png`, `region_stats.json` |
| 3 | **Area Ratio** | Deskriptif | Rasio luas bounding box terhadap luas gambar keseluruhan. Membantu mendeteksi box yang terlalu kecil (noise) atau terlalu besar (mungkin mencakup seluruh gambar tanpa segmentasi yang bermakna). | `./Dataset/Bottom/Visuals` | `region_area_ratios_hist.png`, `region_stats.json` |
| 4 | **Feature Norm** | Deskriptif | Norma (magnitude) dari vektor fitur ResNet50 per region. Membantu memastikan fitur yang diekstrak memiliki skala yang konsisten dan tidak ada anomali (misalnya fitur nol dari region kosong). | `./Dataset/Bottom/Visuals` | `region_feature_norms_hist.png`, `region_stats.json` |

> **Catatan:** Extract Region bukan model yang di-train, melainkan pipeline preprocessing, sehingga tidak memiliki metrik evaluasi model. Statistik di atas berfungsi untuk quality control pipeline.
