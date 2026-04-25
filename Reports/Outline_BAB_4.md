# OUTLINE BAB 4 — HASIL DAN PEMBAHASAN

Outline ini disusun berdasarkan pemahaman terhadap keseluruhan program, dataset, dan laporan BAB 1–3 yang telah selesai. Outline dirancang untuk menjawab ketiga rumusan masalah pada BAB 1 dan menindaklanjuti metodologi pada BAB 3 melalui penyajian hasil eksperimen yang terstruktur dan sistematis.

---

## 4.1 Gambaran Umum Pelaksanaan Penelitian

Bagian pembuka yang memberi konteks eksekusi eksperimen sebelum masuk ke hasil detail.

- 4.1.1 Ringkasan tahapan penelitian yang telah dieksekusi (memetakan kembali empat tahap dari Gambar 3.1 ke hasil aktual).
- 4.1.2 Konfigurasi akhir eksperimen yang digunakan (hyperparameter final, device RTX 3050, pembagian data 85:15).
- 4.1.3 Ringkasan luaran yang dihasilkan (checkpoint `itin_best.pt`, checkpoint VA Regressor, file `.npz` region, `va_train.csv`/`va_test.csv`, web API).

---

## 4.2 Hasil Pra-pemrosesan Data

Menyajikan bukti kuantitatif dari hasil preprocessing sebelum menyentuh training.

### 4.2.1 Statistik Dataset KIDO Setelah Preprocessing

- Jumlah sampel train/val/test setelah split 75:10:15, distribusi kelas Happy vs Sad.
- Distribusi panjang teks refleksi (rata-rata token setelah tokenisasi BERT).
- Distribusi ukuran gambar dan jumlah region yang terdeteksi per gambar.

### 4.2.2 Hasil Ink-Based Region Detection

- Contoh visualisasi bounding box hasil deteksi ink-based pada beberapa sampel gambar (Happy & Sad).
- Perbandingan visual: gambar asli → binary mask → bounding box → top-K region terpilih.
- Diskusi efektivitas parameter `min_area=300`, `merge_iou=0.15`, dan `close_iter=2` pada karakteristik coretan anak.
- Perbandingan singkat dengan pendekatan Faster R-CNN (kualitatif: mengapa ink-based lebih cocok untuk domain abstrak).

### 4.2.3 Statistik Dataset EmoBank

- Distribusi nilai Valence dan Arousal pada split train/dev/test.
- Visualisasi histogram/scatter sebelum dan sesudah normalisasi.

---

## 4.3 Hasil Pengembangan VA Regressor

Menjawab prasyarat Tahap 2 pada metodologi.

### 4.3.1 Kurva Pelatihan VA Regressor

- Grafik loss pelatihan dan validasi per-epoch.
- Konvergensi model dan epoch dengan CCC validasi terbaik.

### 4.3.2 Evaluasi Kuantitatif VA Regressor pada Test Set EmoBank

- Tabel hasil metrik: MSE, RMSE, Pearson *r*, Spearman *ρ*, dan CCC untuk Valence dan Arousal.
- Interpretasi skor terhadap literatur acuan (Mendes & Martins, 2023; Buechel & Hahn, 2017).

### 4.3.3 Analisis Kualitatif Prediksi VA

- Contoh 3–5 kalimat dengan prediksi VA vs ground truth.
- Scatter plot prediksi vs target (Valence & Arousal).

### 4.3.4 Hasil Ekstraksi Fitur VA pada Dataset KIDO

- Statistik agregat nilai VA pada KIDO (rata-rata, std, min, max).
- Distribusi VA per kelas (Happy vs Sad) — menunjukkan separabilitas emosi pada ruang VA.
- Pemetaan ke 8 label emosi deskriptif (Tabel 3.6) — distribusi label pada dataset.

---

## 4.4 Hasil Pelatihan Model ITIN Utama

Menyajikan perilaku pelatihan model inti.

### 4.4.1 Kurva Pelatihan (Gambar: `training_curves.png`)

- Grafik loss train vs validasi per epoch.
- Grafik akurasi train vs validasi per epoch.
- Identifikasi tanda-tanda overfitting/underfitting dan respon regularisasi (dropout 0.1, weight decay 1e-5).

### 4.4.2 Proses Pemilihan Best Checkpoint

- Epoch dengan akurasi validasi tertinggi dan nilai loss pada titik tersebut.
- Waktu pelatihan total dan rata-rata per epoch.

### 4.4.3 Analisis Efek Freeze BERT dan Scheduler

- Dampak `--freeze_bert` terhadap stabilitas dan kecepatan konvergensi.
- Efek StepLR pada fase akhir pelatihan.

---

## 4.5 Hasil Evaluasi Kuantitatif Model Final

Bagian inti pembuktian performa (mengacu `classification_report.txt`: akurasi 96.91%).

### 4.5.1 Classification Report

- Tabel per-kelas: Precision, Recall, F1-Score, Support untuk Happiness dan Sadness.
- Macro avg dan Weighted avg.
- Akurasi keseluruhan **96,91%** dengan interpretasi.

### 4.5.2 Confusion Matrix (Gambar: `confusion_matrix.png`)

- Visualisasi jumlah TP/TN/FP/FN per kelas.
- Analisis distribusi kesalahan antar kelas.

### 4.5.3 Kurva ROC (Gambar: `roc_curve.png`)

- Nilai AUC untuk kelas Happiness dan Sadness.
- Interpretasi diskriminabilitas model.

### 4.5.4 Kurva Precision-Recall (Gambar: `pr_curve.png`)

- Average Precision (AP) per kelas.
- Trade-off precision-recall pada berbagai threshold.

### 4.5.5 Kalibrasi Probabilitas (Gambar: `calibration_curve.png`, `calibration_bars.png`)

- Nilai ECE (Expected Calibration Error).
- Reliability diagram dan interpretasi kepercayaan probabilitas keluaran (Guo dkk., 2017).

### 4.5.6 Metrik Per-Kelas (Gambar: `per_class_metrics.png`)

- Visualisasi komparatif precision/recall/F1 antar kelas.

---

## 4.6 Hasil *Ablation Study*

Menjawab rumusan masalah 2 dan 3 secara eksperimental (Tabel 3.12).

### 4.6.1 Tabel Ringkasan 6 Skenario

- Kolom: Skenario 1–6, Akurasi, Precision, Recall, F1, ECE, ΔAkurasi terhadap Baseline.

### 4.6.2 Analisis Per-Skenario

- **Skenario 1 (Baseline)** — ITIN klasik tanpa modifikasi: patokan awal.
- **Skenario 2 (+ VA Features)** — bukti kontribusi fitur VA terhadap peningkatan akurasi.
- **Skenario 3 (+ Two-Stage Attention)** — bukti kontribusi refined alignment.
- **Skenario 4 (+ Dual Branch / Late Fusion)** — kontribusi strategi logit-level fusion.
- **Skenario 5 (+ Residual + SummaryAttn)** — kontribusi komponen stabilitas training.
- **Skenario 6 (Full Model)** — performa sistem utuh.

### 4.6.3 Kontribusi Relatif Tiap Komponen

- Grafik batang komparatif ΔAkurasi antar skenario.
- Diskusi komponen paling berpengaruh terhadap kenaikan performa.

---

## 4.7 Analisis Kualitatif

Memperkuat interpretasi kuantitatif dengan visualisasi.

### 4.7.1 *VA Scatter Plot* (Gambar: `va_scatter.png`)

- Distribusi nilai VA per kelas emosi pada data uji.
- Identifikasi klaster afektif dan sampel outlier.
- Validasi hipotesis: apakah VA memberikan pemisahan tambahan antara Happy dan Sad.

### 4.7.2 *Error Gallery* (Folder: `error_gallery/`)

- Galeri sampel misklasifikasi beserta teks refleksi dan nilai VA.
- Analisis pola kesalahan: kasus ambiguitas, bias visual, atau konflik lintas-modal.
- Contoh kasus menarik: prediksi `11.jpg` ("Two women are blushing because of one man" → Sadness walau VA Excited) — membahas konflik semantik-afektif.

### 4.7.3 Interpretasi Cross-Modal Interaction

- Visualisasi *attention map* antara token teks dan region gambar (jika tersedia).
- Bukti bahwa mekanisme GatedFusionNew mampu menyelaraskan pesan emosional (menjawab RQ 3).

---

## 4.8 Diskusi dan Pembahasan

Bagian sintesis yang mengikat seluruh hasil ke rumusan masalah.

### 4.8.1 Jawaban Rumusan Masalah 1 — Arsitektur dengan Integrasi VA

- Validasi bahwa arsitektur berhasil dibangun dan mengatasi subjektivitas + keterbatasan emosi diskret.

### 4.8.2 Jawaban Rumusan Masalah 2 — Pengaruh Integrasi VA

- Bukti kuantitatif kenaikan akurasi antara Skenario 1 dan 2.
- Peningkatan nuansa emosional melalui pemetaan 8 label deskriptif.

### 4.8.3 Jawaban Rumusan Masalah 3 — Efektivitas Cross-Modal Interaction

- Bukti dari ablation (Skenario 3 & 4) + analisis kualitatif attention.

### 4.8.4 Perbandingan dengan Penelitian Terdahulu

- Vs. Çiftçi dkk. (2025) — akurasi unimodal DenseNet121 (F1 79,03%) vs. multimodal penelitian ini (F1 96,91%).
- Vs. Zhu dkk. (2022) ITIN original — MVSA-Single akurasi 75,19% vs. KIDO 96,91% (dengan catatan perbedaan dataset & tugas).
- Posisi novelty: penggabungan tiga sumber (visual + tekstual + VA).

### 4.8.5 Implikasi Praktis

- Kontribusi pada *affective computing* dan *screening* kesehatan mental anak.
- Potensi penggunaan oleh praktisi pendidikan dan psikolog perkembangan.

---

## 4.9 Hasil *Deployment* Web API (FastAPI)

Bukti luaran tambahan dari Tahap 4 metodologi.

### 4.9.1 Arsitektur Sistem yang Terimplementasi

- Screenshot antarmuka web (`templates/index.html`).
- Alur permintaan HTTP POST ke endpoint `/predict`.

### 4.9.2 Hasil Prediksi Sampel (dari `predictions.json`)

- Tabel ringkasan 12 sampel dari folder `Dataset/Predict/`: file, teks, prediksi, confidence, VA, label emosi 8-kelas.
- Highlight kasus menarik: prediksi konsisten (`1.jpg`, `2.jpg`) dan kasus ambigu (`11.jpg`).

### 4.9.3 Kinerja Inferensi

- Rata-rata *inference time* per request (end-to-end).
- Waktu cold-start dan latensi setelah caching model.

---

## 4.10 Keterbatasan Penelitian

Transparansi atas kelemahan yang perlu diakui sebelum kesimpulan.

- Keterbatasan dataset KIDO: hanya 2 kelas emosi (Happy/Sad), konteks kultural Turki, rentang usia 6–14 tahun.
- Keterbatasan VA Regressor: dilatih pada teks dewasa (EmoBank) namun diaplikasikan pada teks refleksi anak — potensi *domain shift*.
- Keterbatasan perangkat keras: batch size terbatas 16 karena VRAM 4 GB.
- Keterbatasan interpretabilitas: keputusan *gating* dan *attention* belum divalidasi secara psikometrik oleh ahli.
- Risiko *overfitting* pada dataset yang relatif kecil meskipun regularisasi diterapkan.

---

## Catatan Penulisan

Beberapa rekomendasi teknis agar BAB 4 konsisten dengan BAB 1–3:

1. **Penomoran caption** — Setiap sub-bab yang menyajikan gambar/tabel sebaiknya diberi caption bernomor lanjutan (Gambar 4.1, 4.2, …; Tabel 4.1, 4.2, …) dan disertai paragraf interpretasi di bawahnya, bukan sekadar ditempel.
2. **Ketertelusuran angka** — Setiap klaim kuantitatif harus merujuk pada angka dari artefak di `Dataset/Results/`; hindari angka yang tidak dapat ditelusuri.
3. **Sintesis ke rumusan masalah** — Bagian 4.8 (Diskusi) adalah tempat mengaitkan setiap hasil numerik ke tiga rumusan masalah di BAB 1; pastikan struktur argumennya eksplisit.
4. **Urutan eksperimen** — Jika Skenario 2–5 pada *ablation study* belum dieksekusi, disarankan untuk menjalankan eksperimen tersebut terlebih dahulu sebelum menulis 4.6, karena ini adalah tulang punggung pembuktian kontribusi penelitian.

Outline di atas bersifat fleksibel — jika pedoman jurusan meminta BAB 4 lebih ringkas, bagian 4.1, 4.2, dan 4.9 dapat dipadatkan; tetapi 4.5, 4.6, dan 4.8 sebaiknya tetap detail karena di sanalah kontribusi penelitian dibuktikan.

---

**[Halaman selanjutnya: BAB 4 - Hasil dan Pembahasan (Draf Penulisan)]**
