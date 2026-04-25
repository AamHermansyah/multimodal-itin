# Hyperparameter Experiments — VA Regressor (RoBERTa-based)

Script: `train_va_regressor.py`  
Model dasar: `roberta-base` (fine-tune pada EmoBank untuk prediksi Valence & Arousal)  
Metrik target: **CCC Valence ↑**, **CCC Arousal ↑**, **RMSE Total ↓**  
Hasil terbaik saat ini: CCC_V=0.7753, CCC_A=0.5561, RMSE=0.2435 (epoch 4, 10 epoch total)

---

## Cara Menjalankan

Aktifkan environment terlebih dahulu:
```powershell
venv\Scripts\activate
```

---

## VA-1 · Baseline Terbaik (Konfigurasi Saat Ini)

> Reproduksi hasil 96.91% yang sudah ada. Jalankan ini jika ingin checkpoint baru yang identik.

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 10 `
  --batch_size 16 `
  --lr 2e-5 `
  --max_len 128 `
  --loss_type ccc_mse `
  --ccc_weight 0.5 `
  --seed 42
```

**Ekspektasi:** CCC_V ~0.775, CCC_A ~0.556, RMSE ~0.243

---

## VA-2 · Epoch Lebih Banyak + Early Stopping Manual

> Train lebih lama. Epoch 4 adalah best epoch saat ini, tapi dengan 15 epoch mungkin ada epoch lain yang lebih baik (terutama untuk Arousal yang masih rendah).

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 15 `
  --batch_size 16 `
  --lr 2e-5 `
  --max_len 128 `
  --loss_type ccc_mse `
  --ccc_weight 0.5 `
  --seed 42
```

**Ekspektasi:** CCC_A mungkin membaik ke ~0.58-0.60. Cek `training_history.json` untuk best epoch.

---

## VA-3 · Prioritaskan CCC (Loss Murni CCC)

> Ganti loss menjadi CCC murni tanpa MSE. Cocok dicoba karena metrik evaluasi utama adalah CCC, bukan MSE.

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 10 `
  --batch_size 16 `
  --lr 2e-5 `
  --max_len 128 `
  --loss_type ccc `
  --seed 42
```

**Ekspektasi:** CCC mungkin lebih tinggi tapi RMSE bisa lebih besar. Cocok jika CCC adalah prioritas utama untuk laporan.

---

## VA-4 · Bobot CCC Lebih Tinggi dalam Loss Hybrid

> Tetap pakai `ccc_mse` tapi naikkan bobot CCC ke 0.7. Kompromi antara VA-1 (CCC=0.5) dan VA-3 (CCC murni).

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 10 `
  --batch_size 16 `
  --lr 2e-5 `
  --max_len 128 `
  --loss_type ccc_mse `
  --ccc_weight 0.7 `
  --seed 42
```

**Ekspektasi:** CCC sedikit lebih baik dari VA-1, RMSE sedikit lebih tinggi.

---

## VA-5 · Learning Rate Lebih Tinggi

> LR 3e-5 kadang lebih cepat konvergen untuk RoBERTa pada dataset kecil seperti EmoBank (~10k sampel). Dipasangkan epochs lebih sedikit untuk menghindari overfitting.

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 8 `
  --batch_size 16 `
  --lr 3e-5 `
  --max_len 128 `
  --loss_type ccc_mse `
  --ccc_weight 0.5 `
  --seed 42
```

**Ekspektasi:** Konvergensi lebih cepat. Cek apakah best epoch lebih awal dan CCC lebih tinggi.

---

## VA-6 (Saat Ini tapi 10 epoch) · Learning Rate Lebih Rendah (Fine-tuning Halus)

> LR 1e-5 untuk fine-tuning sangat konservatif — cocok jika LR 2e-5 menyebabkan overfitting setelah epoch 4. Butuh epoch lebih banyak untuk konvergen.

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 15 `
  --batch_size 16 `
  --lr 1e-5 `
  --max_len 128 `
  --loss_type ccc_mse `
  --ccc_weight 0.5 `
  --seed 42
```

**Ekspektasi:** Konvergensi lebih lambat tapi mungkin tidak overfitting setelah epoch 4. Bisa mencapai CCC_A lebih tinggi.

---

## VA-7 · Batch Size Lebih Besar (Gradient Lebih Stabil)

> Batch 32 menghasilkan gradient lebih stabil, terutama untuk dataset kecil. LR dinaikkan sedikit sesuai linear scaling rule.

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 10 `
  --batch_size 32 `
  --lr 4e-5 `
  --max_len 128 `
  --loss_type ccc_mse `
  --ccc_weight 0.5 `
  --seed 42
```

**Ekspektasi:** Training lebih stabil. CCC mungkin sedikit berbeda dari baseline.

---

## VA-8 · Konteks Teks Lebih Panjang

> Naikkan max_len ke 256 agar teks yang lebih panjang dalam EmoBank dapat ditangkap sepenuhnya. Konsumsi memori naik ~2x.

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 10 `
  --batch_size 8 `
  --lr 2e-5 `
  --max_len 256 `
  --loss_type ccc_mse `
  --ccc_weight 0.5 `
  --seed 42
```

**Ekspektasi:** CCC bisa naik untuk kalimat panjang. Batch size diturunkan ke 8 karena memory lebih besar.

---

## VA-9 · Label Normalization (Skala 0–1)

> Normalisasi label ke [0,1] menggunakan min/max train set. Kadang mempercepat konvergensi karena output head tidak perlu memprediksi nilai absolut.

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 10 `
  --batch_size 16 `
  --lr 2e-5 `
  --max_len 128 `
  --loss_type ccc_mse `
  --ccc_weight 0.5 `
  --normalize_labels `
  --seed 42
```

**Catatan:** Jika menggunakan konfigurasi ini, jalankan ulang `extract_va.py` karena output model berubah ke skala [0,1] dan akan di-denormalize otomatis.

---

## VA-10 · Seed Berbeda (Cek Stabilitas)

> Jalankan seed berbeda untuk mengukur variance hasil. Jika CCC berubah banyak antar seed, model tidak stabil.

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 10 `
  --batch_size 16 `
  --lr 2e-5 `
  --max_len 128 `
  --loss_type ccc_mse `
  --ccc_weight 0.5 `
  --seed 123
```

```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 10 `
  --batch_size 16 `
  --lr 2e-5 `
  --max_len 128 `
  --loss_type ccc_mse `
  --ccc_weight 0.5 `
  --seed 7
```

---

## Tabel Ringkasan Eksperimen

| ID | Epoch | Batch | LR | Loss | CCC_W | max_len | Tujuan Utama |
|----|-------|-------|----|------|-------|---------|-------------|
| VA-1 | 10 | 16 | 2e-5 | ccc_mse | 0.5 | 128 | Baseline (reproduksi) |
| VA-2 | 15 | 16 | 2e-5 | ccc_mse | 0.5 | 128 | Epoch lebih banyak |
| VA-3 | 10 | 16 | 2e-5 | ccc | — | 128 | Maksimalkan CCC |
| VA-4 | 10 | 16 | 2e-5 | ccc_mse | 0.7 | 128 | CCC lebih dominan |
| VA-5 | 8 | 16 | 3e-5 | ccc_mse | 0.5 | 128 | Konvergensi cepat |
| VA-6 | 15 | 16 | 1e-5 | ccc_mse | 0.5 | 128 | Fine-tuning konservatif |
| VA-7 | 10 | 32 | 4e-5 | ccc_mse | 0.5 | 128 | Gradient stabil |
| VA-8 | 10 | 8 | 2e-5 | ccc_mse | 0.5 | 256 | Konteks teks panjang |
| VA-9 | 10 | 16 | 2e-5 | ccc_mse | 0.5 | 128 | Label normalisasi |
| VA-10a | 10 | 16 | 2e-5 | ccc_mse | 0.5 | 128 | Stabilitas (seed 123) |
| VA-10b | 10 | 16 | 2e-5 | ccc_mse | 0.5 | 128 | Stabilitas (seed 7) |

---

## Urutan Rekomendasi Eksperimen

1. **VA-3** → apakah pure CCC loss langsung meningkat?
2. **VA-4** → jika VA-3 terlalu ekstrem, coba bobot 0.7
3. **VA-2** → tambah epoch, pantau `training_history.json` untuk best epoch baru
4. **VA-5** → LR lebih tinggi sebagai alternatif cepat
5. **VA-6** → jika VA-5 overfitting, turun ke LR konservatif
6. **VA-7 / VA-8** → eksplorasi batch dan max_len
7. **VA-9** → normalisasi label jika semua di atas belum membantu
8. **VA-10** → uji stabilitas konfigurasi terbaik dengan seed berbeda

> **Setelah mendapat model terbaik**, jalankan ulang:
> ```powershell
> python extract_va.py --dataset_dir "./Dataset" --va_model_dir "./Dataset/Checkpoints/va_regressor"
> ```
> lalu lanjutkan ke training ITIN.
