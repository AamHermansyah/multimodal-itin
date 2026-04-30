# Hyperparameter Experiments — ITIN Multimodal Emotion Classifier

Script: `train_itin.py`  
Model: ITIN (Image-Text Interaction Network) + VA Features  
Dataset: KIDO (9,228 train / 1,632 test)  
Metrik target: **Val Accuracy ↑**, **F1 Macro ↑**  
Hasil terbaik saat ini: **Accuracy=0.9691, F1=0.9691** (30 epoch, lr=3e-4, dropout=0.2)

---

## Cara Menjalankan

Aktifkan environment terlebih dahulu:
```powershell
venv\Scripts\activate
```

Pastikan sudah ada file VA (dari extract_va.py) sebelum menjalankan konfigurasi `--use_va`.

---

## ITIN-Terbaik saat ini

```powershell
python train_itin.py `
  --epochs 29 `
  --batch_size 16 `
  --lr 1e-4 `
  --weight_decay 1e-5 `
  --dropout 0.2 `
  --val_ratio 0.15 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

---

## ITIN-1 · Baseline Cepat (Tanpa VA, untuk Ablasi)

> Jalankan tanpa fitur VA untuk mengukur kontribusi VA secara kuantitatif. Penting untuk tabel perbandingan ablasi di BAB 4.

```powershell
python train_itin.py `
  --epochs 20 `
  --batch_size 16 `
  --lr 1e-3 `
  --weight_decay 1e-5 `
  --dropout 0.1 `
  --val_ratio 0.1 `
  --freeze_bert `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

**Ekspektasi:** Accuracy lebih rendah dari konfigurasi +VA. Selisihnya adalah kontribusi fitur VA.

---

## ITIN-2 · Baseline Standard (dengan VA)

> Konfigurasi dasar dengan VA. Reproduksi hasil yang sudah ada jika checkpoint hilang.

```powershell
python train_itin.py `
  --epochs 20 `
  --batch_size 16 `
  --lr 1e-3 `
  --weight_decay 1e-5 `
  --dropout 0.1 `
  --val_ratio 0.1 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

**Ekspektasi:** Accuracy ~0.965-0.969

---

## ITIN-3 · Konfigurasi Terbaik (Reproduksi Hasil 96.91%)

> Reproduksi konfigurasi yang menghasilkan 96.91%. LR lebih rendah, dropout lebih tinggi, val_ratio lebih besar.

```powershell
python train_itin.py `
  --epochs 30 `
  --batch_size 16 `
  --lr 3e-4 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

**Ekspektasi:** Accuracy ~0.9691, F1 ~0.9691

---

## ITIN-4 · Epoch Lebih Banyak (Potensi Peningkatan Kecil)

> 40 epoch dengan LR rendah. Best checkpoint di epoch 4 sudah sangat baik; epoch tambahan mungkin tidak banyak membantu karena plateau, tapi bisa membuktikan stabilitas.

```powershell
python train_itin.py `
  --epochs 40 `
  --batch_size 16 `
  --lr 3e-4 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

**Ekspektasi:** Best epoch mungkin sama (~epoch 4-6). Gunakan `training_curves.md` untuk analisis.

---

## ITIN-5 · Dropout Lebih Tinggi (Regularisasi Lebih Kuat)

> Naikkan dropout ke 0.3 untuk regularisasi lebih agresif. Cocok jika training loss turun terus tapi val_acc stagnan.

```powershell
python train_itin.py `
  --epochs 30 `
  --batch_size 16 `
  --lr 3e-4 `
  --weight_decay 1e-4 `
  --dropout 0.3 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

**Ekspektasi:** Val accuracy lebih stabil sepanjang training. Mungkin sedikit lebih rendah di puncak.

---

## ITIN-6 · Weight Decay Lebih Besar (L2 Regularisasi)

> Naikkan weight_decay ke 1e-3. Membantu jika model overfitting (training loss kecil tapi val_acc tidak berkembang).

```powershell
python train_itin.py `
  --epochs 30 `
  --batch_size 16 `
  --lr 3e-4 `
  --weight_decay 1e-3 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

---

## ITIN-7 · Learning Rate Lebih Rendah (Konvergensi Halus)

> LR 1e-4 untuk fine-tuning yang sangat hati-hati. Cocok dicoba setelah ITIN-3 jika val_acc masih bisa naik.

```powershell
python train_itin.py `
  --epochs 40 `
  --batch_size 16 `
  --lr 1e-4 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

**Ekspektasi:** Konvergensi lebih lambat. Best epoch mungkin di epoch 8-12. Perlu epoch lebih banyak.

---

## ITIN-8 · Unfreeze BERT (Fine-tune Penuh)

> Unfreeze BERT untuk membiarkan representasi teks ikut dioptimalkan. LR harus sangat kecil agar BERT tidak "catastrophic forget". Butuh VRAM lebih besar.

```powershell
python train_itin.py `
  --epochs 20 `
  --batch_size 8 `
  --lr 5e-5 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --no_freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

**Catatan:** Batch size diturunkan ke 8 karena BERT unfrozen membutuhkan lebih banyak memori GPU. Training lebih lambat.

---

## ITIN-9 · VA Projection Lebih Besar (Fitur VA Lebih Kaya)

> Naikkan dimensi proyeksi VA dari 64 ke 128. Fitur VA mendapat lebih banyak kapasitas representasi dalam classifier.

```powershell
python train_itin.py `
  --epochs 30 `
  --batch_size 16 `
  --lr 3e-4 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 128 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

**Ekspektasi:** Mungkin sedikit lebih baik jika fitur VA perlu representasi lebih kaya. Selisih biasanya kecil.

---

## ITIN-10 · VA Projection Lebih Kecil (Kurangi Pengaruh VA)

> Turunkan va_proj_dim ke 32. Berguna untuk menganalisis sensitivitas model terhadap kapasitas representasi VA.

```powershell
python train_itin.py `
  --epochs 30 `
  --batch_size 16 `
  --lr 3e-4 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 32 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

---

## ITIN-11 · Batch Size Lebih Kecil (Update Lebih Sering)

> Batch 8 berarti lebih banyak update per epoch — bisa membantu konvergensi ke minimum yang lebih baik, tapi noisier.

```powershell
python train_itin.py `
  --epochs 25 `
  --batch_size 8 `
  --lr 2e-4 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

---

## ITIN-12 · Batch Size Lebih Besar (Gradient Stabil)

> Batch 32 untuk gradient yang lebih smooth. LR dinaikkan sedikit mengikuti linear scaling rule (LR ∝ batch_size).

```powershell
python train_itin.py `
  --epochs 30 `
  --batch_size 32 `
  --lr 6e-4 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

---

## ITIN-13 · Val Ratio Lebih Besar (Validasi Lebih Representatif)

> val_ratio=0.25 berarti ~2,307 sampel untuk validasi. Lebih representatif, tapi training set sedikit berkurang.

```powershell
python train_itin.py `
  --epochs 30 `
  --batch_size 16 `
  --lr 3e-4 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.25 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

---

## ITIN-14 · Seed Berbeda (Uji Stabilitas Hasil)

> Cek apakah accuracy 96.91% stabil atau bergantung pada inisialisasi random.

```powershell
python train_itin.py `
  --epochs 30 `
  --batch_size 16 `
  --lr 3e-4 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 123 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

```powershell
python train_itin.py `
  --epochs 30 `
  --batch_size 16 `
  --lr 3e-4 `
  --weight_decay 1e-4 `
  --dropout 0.2 `
  --val_ratio 0.2 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 7 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```

---

## Tabel Ringkasan Eksperimen

| ID | Epoch | Batch | LR | WD | Dropout | Val% | BERT | VA | VA_dim | Tujuan Utama |
|----|-------|-------|----|----|---------|------|------|-----|--------|-------------|
| ITIN-1 | 20 | 16 | 1e-3 | 1e-5 | 0.1 | 10% | frozen | ✗ | — | Ablasi tanpa VA |
| ITIN-2 | 20 | 16 | 1e-3 | 1e-5 | 0.1 | 10% | frozen | ✓ | 64 | Baseline standard |
| ITIN-3 | 30 | 16 | 3e-4 | 1e-4 | 0.2 | 20% | frozen | ✓ | 64 | **Reproduksi 96.91%** |
| ITIN-4 | 40 | 16 | 3e-4 | 1e-4 | 0.2 | 20% | frozen | ✓ | 64 | Epoch lebih banyak |
| ITIN-5 | 30 | 16 | 3e-4 | 1e-4 | 0.3 | 20% | frozen | ✓ | 64 | Dropout lebih kuat |
| ITIN-6 | 30 | 16 | 3e-4 | 1e-3 | 0.2 | 20% | frozen | ✓ | 64 | L2 lebih besar |
| ITIN-7 | 40 | 16 | 1e-4 | 1e-4 | 0.2 | 20% | frozen | ✓ | 64 | LR konservatif |
| ITIN-8 | 20 | 8 | 5e-5 | 1e-4 | 0.2 | 20% | **unfrozen** | ✓ | 64 | Fine-tune BERT |
| ITIN-9 | 30 | 16 | 3e-4 | 1e-4 | 0.2 | 20% | frozen | ✓ | **128** | VA dim lebih besar |
| ITIN-10 | 30 | 16 | 3e-4 | 1e-4 | 0.2 | 20% | frozen | ✓ | **32** | VA dim lebih kecil |
| ITIN-11 | 25 | **8** | 2e-4 | 1e-4 | 0.2 | 20% | frozen | ✓ | 64 | Batch kecil |
| ITIN-12 | 30 | **32** | 6e-4 | 1e-4 | 0.2 | 20% | frozen | ✓ | 64 | Batch besar |
| ITIN-13 | 30 | 16 | 3e-4 | 1e-4 | 0.2 | **25%** | frozen | ✓ | 64 | Validasi lebih besar |
| ITIN-14a | 30 | 16 | 3e-4 | 1e-4 | 0.2 | 20% | frozen | ✓ | 64 | Stabilitas (seed 123) |
| ITIN-14b | 30 | 16 | 3e-4 | 1e-4 | 0.2 | 20% | frozen | ✓ | 64 | Stabilitas (seed 7) |

---

## Urutan Rekomendasi Eksperimen

### Prioritas Tinggi (Langsung Berpengaruh pada Hasil BAB 4)
1. **ITIN-1** → Ablasi tanpa VA — wajib untuk membuktikan kontribusi fitur VA
2. **ITIN-3** → Reproduksi baseline terbaik (96.91%) — konfirmasi checkpoint
3. **ITIN-14a/b** → Stabilitas seed — buktikan hasil konsisten

### Prioritas Sedang (Kemungkinan Meningkatkan Akurasi)
4. **ITIN-5** → Dropout 0.3 — jika kurva val_acc fluktuatif
5. **ITIN-9** → VA dim 128 — eksplorasi kapasitas VA
6. **ITIN-7** → LR 1e-4 + 40 epoch — fine-tuning lebih dalam

### Prioritas Rendah (Eksplorasi Tambahan)
7. **ITIN-8** → Unfreeze BERT — berisiko tapi potensial tinggi
8. **ITIN-11/12** → Variasi batch size
9. **ITIN-4** → Epoch sangat banyak (40)

---

## Catatan Penting

- Setiap kali training selesai, checkpoint terbaik **menimpa** `Dataset/Checkpoints/itin_best.pt`. Rename atau backup jika ingin menyimpan beberapa checkpoint:
  ```powershell
  copy "Dataset\Checkpoints\itin_best.pt" "Dataset\Checkpoints\itin_ITIN3_seed42.pt"
  ```

- File MD hasil evaluasi otomatis tersimpan di `Dataset/Results/` setelah training selesai. Rename folder Results jika ingin menyimpan hasil masing-masing run:
  ```powershell
  rename "Dataset\Results" "Results_ITIN3_seed42"
  mkdir "Dataset\Results"
  ```

- Untuk membandingkan hasil antar konfigurasi, baca file `Dataset/Results/training_curves.md` dan `Dataset/Results/confusion_matrix.md`.
