# Plan: Update Hyperparameter Tables VA Regressor & ITIN

## Context
User melakukan eksperimen dan menemukan konfigurasi hyperparameter yang lebih baik untuk VA Regressor dan ITIN. Tabel dan penjelasan di BAB_3 diperbarui agar sesuai dengan konfigurasi terbaik hasil eksperimen.

---

## File yang Diubah
- `Reports/BAB_3_Metodologi_Penelitian.md`

---

## Bagian BAB 3 yang Diperbarui

### 1. Tabel 3.3 — Hyperparameter VA Regressor

| Parameter | Lama | Baru |
|---|---|---|
| *Learning Rate* | 2e-5 | **1e-5** |
| *Epochs* | 5 | **10** |
| *Seed* | *(tidak ada)* | **42** |

### 2. Paragraf Penjelasan Tabel 3.3
- Alasan lr 1e-5: lebih konservatif agar bobot pretrained RoBERTa tidak berubah drastis
- Alasan epochs 10: dengan lr kecil 1e-5, model butuh lebih banyak iterasi untuk konvergensi
- Tambah kalimat seed 42 untuk reproducibility

### 3. Tabel 3.10 — Hyperparameter ITIN

| Parameter | Lama | Baru |
|---|---|---|
| Learning Rate | 1e-3 | **1e-4** |
| Epochs | 10 | **29** |
| Dropout | 0.1 | **0.2** |
| `val_ratio` | *(tidak ada)* | **0.15** |
| Seed | *(tidak ada)* | **42** |

### 4. Paragraf Penjelasan Tabel 3.10
- Alasan lr 1e-4: lebih stabil dari 1e-3, menghindari divergensi pada arsitektur kompleks
- Alasan epochs 29: hasil eksperimen menunjukkan konvergensi optimal di rentang ini
- Alasan dropout 0.2: regularisasi lebih agresif karena dataset KIDO terbatas
- Tambah penjelasan val_ratio 0.15: 15% data train sebagai validasi
- Tambah penjelasan seed 42 untuk reproducibility

---

## Konfigurasi Akhir yang Digunakan

**VA Regressor:**
```powershell
python train_va_regressor.py `
  --base_model roberta-base `
  --epochs 10 `
  --batch_size 16 `
  --lr 1e-5 `
  --max_len 128 `
  --loss_type ccc_mse `
  --ccc_weight 0.5 `
  --seed 42
```

**ITIN:**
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
