# Ablation Study — Skenario 2–5
# ITIN dengan Komponen Tambahan Bertahap

Dokumen ini berisi instruksi lengkap untuk menjalankan **Skenario 2 s.d. 5** dari ablation
study (Tabel 3.12 BAB 3). Semua skenario menggunakan satu script terpadu:

```
train_itin_ablation.py  --scenario [2|3|4|5]
itin_model_ablation.py  (model terkonfigurasi)
```

Catatan PowerShell: gunakan backtick `` ` `` di akhir baris jika ingin multi-line.

---

## Peta Skenario Ablation Study

| # | Nama | Komponen yang Ditambahkan | Flag Model |
|---|------|--------------------------|-----------|
| 1 | Baseline | ITIN Klasik (Zhu et al., 2022) | — |
| **2** | **+ VA Features** | **VA 64-d (valence/arousal)** | `use_va=True` |
| **3** | **+ Two-Stage Attention** | **QKV cross-attention 2-tahap** | `use_two_stage=True` |
| **4** | **+ Dual Branch** | **Logit-level fusion 0.7/0.3** | `use_dual_branch=True` |
| **5** | **+ Residual + SummaryAttn** | **Residual + SummaryAttn** | `use_residual_summary=True` |
| 6 | Full Model | Semua komponen aktif | semua True |

> Setiap skenario (2–5) menguji SATU komponen tambahan secara independen di atas Baseline.

### Perbedaan Antar Skenario

| Komponen | S1 | S2 | S3 | S4 | S5 | S6 |
|----------|:--:|:--:|:--:|:--:|:--:|:--:|
| Alignment | Single-stage | Single-stage | **Two-stage QKV** | Single-stage | Single-stage | **Two-stage QKV** |
| Residual connection | Tidak | Tidak | Tidak | Tidak | **Ya** | **Ya** |
| Seq. reduction | Avg pooling | Avg pooling | Avg pooling | Avg pooling | **SummaryAttn** | **SummaryAttn** |
| Fusion | Feature-level (λF) | Feature-level (λF) | Feature-level (λF) | **Dual Branch** | Feature-level (λF) | **Dual Branch** |
| VA features (64-d) | Tidak | **Ya** | Tidak | Tidak | Tidak | **Ya** |
| Region source | Faster R-CNN | **Ink-based** | **Ink-based** | **Ink-based** | **Ink-based** | Ink-based |
| Optimizer | Adam | Adam | Adam | Adam | Adam | **AdamW** |
| Jumlah region | m=2 | k=36 | k=36 | k=36 | k=36 | k=36 |
| Cross-modal gating | Sigmoid elem-wise | Sigmoid elem-wise | **L2-norm cosine** | Sigmoid elem-wise | Sigmoid elem-wise | **L2-norm cosine** |
| Output fusion | Single C (avg pool) | Single C (avg pool) | **(C_img, C_txt)** avg pool | Single C (avg pool) | Single C **(SummaryAttn)** | **(C_img, C_txt)** SummaryAttn |

---

## Tahap B1 — Aktivasi Environment

```powershell
venv\Scripts\activate
```

---

## Tahap B2 — Prasyarat Data

### B2.1 Region Features (Bottom/ — ink-based, k=36)

Skenario 2–5 menggunakan folder `Dataset/Bottom/` yang sama dengan Full Model.
Jika folder ini **sudah ada** (dari Full Model pipeline), lewati tahap ini.

```powershell
# Cek apakah Bottom/ sudah ada
python -c "
from pathlib import Path
files = list(Path('Dataset/Bottom/Images/train').rglob('*.npz'))
print(f'Total .npz train: {len(files)}')
if files:
    import numpy as np
    d = np.load(files[0])
    print('features.shape:', d['features'].shape)  # Harus: (36, 2048)
"
```

Jika belum ada, jalankan ekstraksi dari `Docs/Instructions.md` Tahap 4:

```powershell
python extract_regions.py --dataset_dir "./Dataset" --backbone resnet50 --k 36 `
  --min_area 350 --dilate 7 --close_iter 2 --open_iter 0 --merge_iou 0.25 `
  --binarize adaptive --viz --viz_samples 20 --viz_masks --overwrite
```

### B2.2 VA Features (untuk Skenario 2 saja)

Skenario 2 membutuhkan file `Dataset/VA/va_train.csv` dan `Dataset/VA/va_test.csv`
yang dihasilkan oleh `extract_va.py`.

```powershell
# Cek apakah VA sudah ada
Test-Path "Dataset/VA/va_train.csv"
Test-Path "Dataset/VA/va_test.csv"
```

Jika belum ada, jalankan dari `Docs/Instructions.md` Tahap 5 dan 6:

```powershell
# Tahap 5: Train VA regressor (EmoBank)
python train_va_regressor.py --epochs 10 --batch_size 16 --loss_type ccc_mse --ccc_weight 0.5

# Tahap 6: Ekstraksi VA features dari dataset KIDO
python extract_va.py --dataset_dir "./Dataset" --va_model_dir "./Dataset/Checkpoints/va_regressor"
```

Verifikasi VA:

```powershell
python -c "
import pandas as pd
df_train = pd.read_csv('Dataset/VA/va_train.csv')
df_test  = pd.read_csv('Dataset/VA/va_test.csv')
print(f'VA train: {len(df_train)} sampel, kolom: {list(df_train.columns)}')
print(f'VA test : {len(df_test)} sampel')
print(df_train.head(3))
"
```

---

## Tahap B3 — Sanity Check Forward Pass (Opsional)

Verifikasi semua skenario dapat melakukan forward pass sebelum training penuh.

```powershell
python -c "
import torch
from transformers import BertModel
import torchvision
from itin_model_ablation import AblationConfig, ITINAblationClassifier

bert = BertModel.from_pretrained('bert-base-uncased')
rn18 = torchvision.models.resnet18(weights='DEFAULT')
B, m, T = 2, 36, 100

scenarios = [
    (2, dict(use_va=True,  use_two_stage=False, use_dual_branch=False, use_residual_summary=False)),
    (3, dict(use_va=False, use_two_stage=True,  use_dual_branch=False, use_residual_summary=False)),
    (4, dict(use_va=False, use_two_stage=False, use_dual_branch=True,  use_residual_summary=False)),
    (5, dict(use_va=False, use_two_stage=False, use_dual_branch=False, use_residual_summary=True)),
]

for snum, flags in scenarios:
    cfg   = AblationConfig(img_dim=2048, embed_size=1024, num_classes=2, **flags)
    model = ITINAblationClassifier(cfg, bert, rn18).eval()
    with torch.no_grad():
        out = model(
            torch.randn(B, m, 2048),
            torch.randint(0, 30000, (B, T)),
            torch.ones(B, T, dtype=torch.long),
            torch.randn(B, 3, 224, 224),
            torch.randn(B, 2) if flags['use_va'] else None,
        )
    assert out.shape == (B, 2)
    tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Skenario {snum} OK: logits={tuple(out.shape)}, trainable={tp:,}')

print('Semua forward pass OK!')
"
```

---

## Tahap B4 — Training

Semua skenario menggunakan hyperparameter yang sama untuk perbandingan yang fair.
Hanya argumen `--scenario` yang berbeda.

### B4.1 Hyperparameter Bersama

| Parameter | Nilai | Keterangan |
|-----------|-------|-----------|
| `--epochs` | **20** | Konsisten dengan S1 dan Full Model |
| `--batch_size` | 16 | Disesuaikan VRAM 4 GB |
| `--lr` | 1e-3 | Adam — sesuai paper Zhu §IV.B |
| `--weight_decay` | 1e-5 | Sesuai paper Zhu §IV.B |
| `--m_regions` | **36** | k=36 sesuai `Bottom/` ink-based |
| `--img_dim` | 2048 | ResNet50 output dim |
| `--lam` | 0.2 | Bobot λ feature-level fusion (paper Fig. 6) |
| `--k_proj` | 256 | Dimensi proyeksi affinity matrix |
| `--val_ratio` | 0.111 | Mendekati split 8:1:1 |
| `--freeze_bert` | True | Sesuai setting Full Model |
| `--dropout` | 0.1 | Sesuai paper Zhu §IV.B |
| `--max_grad_norm` | 1.0 | Gradient clipping |
| `--seed` | 42 | Reproducibility |
| `--region_source` | `inkbbox` | Baca dari `Bottom/` (default) |
| Optimizer | Adam | Konsisten dengan S1 (bukan AdamW) |
| LR Scheduler | StepLR γ=0.1 step=10 | Sesuai paper Zhu §IV.B |
| Evaluasi akhir | **TEST SET** | Konsisten dengan S1 |

---

### B4.2 Skenario 2 — + VA Features

Menambahkan fitur valence-arousal (64-d) dari VA regressor ke dalam pipeline ITIN baseline.

**Prasyarat:** `Dataset/VA/va_train.csv` dan `va_test.csv` harus ada (lihat B2.2).

```powershell
python train_itin_ablation.py --scenario 2 --dataset_dir "./Dataset" `
  --epochs 29 --batch_size 16 --lr 1e-4 --weight_decay 1e-5 `
  --m_regions 36 --img_dim 2048 --lam 0.2 --k_proj 256 `
  --val_ratio 0.15 --freeze_bert --dropout 0.2 --max_grad_norm 1.0 `
  --seed 42
```

Output:
- Checkpoint : `Dataset/Checkpoints/itin_s2_best.pt`
- Results    : `Dataset/Results_Skenario_2/`

---

### B4.3 Skenario 3 — + Two-Stage Attention

Mengganti single-stage affinity matrix dengan two-stage QKV cross-attention.
Sequence reduction tetap menggunakan average pooling (agar tidak tumpang tindih dengan S5).

```powershell
python train_itin_ablation.py --scenario 3 --dataset_dir "./Dataset" `
  --epochs 29 --batch_size 16 --lr 1e-4 --weight_decay 1e-5 `
  --m_regions 36 --img_dim 2048 --lam 0.2 --k_proj 256 `
  --val_ratio 0.15 --freeze_bert --dropout 0.2 --max_grad_norm 1.0 `
  --seed 42
```

Output:
- Checkpoint : `Dataset/Checkpoints/itin_s3_best.pt`
- Results    : `Dataset/Results_Skenario_3/`

---

### B4.4 Skenario 4 — + Dual Branch (Logit-Level Fusion)

Mengganti feature-level fusion (λF1+(1-λ)F2) dengan logit-level dual branch
(0.7 × logits_img + 0.3 × logits_txt).

```powershell
python train_itin_ablation.py --scenario 4 --dataset_dir "./Dataset" `
  --epochs 29 --batch_size 16 --lr 1e-4 --weight_decay 1e-5 `
  --m_regions 36 --img_dim 2048 --lam 0.2 --k_proj 256 `
  --val_ratio 0.15 --freeze_bert --dropout 0.2 --max_grad_norm 1.0 `
  --seed 42
```

> Bobot dual branch dikontrol `--w_img 0.7 --w_txt 0.3` (sudah default).

Output:
- Checkpoint : `Dataset/Checkpoints/itin_s4_best.pt`
- Results    : `Dataset/Results_Skenario_4/`

---

### B4.5 Skenario 5 — + Residual + SummaryAttn

Menambahkan residual connection pada output fusion dan mengganti average pooling
dengan SummaryAttn untuk sequence reduction.

```powershell
python train_itin_ablation.py --scenario 5 --dataset_dir "./Dataset" `
  --epochs 29 --batch_size 16 --lr 1e-4 --weight_decay 1e-5 `
  --m_regions 36 --img_dim 2048 --lam 0.2 --k_proj 256 `
  --val_ratio 0.15 --freeze_bert --dropout 0.2 --max_grad_norm 1.0 `
  --seed 42
```

Output:
- Checkpoint : `Dataset/Checkpoints/itin_s5_best.pt`
- Results    : `Dataset/Results_Skenario_5/`

---

### B4.6 Menjalankan Semua Skenario Secara Berurutan

```powershell
# Jalankan S2–S5 satu per satu (total ±4–6 jam RTX 3050)
foreach ($s in 2, 3, 4, 5) {
    Write-Host "=== Memulai Skenario $s ===" -ForegroundColor Cyan
    python train_itin_ablation.py --scenario $s --dataset_dir "./Dataset" `
      --epochs 29 --batch_size 16 --lr 1e-4 --weight_decay 1e-5 `
      --m_regions 36 --img_dim 2048 --lam 0.2 --k_proj 256 `
      --val_ratio 0.15 --freeze_bert --dropout 0.2 --max_grad_norm 1.0 `
      --seed 42
    Write-Host "=== Skenario $s selesai ===" -ForegroundColor Green
}
```

### B4.7 Estimasi Waktu Training

| Hardware | Per Skenario | Total S2–S5 |
|----------|-------------|------------|
| RTX 3050 (4 GB) | 60–90 menit | 4–6 jam |
| CPU only | 8–12 jam | 32–48 jam |

---

## Tahap B5 — Verifikasi Hasil

### B5.1 Cek Semua Checkpoint Ada

```powershell
2, 3, 4, 5 | ForEach-Object {
    $exists = Test-Path "Dataset/Checkpoints/itin_s${_}_best.pt"
    Write-Host "Skenario ${_}: itin_s${_}_best.pt -> $exists"
}
```

### B5.2 Tampilkan Classification Report per Skenario

```powershell
1, 2, 3, 4, 5 | ForEach-Object {
    $dir = if ($_ -eq 1) { "Results_Baseline" } else { "Results_Skenario_$_" }
    $path = "Dataset/$dir/classification_report.txt"
    if (Test-Path $path) {
        Write-Host "`n=== Skenario $_ ===" -ForegroundColor Cyan
        Select-String "Accuracy|F1.*Macro|ECE" $path
    } else {
        Write-Host "Skenario $_: BELUM ADA ($path)" -ForegroundColor Red
    }
}
```

### B5.3 Perbandingan Akurasi Semua Skenario

```powershell
Write-Host "=== PERBANDINGAN ABLATION STUDY ===" -ForegroundColor Yellow
Write-Host "S1 (Baseline):" -NoNewline
Select-String "Accuracy" "Dataset/Results_Baseline/classification_report.txt" | Select-Object -First 1

foreach ($s in 2, 3, 4, 5) {
    Write-Host "S$s ($(
        switch($s) {
            2 { '+VA' }; 3 { '+2Stage' }; 4 { '+DualBranch' }; 5 { '+Res+SumAttn' }
        }
    )):" -NoNewline
    $path = "Dataset/Results_Skenario_$s/classification_report.txt"
    if (Test-Path $path) { Select-String "Accuracy" $path | Select-Object -First 1 }
    else { Write-Host " BELUM ADA" -ForegroundColor Red }
}

Write-Host "S6 (Full Model):" -NoNewline
Select-String "Accuracy" "Dataset/Results/classification_report.txt" | Select-Object -First 1
```

### B5.4 Ekspektasi Urutan Performa

Urutan akurasi yang diharapkan (dari rendah ke tinggi):

```
S1 (Baseline) < S2/S3/S4/S5 (masing-masing +1 komponen) < S6 (Full Model)
```

Jika skenario tertentu lebih tinggi dari Full Model, kemungkinan ada bug implementasi.

---

## Output yang Dihasilkan

```
Dataset/
├── Bottom/
│   └── Images/{train,test}/<Class>/*.npz   ← region features (k=36, 2048-d)
├── VA/
│   ├── va_train.csv                         ← dibutuhkan Skenario 2
│   └── va_test.csv
├── Checkpoints/
│   ├── itin_s2_best.pt                      ← Skenario 2 best checkpoint
│   ├── itin_s3_best.pt                      ← Skenario 3 best checkpoint
│   ├── itin_s4_best.pt                      ← Skenario 4 best checkpoint
│   └── itin_s5_best.pt                      ← Skenario 5 best checkpoint
├── Results_Skenario_2/
│   ├── training_curves.png/.md
│   ├── confusion_matrix.png/.md
│   ├── classification_report.txt
│   ├── roc_curve.png/.md
│   ├── pr_curve.png/.md
│   ├── per_class_metrics.png/.md
│   ├── calibration_curve.png/.md
│   ├── calibration_bars.png/.md
│   └── error_gallery/
├── Results_Skenario_3/   ← struktur sama
├── Results_Skenario_4/   ← struktur sama
└── Results_Skenario_5/   ← struktur sama
```

---

## Referensi File

| File | Fungsi |
|------|--------|
| `itin_model_ablation.py` | Model terkonfigurasi untuk S2–S5 |
| `train_itin_ablation.py` | Script training terpadu S2–S5 |
| `itin_model_baseline.py` | Model Skenario 1 (Baseline) |
| `train_itin_baseline.py` | Script training Skenario 1 |
| `itin_model.py` | Model Full Model (Skenario 6) |
| `train_itin.py` | Script training Full Model |
| `extract_regions.py` | Ekstraksi region ink-based → `Bottom/` |
| `extract_va.py` | Ekstraksi VA features → `Dataset/VA/` |
