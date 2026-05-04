# Ablation Study — Skenario 1 (Baseline)
# ITIN Klasik (Zhu et al., 2022)

Dokumen ini berisi instruksi lengkap untuk menjalankan **Skenario 1 (Baseline)** dari
ablation study (Tabel 3.12 BAB 3). Pipeline ini harus dijalankan **terpisah dan tidak
mengganggu** pipeline Full Model (Skenario 6).

Referensi arsitektur: `Docs/Plan_Ablation_Skenario_1_Baseline.md`

Catatan PowerShell: gunakan backtick `` ` `` di akhir baris jika ingin multi-line.

---

## Catatan Penting: Jumlah Epoch

Paper Zhu et al. (2022) menggunakan **10 epoch** pada dataset MVSA-Single (~15.000 sampel).
KIDO memiliki sekitar 9.200 sampel train. Agar perbandingan dengan skenario lain pada
ablation study **fair dan model sempat konvergen**, semua skenario ablation dilatih dengan
**20 epoch** (konsisten dengan training standard Full Model di `Instructions.md`).

> Jika ingin mereplikasi paper secara ketat, gunakan `--epochs 10`.
> Untuk ablation study skripsi ini, gunakan `--epochs 20` (default).

---

## Persiapan: Backup Full Model (Opsional tapi Disarankan)

```powershell
# Backup checkpoint Full Model sebelum mulai
copy Dataset\Checkpoints\itin_best.pt Dataset\Checkpoints\itin_best_FULLMODEL_backup.pt
copy Dataset\Results\classification_report.txt `
  Dataset\Results\classification_report_FULLMODEL_backup.txt
```

---

## Tahap A1 — Aktivasi Environment

```powershell
venv\Scripts\activate
```

---

## Tahap A2 — Ekstraksi Region Features (Faster R-CNN + ResNet101, m=2)

Mendeteksi region gambar menggunakan Faster R-CNN + ResNet101 FPN (torchvision).
Output disimpan di `Dataset/Bottom_Baseline/` agar tidak menimpa hasil Full Model.

**Perbedaan dari Full Model:** ink-based OpenCV (k=36) → Faster R-CNN ResNet101 (m=2).

```powershell
python extract_regions_baseline.py --dataset_dir "./Dataset" `
  --out_dir "./Dataset/Bottom_Baseline" --m 2 `
  --score_thresh 0.05 --nms_thresh 0.5 `
  --viz --viz_samples 20 --overwrite
```

### Verifikasi Output

```powershell
python -c "
import numpy as np; from pathlib import Path
files = list(Path('Dataset/Bottom_Baseline/Images/train').rglob('*.npz'))
print(f'Total .npz train: {len(files)}')
if files:
    d = np.load(files[0])
    print('features.shape:', d['features'].shape)  # Harus: (2, 2048)
    print('boxes.shape   :', d['boxes'].shape)      # Harus: (2, 4)
"
```

### Estimasi Waktu

| Hardware | Estimasi |
|----------|---------|
| RTX 3050 (4 GB) | 90–120 menit (10.860 gambar × ~0.5 detik) |
| CPU only | 4–6 jam |

---

## Tahap A3 — Sanity Check Forward Pass (Opsional)

Jalankan sebelum training penuh untuk memastikan arsitektur baseline valid.

```powershell
python -c "
import torch
from transformers import BertModel
import torchvision
from itin_model_baseline import ITINBaselineConfig, ITINBaselineClassifier

bert = BertModel.from_pretrained('bert-base-uncased')
rn18 = torchvision.models.resnet18(weights='DEFAULT')
cfg = ITINBaselineConfig(img_dim=2048, embed_size=1024, num_classes=2, lam=0.2)
model = ITINBaselineClassifier(cfg, bert, rn18)

B, m, T = 2, 2, 100
out = model(
    torch.randn(B, m, 2048),
    torch.randint(0, 30000, (B, T)),
    torch.ones(B, T, dtype=torch.long),
    torch.randn(B, 3, 224, 224)
)
assert out.shape == (B, 2), f'Expected [{B},2], got {out.shape}'
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('Forward pass OK! logits.shape =', out.shape)
print(f'Trainable params: {trainable:,}')
assert not hasattr(model, 'va_proj') or model.va_proj is None, 'VA seharusnya tidak ada!'
print('VA check OK: va_proj tidak ada di baseline model.')
"
```

---

## Tahap A4 — Training Baseline

### A4.1 Perintah Training (20 Epoch — Default Ablation Study)

```powershell
python train_itin_baseline.py --dataset_dir "./Dataset" `
  --epochs 20 --batch_size 16 --lr 1e-3 --weight_decay 1e-5 `
  --m_regions 2 --img_dim 2048 --lam 0.2 --k_proj 256 `
  --val_ratio 0.111 --freeze_bert --dropout 0.1 --max_grad_norm 1.0 `
  --seed 42
```

### A4.2 Ringkasan Hyperparameter Baseline

| Parameter | Nilai | Sumber |
|-----------|-------|--------|
| `--epochs` | **20** | Fair comparison ablation (paper: 10 untuk MVSA-Single) |
| `--batch_size` | 16 | Zhu §IV.B (disesuaikan VRAM 4 GB) |
| `--lr` | 1e-3 | Zhu §IV.B |
| `--weight_decay` | 1e-5 | Zhu §IV.B |
| `--m_regions` | 2 | Zhu Fig. 5 (hyperparameter optimal) |
| `--img_dim` | 2048 | ResNet101 output dim |
| `--lam` | 0.2 | Zhu Fig. 6 (hyperparameter optimal) |
| `--k_proj` | 256 | Dimensi proyeksi affinity matrix |
| `--val_ratio` | 0.111 | Mendekati split 8:1:1 paper (KIDO bawaan 85:15) |
| `--freeze_bert` | True | Sesuai setting Full Model |
| `--dropout` | 0.1 | Zhu §IV.B |
| Optimizer | Adam | Zhu §IV.B (bukan AdamW) |
| LR Scheduler | StepLR γ=0.1 step=10 | Zhu §IV.B |
| `--max_grad_norm` | **1.0** | Gradient clipping — mencegah NaN loss (ResNet101 features tidak di-L2-normalize) |
| `--seed` | **42** | Random seed untuk reproducibility (train/val split + inisialisasi bobot) |
| `--region_source` | `fasterrcnn` | Sumber region: `fasterrcnn` = `Bottom_Baseline/`, `inkbbox` = `Bottom/` |
| Evaluasi akhir | TEST SET | Permintaan penelitian |

### A4.3 Perbedaan Kunci dari Full Model

| Aspek | Baseline (Skenario 1) | Full Model (Skenario 6) |
|-------|-----------------------|------------------------|
| File model | `itin_model_baseline.py` | `itin_model.py` |
| Region detector | Faster R-CNN + ResNet101 | Ink-based OpenCV + ResNet50 |
| Jumlah region | m=2 | k=36 |
| Alignment | Single-stage affinity (Eq. 5-7) | Two-stage QKV attention |
| Gating | Element-wise sigmoid (Eq. 8) | L2-norm dot product |
| Residual fusion | **TIDAK ADA** | Ada (modifikasi orisinal) |
| Sequence reduction | Average pooling | SummaryAttn |
| Final fusion | Feature-level λF1+(1-λ)F2 | Logit-level 0.7/0.3 |
| VA features | **DINONAKTIFKAN** | Aktif (64-d projection) |
| Optimizer | **Adam** | AdamW |
| Checkpoint | `itin_baseline_best.pt` | `itin_best.pt` |
| Results dir | `Results_Baseline/` | `Results/` |
| Final eval | **TEST SET** | Validation set |

### A4.4 Estimasi Waktu Training

| Hardware | Estimasi |
|----------|---------|
| RTX 3050 (4 GB) | 60–90 menit (20 epoch, ~9.200 train sampel) |
| CPU only | 8–12 jam |

### A4.5 Varian: Region Ink-Based (`--region_source inkbbox`)

Gunakan opsi ini jika ingin mengganti sumber region dari Faster R-CNN (`Bottom_Baseline/`)
ke ink-based OpenCV (`Bottom/`) — folder yang sama dengan Full Model (Skenario 6).

**Prasyarat:** Folder `Dataset/Bottom/` harus sudah ada. Jalankan Tahap 4 di
`Docs/Instructions.md` (Full Model pipeline) terlebih dahulu jika belum.

```powershell
python train_itin_baseline.py --dataset_dir "./Dataset" `
  --epochs 20 --batch_size 16 --lr 1e-3 --weight_decay 1e-5 `
  --m_regions 36 --img_dim 2048 --lam 0.2 --k_proj 256 `
  --val_ratio 0.111 --freeze_bert --dropout 0.1 --max_grad_norm 1.0 `
  --seed 42 --region_source inkbbox
```

> **Catatan `--m_regions`:** `Bottom/` menyimpan k=36 region per gambar. Sesuaikan
> `--m_regions` dengan jumlah region yang ingin digunakan (36 = pakai semua, 2 = pakai 2 pertama).

| Argumen | Nilai inkbbox | Keterangan |
|---------|--------------|------------|
| `--region_source` | `inkbbox` | Baca dari `Bottom/` |
| `--m_regions` | `36` | Sesuai k=36 dari Full Model |
| Sumber .npz | `Dataset/Bottom/Images/` | Sama dengan Full Model |

---

## Tahap A5 — Verifikasi Hasil

### A5.1 Cek Output Ada

```powershell
# Cek classification report ada
Test-Path "Dataset/Results_Baseline/classification_report.txt"

# Cek checkpoint baseline ada
Test-Path "Dataset/Checkpoints/itin_baseline_best.pt"

# Cek VA scatter TIDAK ada (validasi VA dinonaktifkan)
Test-Path "Dataset/Results_Baseline/va_scatter.png"  # Harus: False
```

### A5.2 Tampilkan Ringkasan Hasil

```powershell
Get-Content "Dataset/Results_Baseline/classification_report.txt"
```

### A5.3 Cek Akurasi Baseline < Full Model

Baseline (Skenario 1) diharapkan memiliki akurasi **lebih rendah** dari Full Model (Skenario 6).
Jika baseline lebih tinggi, kemungkinan ada bug di implementasi salah satu skenario.

```powershell
# Bandingkan dua report sekaligus
Write-Host "=== BASELINE ===" -ForegroundColor Yellow
Select-String "Accuracy" "Dataset/Results_Baseline/classification_report.txt"

Write-Host "=== FULL MODEL ===" -ForegroundColor Green
Select-String "Accuracy" "Dataset/Results/classification_report.txt"
```

---

## Output yang Dihasilkan

```
Dataset/
├── Bottom_Baseline/
│   └── Images/{train,test}/<Class>/*.npz   ← region features (m=2, 2048-d)
├── Checkpoints/
│   └── itin_baseline_best.pt               ← best checkpoint (dipilih dari val_acc)
└── Results_Baseline/
    ├── training_curves.png/.md
    ├── confusion_matrix.png/.md
    ├── classification_report.txt
    ├── roc_curve.png/.md
    ├── pr_curve.png/.md
    ├── per_class_metrics.png/.md
    ├── calibration_curve.png/.md
    ├── calibration_bars.png/.md
    └── error_gallery/
        ├── error_gallery_grid.png
        └── error_gallery.md
```

> **Catatan:** Tidak ada `va_scatter.png` di `Results_Baseline/` karena VA dinonaktifkan di Skenario 1.
