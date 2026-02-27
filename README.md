# 🧠 ITIN Multimodal Emotion Classifier

Sistem klasifikasi emosi multimodal dari **coretan anak** menggunakan pendekatan **ITIN (Image-Text Interaction Network)**. Model ini menggabungkan fitur visual (gambar coretan) dan fitur tekstual (deskripsi) melalui cross-modal gated fusion untuk memprediksi emosi **Happiness** atau **Sadness**.

---

## ✨ Fitur Utama

- **Multimodal Fusion** — Menggabungkan gambar dan teks menggunakan Cross-Modal QKV Attention + Adaptive Gating
- **Ink-Based Region Detection** — Mendeteksi region coretan menggunakan OpenCV (bukan object detector COCO)
- **Valence-Arousal (VA)** — Memperkaya representasi emosi melalui prediksi VA dari teks
- **Dual-Branch Classifier** — Klasifikasi akhir menggunakan dua branch (Image 70% + Text 30%)
- **FastAPI Web Interface** — Antarmuka web untuk prediksi real-time via browser
- **Visualisasi Lengkap** — Training curves, confusion matrix, ROC/PR curves, error gallery, dll.

---

## 🏗️ Arsitektur

```
Input Gambar ──► Ink Detection (OpenCV) ──► Bounding Boxes ──► ResNet50 ──► Region Features [K, 2048]
                                                                              │
                                                                              ▼
                                                                     EncoderImagePrecomp
                                                                        [B, K, 1024]
                                                                              │
Input Teks ───► BERT ──► BiGRU ──► Text Tokens [B, T, 1024] ◄────────────────┤
                                                                              │
                                                              Cross-Modal Gated Fusion
                                                                     │              │
                                                              Fused Image     Fused Text
                                                                     │              │
Input Teks ───► VA Regressor ──► [Valence, Arousal] ─────►   Branch A (0.7)  Branch B (0.3)
                                                                     │              │
Input Gambar ──► ResNet18 Global ──► [B, 512] ──────────►     Weighted Sum ◄────────┘
                                                                     │
                                                              🎯 Happiness / Sadness
```

Untuk arsitektur detail dengan diagram Mermaid, lihat [`Docs/Architecture.md`](Docs/Architecture.md).

---

## 📁 Struktur Proyek

```
Program/
├── extract_regions.py      # Stage 1: Ekstraksi region features (ink-bbox + ResNet50)
├── train_va_regressor.py   # Stage 2: Training VA regressor (EmoBank dataset)
├── extract_va.py           # Stage 3: Ekstraksi fitur VA dari teks dataset
├── train_itin.py           # Stage 4: Training model ITIN classifier
├── predict.py              # Stage 5: Prediksi emosi (single/batch)
├── itin_model.py           # Definisi arsitektur model ITIN
├── main.py                 # FastAPI server untuk web interface
├── requirements.txt        # Daftar dependensi Python
├── templates/
│   └── index.html          # Halaman web UI untuk prediksi
├── Dataset/
│   ├── Images/             # Gambar coretan (train/test per kelas)
│   ├── Texts/              # CSV teks deskripsi (Emotion_Train/Test.csv)
│   ├── Bottom/             # Fitur region .npz hasil ekstraksi
│   ├── VA/                 # Hasil prediksi VA (va_train.csv, va_test.csv)
│   ├── Checkpoints/        # Model checkpoint (itin_best.pt, va_regressor/)
│   ├── Results/            # Hasil evaluasi dan visualisasi training
│   └── Predict/            # Input & output prediksi
├── Docs/                   # Dokumentasi arsitektur dan model
└── Reports/                # Laporan hasil training
```

---

## 🚀 Quick Start

### 1. Buat & Aktivasi Virtual Environment

```powershell
python -m venv venv
venv\Scripts\activate
```

### 2. Install PyTorch (CUDA 11.8)

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

---

## 📋 Pipeline End-to-End

Pipeline terdiri dari 5 stage berurutan:

### Stage 1 — Ekstraksi Region Features

Mendeteksi region coretan (ink blobs) dan mengekstrak fitur ResNet50 per region.

```powershell
python extract_regions.py --dataset_dir "./Dataset" --backbone resnet50 --k 36 `
  --min_area 350 --dilate 7 --close_iter 2 --open_iter 0 --merge_iou 0.25 `
  --binarize adaptive --viz --viz_samples 20 --viz_masks --overwrite
```

### Stage 2 — Training VA Regressor

Melatih model Valence-Arousal regressor menggunakan dataset EmoBank.

```powershell
python train_va_regressor.py --epochs 10 --batch_size 16 --loss_type ccc_mse --ccc_weight 0.5
```

### Stage 3 — Ekstraksi Fitur VA

Mengekstrak nilai Valence-Arousal dari teks dataset menggunakan VA regressor yang sudah dilatih.

```powershell
python extract_va.py --dataset_dir "./Dataset" --va_model_dir "./Dataset/Checkpoints/va_regressor"
```

### Stage 4 — Training ITIN Model

Melatih model ITIN multimodal classifier.

```powershell
# Baseline
python train_itin.py --epochs 20 --batch_size 16 --use_va `
  --k_regions 36 --img_dim 2048 --feature_mode bbox `
  --error_gallery_max 16 --error_gallery_cols 4

# Fine-tuning (direkomendasikan)
python train_itin.py --epochs 30 --batch_size 16 --lr 3e-4 --weight_decay 1e-4 `
  --dropout 0.2 --val_ratio 0.2 --freeze_bert --use_va `
  --k_regions 36 --img_dim 2048 --feature_mode bbox `
  --error_gallery_max 16 --error_gallery_cols 4
```

### Stage 5 — Prediksi

Memprediksi emosi dari gambar + teks baru.

```powershell
python predict.py --viz --viz_dir "./Dataset/Predict/Visuals" --viz_samples 12 `
  --va_model_dir "./Dataset/Checkpoints/va_regressor" --va_stats "./Dataset/VA/va_summary.json" `
  --backbone resnet50 --k 36
```

---

## 🌐 Web Interface (FastAPI)

### Menjalankan Server

```powershell
uvicorn main:app --reload --host 0.0.0.0 --port 8000
# atau
python main.py
```

### Endpoint

| Endpoint | Method | Deskripsi |
|----------|--------|-----------|
| `/` | GET | Web UI (halaman utama) |
| `/docs` | GET | Swagger UI (interaktif) |
| `/health` | GET | Health check |
| `/predict` | POST | Prediksi emosi dari image + text |

### Contoh Request

```powershell
curl -X POST "http://localhost:8000/predict" `
  -F "image=@./Dataset/Predict/Images/1.png" `
  -F "text=I feel so happy today"
```

### Contoh Response

```json
{
  "prediction": "Happy",
  "confidence": 0.8523,
  "probabilities": {
    "Happy": 0.8523,
    "Sad": 0.0712,
    "Angry": 0.0401,
    "Neutral": 0.0364
  },
  "inference_time_s": 1.234,
  "va": {
    "valence": 0.7123,
    "arousal": 0.3456
  },
  "va_emotion_8": "Happy"
}
```

---

## ⚙️ Hyperparameters

| Parameter | Nilai | Deskripsi |
|-----------|-------|-----------|
| `k` | 36 | Jumlah region per image |
| `img_dim` | 2048 | Dimensi fitur ResNet50 |
| `embed_size` | 1024 | Dimensi shared embedding |
| `hidden_dim` | 1024 | Hidden size BiGRU |
| `w_img_branch` | 0.7 | Bobot branch image |
| `w_txt_branch` | 0.3 | Bobot branch text |
| `va_proj_dim` | 64 | Dimensi proyeksi VA |

---

## 🛠️ Tech Stack

| Komponen | Teknologi |
|----------|-----------|
| Deep Learning | PyTorch, CUDA 11.8 |
| NLP | HuggingFace Transformers (BERT, RoBERTa) |
| Computer Vision | OpenCV, torchvision (ResNet50/18) |
| VA Regression | EmoBank dataset |
| Web Server | FastAPI, Uvicorn, Jinja2 |
| Evaluasi | scikit-learn, matplotlib, seaborn |

---

## 📚 Dokumentasi

Dokumentasi detail tersedia di folder `Docs/`:

| Dokumen | Deskripsi |
|---------|-----------|
| [Architecture.md](Docs/Architecture.md) | Arsitektur sistem secara keseluruhan |
| [Model_FeatureExtractor.md](Docs/Model_FeatureExtractor.md) | Detail ink-bbox detection + ResNet |
| [Model_VARegressor.md](Docs/Model_VARegressor.md) | Detail VA regressor |
| [Model_ITINClassifier.md](Docs/Model_ITINClassifier.md) | Detail cross-modal fusion |
| [Model_Prediction.md](Docs/Model_Prediction.md) | Pipeline prediksi |
| [Mathematical_Formulas.md](Docs/Mathematical_Formulas.md) | Rumus matematis yang digunakan |
| [Instructions.md](Docs/Instructions.md) | Instruksi lengkap menjalankan pipeline |

---

## 📝 Requirements

- **Python** 3.9+
- **CUDA** 11.8 (untuk GPU acceleration)
- **GPU** dengan VRAM minimal 4 GB (direkomendasikan)

Lihat [`requirements.txt`](requirements.txt) untuk daftar lengkap dependensi.

---

## 📄 Lisensi

Proyek ini dibuat sebagai bagian dari Tugas Akhir (Skripsi).
