# 📘 Dokumentasi Kode — ITIN Multimodal Emotion Classifier

> **Proyek Penelitian Tugas Akhir**
> Klasifikasi Emosi dari Coretan Anak Menggunakan Pendekatan *Image-Text Interaction Network* (ITIN) Multimodal

---

## Daftar Isi

1. [Gambaran Umum Sistem](#1-gambaran-umum-sistem)
2. [Struktur Proyek & Dependensi](#2-struktur-proyek--dependensi)
3. [Tahap 1 — Ekstraksi Region Features (`extract_regions.py`)](#3-tahap-1--ekstraksi-region-features-extract_regionspy)
4. [Tahap 2 — Training VA Regressor (`train_va_regressor.py`)](#4-tahap-2--training-va-regressor-train_va_regressorpy)
5. [Tahap 3 — Ekstraksi Fitur VA (`extract_va.py`)](#5-tahap-3--ekstraksi-fitur-va-extract_vapy)
6. [Definisi Arsitektur Model (`itin_model.py`)](#6-definisi-arsitektur-model-itin_modelpy)
7. [Tahap 4 — Training Model ITIN (`train_itin.py`)](#7-tahap-4--training-model-itin-train_itinpy)
8. [Tahap 5 — Prediksi (`predict.py`)](#8-tahap-5--prediksi-predictpy)
9. [Web Interface — FastAPI Server (`main.py`)](#9-web-interface--fastapi-server-mainpy)
10. [Diagram Alur Pipeline End-to-End](#10-diagram-alur-pipeline-end-to-end)
11. [Ringkasan Komponen & Formula Kunci](#11-ringkasan-komponen--formula-kunci)

---

## 1. Gambaran Umum Sistem

Sistem ini mengimplementasikan klasifikasi emosi multimodal yang menggabungkan **gambar coretan anak** dan **teks deskripsi** untuk memprediksi emosi (**Happiness** / **Sadness**). Pendekatan yang digunakan diadaptasi dari arsitektur **ITIN (Image-Text Interaction Network)** dengan beberapa modifikasi:

| Komponen | Referensi ITIN (Zhu et al., 2022) | Implementasi Penelitian Ini |
|---|---|---|
| Object Detection | Faster R-CNN (pretrained COCO) | **Ink-Based Bounding Box Detection** (OpenCV) |
| Region Feature Extractor | ResNet-101 | **ResNet-50** (2048-d) |
| Text Encoder | BERT + BiGRU | **BERT-base-uncased + BiGRU** |
| Cross-Modal Fusion | QKV Attention + Gating | **QKV Attention + Adaptive Gating** (dual-pass) |
| Classifier | Single Branch | **Weighted Logit Fusion** (Image 70% + Text 30%) |
| Tambahan | — | **Valence-Arousal (VA) Features** dari VA Regressor |
| Global Image | — | **ResNet-18** untuk fitur gambar global |

### Pipeline 5 Tahap

```
Tahap 1: extract_regions.py    → Ekstraksi fitur visual region (ink-bbox + ResNet50)
Tahap 2: train_va_regressor.py → Training VA regressor pada dataset EmoBank
Tahap 3: extract_va.py         → Prediksi VA untuk seluruh teks dataset
Tahap 4: train_itin.py         → Training model ITIN multimodal classifier
Tahap 5: predict.py / main.py  → Prediksi emosi pada data baru
```

---

## 2. Struktur Proyek & Dependensi

### Struktur Folder

```
Program/
├── extract_regions.py        # Tahap 1: Ekstraksi region features
├── train_va_regressor.py     # Tahap 2: Training VA regressor
├── extract_va.py             # Tahap 3: Prediksi VA untuk dataset
├── itin_model.py             # Definisi arsitektur model ITIN
├── train_itin.py             # Tahap 4: Training ITIN classifier
├── predict.py                # Tahap 5: Prediksi (CLI)
├── main.py                   # FastAPI server (Web Interface)
├── requirements.txt          # Dependensi Python
├── templates/
│   └── index.html            # Halaman web UI
├── Dataset/
│   ├── Images/               # Gambar coretan (train/test per kelas)
│   │   ├── train/
│   │   │   ├── Happiness/    # Gambar kelas Happiness
│   │   │   └── Sadness/      # Gambar kelas Sadness
│   │   └── test/
│   │       ├── Happiness/
│   │       └── Sadness/
│   ├── Texts/                # CSV teks deskripsi
│   │   ├── Emotion_Train.csv
│   │   └── Emotion_Test.csv
│   ├── Bottom/               # Fitur region .npz hasil ekstraksi
│   ├── VA/                   # Hasil prediksi VA
│   ├── Checkpoints/          # Model checkpoint tersimpan
│   │   ├── itin_best.pt
│   │   └── va_regressor/
│   ├── Results/              # Visualisasi hasil evaluasi
│   └── Predict/              # Input & output prediksi
├── Docs/                     # Dokumentasi
└── Reports/                  # Laporan penelitian (BAB 1-5)
```

### Dependensi Utama

| Kategori | Library | Kegunaan |
|---|---|---|
| Deep Learning | PyTorch, CUDA 11.8 | Framework utama & akselerasi GPU |
| NLP | HuggingFace Transformers | BERT tokenizer & model, RoBERTa VA regressor |
| Computer Vision | OpenCV (`cv2`), torchvision | Deteksi ink blob, ResNet backbone |
| Evaluasi | scikit-learn | Metrics (accuracy, F1, ROC, PR, confusion matrix) |
| Visualisasi | matplotlib, seaborn | Plot training curves & evaluasi |
| Web Server | FastAPI, Uvicorn, Jinja2 | REST API & web interface |
| Data | pandas, numpy | Manipulasi data tabular & numerik |

---

## 3. Tahap 1 — Ekstraksi Region Features (`extract_regions.py`)

### Tujuan

Mendeteksi region-region visual dalam gambar coretan anak menggunakan teknik **ink-based bounding box detection**, kemudian mengekstrak fitur CNN dari setiap region menggunakan backbone **ResNet-50**. Output berupa file `.npz` per gambar.

### Alur Kerja

```
Gambar (JPG/PNG)
    │
    ▼
1. Konversi ke Grayscale
    │
    ▼
2. Binarisasi (Otsu / Adaptive Threshold)
    │
    ▼
3. Inversi otomatis (auto-detect ink vs background)
    │
    ▼
4. Morfologi (Close + Open operations)
    │
    ▼
5. Deteksi kontur (cv2.findContours)
    │
    ▼
6. Hitung bounding box + skor pseudo-confidence
    │
    ▼
7. Merge box overlap (IoU ≥ threshold)
    │
    ▼
8. Ambil top-K region (default K=36)
    │
    ▼
9. Crop setiap region → Resize 224×224 → ResNet-50 → Feature [2048-d]
    │
    ▼
10. Simpan .npz: { features [K,2048], boxes [K,4], scores [K], image_h, image_w }
```

### Fungsi-Fungsi Utama

#### `detect_bboxes_ink(img_bgr, ...)`
**Baris 131–229** — Fungsi inti deteksi bounding box berbasis ink segmentation.

- **Input**: Gambar BGR (OpenCV format)
- **Proses**:
  1. Konversi ke grayscale
  2. Binarisasi dengan Otsu atau Adaptive Threshold
  3. Auto-detect inversion (jika rata-rata pixel > 127, berarti background terang → invert)
  4. Operasi morfologi *closing* dan *opening* untuk menghubungkan goresan dan menghilangkan noise
  5. Deteksi kontur eksternal (`cv2.findContours`)
  6. Filter berdasarkan minimum area (default 300 px²)
  7. Hitung skor: `score = 0.7 × ink_ratio + 0.3 × min(1.0, relative_area × 5.0)`
  8. Merge box yang overlap (greedy merge jika IoU ≥ threshold)
- **Output**: List bounding boxes `[x1,y1,x2,y2]`, list skor, binary mask

#### `merge_boxes(boxes, iou_thr=0.15)`
**Baris 95–128** — Greedy merge boxes yang overlap sedikit. Berguna untuk menggabungkan ink blob yang berdekatan menjadi satu "objek".

- Menghitung IoU (Intersection over Union) antar setiap pasang box
- Jika IoU ≥ threshold, gabungkan kedua box menjadi bounding box yang mencakup keduanya
- Proses diulangi hingga tidak ada lagi box yang bisa digabung

#### `extract_region_features(img_pil, boxes, scores, model, tf_img, device, k)`
**Baris 271–324** — Ekstraksi fitur CNN per region.

- Crop gambar berdasarkan bounding box
- Resize setiap crop ke 224×224
- Normalisasi menggunakan ImageNet mean & std
- Forward pass melalui ResNet backbone (tanpa FC layer terakhir)
- Pad/crop ke tepat K region (jika region < K, pad dengan zeros)
- Output: `features [K, 2048]`, `boxes [K, 4]`, `scores [K]`

#### `load_region_backbone(backbone_name, device)`
**Baris 232–248** — Memuat ResNet backbone tanpa FC layer terakhir.

- ResNet-18 → output 512-dimensi
- ResNet-50 → output 2048-dimensi (default)

### Parameter Penting

| Parameter | Default | Deskripsi |
|---|---|---|
| `--k` | 36 | Jumlah region yang disimpan per gambar |
| `--backbone` | resnet50 | Backbone CNN (resnet18 atau resnet50) |
| `--dilate` | 7 | Ukuran kernel morfologi |
| `--close_iter` | 2 | Iterasi closing morphology |
| `--min_area` | 300 | Minimum area bounding box (pixel²) |
| `--merge_iou` | 0.15 | Threshold IoU untuk merge box |
| `--binarize` | otsu | Metode binarisasi (otsu / adaptive) |

### Output

```
Dataset/Bottom/Images/
├── train/
│   ├── Happiness/
│   │   ├── gambar1.npz    # features [36, 2048], boxes [36, 4], scores [36]
│   │   └── ...
│   └── Sadness/
│       └── ...
└── test/
    └── ...
```

### Perintah Eksekusi

```powershell
python extract_regions.py --dataset_dir "./Dataset" --backbone resnet50 --k 36 `
  --min_area 350 --dilate 7 --close_iter 2 --merge_iou 0.25 `
  --binarize adaptive --viz --viz_samples 20 --viz_masks --overwrite
```

---

## 4. Tahap 2 — Training VA Regressor (`train_va_regressor.py`)

### Tujuan

Melatih model **Valence-Arousal (VA) Regressor** yang mampu memprediksi nilai *valence* (positif–negatif) dan *arousal* (tenang–aktif) dari sebuah teks. Model dilatih menggunakan dataset **EmoBank** dan berbasis transformer **RoBERTa-base**.

### Alur Kerja

```
Dataset EmoBank (HuggingFace Hub / CSV)
    │
    ▼
1. Identifikasi kolom: text, valence, arousal
    │
    ▼
2. Split train/validation (90/10 jika tidak tersedia)
    │
    ▼
3. Tokenisasi (RoBERTa tokenizer, max_len=128)
    │
    ▼
4. Normalisasi label (opsional, [0,1] range)
    │
    ▼
5. Training loop:
   ├── Forward: RoBERTa → logits [B, 2] (valence, arousal)
   ├── Loss: CCC+MSE hybrid (0.5 CCC + 0.5 MSE)
   ├── Optimizer: AdamW (lr=2e-5) + Linear Warmup Scheduler
   └── Save best model berdasarkan val MSE
    │
    ▼
6. Evaluasi: MSE, RMSE, Pearson-r, Spearman-ρ, CCC
    │
    ▼
7. Output: model HuggingFace, metrics.json, label_scale.json
```

### Fungsi-Fungsi Utama

#### `prepare_datasets(...)`
**Baris 168–297** — Mempersiapkan dataset untuk training.

- Load EmoBank dari HuggingFace Hub, fallback ke CSV jika tidak tersedia
- Deteksi otomatis kolom `text`, `valence`, `arousal`
- Opsional: normalisasi label ke range [0,1]
- Tokenisasi menggunakan `AutoTokenizer` (RoBERTa-base)
- Return: train_ds, val_ds, tokenizer, label_scale

#### `ccc_loss(pred, target, eps)`
**Baris 135–148** — Implementasi **Concordance Correlation Coefficient (CCC) Loss**.

Formula CCC:
```
CCC = 2·cov(x,y) / (var(x) + var(y) + (μx − μy)²)
Loss = 1 − CCC
```

CCC mengukur kesesuaian antara prediksi dan ground truth, lebih sensitif terhadap offset dan skala dibanding Pearson-r.

#### `train_one_epoch(model, loader, ...)`
**Baris 304–329** — Training loop per epoch.

- Support 3 jenis loss:
  - `mse`: Mean Squared Error murni
  - `ccc`: CCC Loss murni
  - `ccc_mse`: Hybrid → `(1−w)·MSE + w·CCC` (default w=0.5)

#### `evaluate(model, loader, device, ...)`
**Baris 332–391** — Evaluasi komprehensif yang menghitung:

| Metrik | Deskripsi |
|---|---|
| MSE | Mean Squared Error (total, valence, arousal) |
| RMSE | Root Mean Squared Error |
| Pearson-r | Korelasi linear |
| Spearman-ρ | Korelasi rank-order |
| CCC | Concordance Correlation Coefficient |

### Model Arsitektur

```
Input Teks
    │
    ▼
RoBERTa-base (pretrained)
    │
    ▼
Classification Head (Linear: 768 → 2)
    │
    ▼
[Valence, Arousal]  ← 2 output neurons (regresi)
```

- Base model: `roberta-base` (HuggingFace)
- `AutoModelForSequenceClassification` dengan `num_labels=2` + `problem_type="regression"`

### Parameter Penting

| Parameter | Default | Deskripsi |
|---|---|---|
| `--base_model` | roberta-base | Model transformer dasar |
| `--epochs` | 5 | Jumlah epoch training |
| `--lr` | 2e-5 | Learning rate |
| `--loss_type` | ccc_mse | Jenis loss function |
| `--ccc_weight` | 0.5 | Bobot CCC dalam hybrid loss |
| `--normalize_labels` | False | Normalisasi label ke [0,1] |

### Output

```
Dataset/Checkpoints/va_regressor/
├── config.json              # Konfigurasi model HuggingFace
├── model.safetensors        # Bobot model
├── tokenizer.json           # Tokenizer
├── metrics.json             # Metrik evaluasi terbaik
├── training_history.json    # Riwayat training per epoch
├── label_scale.json         # Skala normalisasi (jika diaktifkan)
└── va_training_curves.png   # Visualisasi kurva training
```

### Perintah Eksekusi

```powershell
python train_va_regressor.py --epochs 10 --batch_size 16 --loss_type ccc_mse --ccc_weight 0.5
```

---

## 5. Tahap 3 — Ekstraksi Fitur VA (`extract_va.py`)

### Tujuan

Menggunakan VA Regressor yang sudah dilatih (Tahap 2) untuk memprediksi nilai **Valence** dan **Arousal** dari seluruh teks dalam dataset (train & test). Hasil disimpan sebagai file CSV yang akan digunakan oleh ITIN classifier.

### Alur Kerja

```
Dataset CSV (Emotion_Train.csv, Emotion_Test.csv)
    │
    ▼
1. Load teks dari CSV (auto-detect header & kolom)
    │
    ▼
2. Load VA Regressor (pretrained dari Tahap 2)
    │
    ▼
3. Load label_scale.json (untuk denormalisasi output)
    │
    ▼
4. Prediksi batch:
   ├── Tokenisasi teks (max_len=128)
   ├── Forward pass → logits [B, 2]
   └── Denormalisasi ke skala asli (jika ada label_scale)
    │
    ▼
5. Simpan: va_train.csv, va_test.csv, va_summary.json
    │
    ▼
6. Visualisasi: distribusi valence, arousal, joint scatter
```

### Fungsi-Fungsi Utama

#### `load_text_entries(csv_path)`
**Baris 75–110** — Membaca CSV dan mengekstrak pasangan (key, text).

- Auto-detect header berdasarkan kata kunci (filename, text, emotion, dll.)
- Jika tanpa header: gunakan kolom 0 sebagai filename, kolom 2 sebagai english text
- Return: List of (key, text) tuples

#### `predict_va_batch(texts, tokenizer, model, device, max_len)`
**Baris 136–154** — Prediksi VA untuk batch teks.

- Tokenisasi dengan padding & truncation
- Forward pass melalui VA model
- Return: numpy array [B, 2] (valence, arousal)

#### `denormalize(preds, label_scale)`
**Baris 125–133** — Mengembalikan prediksi dari range [0,1] ke skala asli.

```
valence_asli = pred_valence × (vmax − vmin) + vmin
arousal_asli = pred_arousal × (amax − amin) + amin
```

#### `plot_va_distributions(df_train, df_test, out_dir)`
**Baris 187–262** — Menghasilkan 4 jenis visualisasi:
1. Histogram distribusi Valence (train vs test)
2. Histogram distribusi Arousal (train vs test)
3. Joint VA scatter plot
4. Joint VA density contour (menggunakan seaborn KDE)

### Output

```
Dataset/VA/
├── va_train.csv                    # id, valence, arousal (untuk train split)
├── va_test.csv                     # id, valence, arousal (untuk test split)
├── va_summary.json                 # Statistik: min, max, mean, std, q33, q66
├── valence_distribution.png        # Histogram valence
├── arousal_distribution.png        # Histogram arousal
├── va_joint_distribution.png       # Scatter plot VA
└── va_joint_density_contour.png    # Density contour VA
```

### Perintah Eksekusi

```powershell
python extract_va.py --dataset_dir "./Dataset" --va_model_dir "./Dataset/Checkpoints/va_regressor"
```

---

## 6. Definisi Arsitektur Model (`itin_model.py`)

### Tujuan

Mendefinisikan seluruh komponen arsitektur model ITIN yang digunakan untuk klasifikasi emosi multimodal. File ini berisi 6 komponen utama:

### 6.1 Utility Functions

#### `l2norm(x, dim, eps)`
**Baris 29–32** — L2 normalization sepanjang dimensi tertentu.

```
l2norm(x) = x / (||x||₂ + ε)
```

#### `qkv_attention(query, key, value, dropout)`
**Baris 35–56** — Implementasi **Scaled Dot-Product Attention** (fundamental cross-modal alignment).

Formula:
```
scores = Q·Kᵀ / √(dk)
attn   = softmax(scores)
output = attn · V
```

- **Q** (Query): "apa yang saya cari?"
- **K** (Key): "apa yang saya tawarkan?"
- **V** (Value): "informasi aktual yang diberikan"
- Faktor `√(dk)` mencegah gradien vanishing pada dot product berdimensi tinggi

### 6.2 `SummaryAttn` (Sequence → Vector)
**Baris 59–80** — Mereduksi sequence `[B, L, D]` menjadi single vector `[B, D]` dengan learned attention weights.

```
scores = MLP(x)       → [B, L, 1]
w      = softmax(scores) → [B, L]
output = wᵀ · x       → [B, D]
```

MLP terdiri dari: `Linear(D→D) → ReLU → Dropout → Linear(D→1)`

### 6.3 `EncoderImagePrecomp` (Region Feature Projector)
**Baris 87–107** — Memproyeksikan fitur region precomputed ke shared embedding space.

```
Input:  region features [B, K, 2048]     (dari ResNet-50)
Output: projected features [B, K, 1024]  (shared space)
```

- Linear projection: `2048 → 1024`
- L2 normalization (opsional) untuk stabilitas
- Inisialisasi: Xavier Uniform

### 6.4 `BERTGRUContext` (Text Encoder)
**Baris 110–152** — Encoder teks: BERT → BiGRU.

```
Input:  input_ids [B, T], attention_mask [B, T]

BERT layer (frozen):
  → last_hidden_state [B, T, 768]

BiGRU layer:
  → output [B, T, 2×1024]
  → rata-rata forward & backward: [B, T, 1024]

Output:
  token_feats: [B, T, 1024]  (per-token features)
  sent_ctx:    [B, 1024]     (mean pooling → sentence context)
```

- BERT-base-uncased: 768-dimensi hidden, 12 layer, 110M parameter (frozen)
- BiGRU: 1024 hidden per arah, rata-rata forward+backward

### 6.5 `ImageGlobalEncoder` (Global Image Feature)
**Baris 155–166** — Ekstraktor fitur gambar global menggunakan ResNet-18.

```
Input:  gambar [B, 3, 224, 224]
ResNet-18 tanpa FC → AdaptiveAvgPool → Flatten
Output: [B, 512]
```

### 6.6 `GatedFusionNew` (Cross-Modal Fusion — *Inti ITIN*)
**Baris 173–259** — Implementasi **cross-modal alignment** dengan **adaptive gating**.

#### Alur Fusion (Dual-Pass QKV Attention):

```
      Image Regions [B, R, D]          Text Tokens [B, T, D]
            │                                  │
            ▼                                  ▼
     ┌─── Q1, K1 ────┐              ┌─── Q2, K2 ────┐
     │                │              │                │
     │  1st ALIGNMENT │              │  1st ALIGNMENT │
     │  word→region:  │              │  region→word:  │
     │  QKV(Q2,K1,V1) │◄────────────►│  QKV(Q1,K2,V2) │
     │                │              │                │
     │  weighted_v1   │              │  weighted_v2   │
     │  [B, T, D]     │              │  [B, R, D]     │
     │                │              │                │
     │  2nd ALIGNMENT │              │  2nd ALIGNMENT │
     │  Refine Q/K    │              │  Refine Q/K    │
     │  QKV(wQ2,wK1,  │              │  QKV(wQ1,wK2,  │
     │    weighted_v2) │              │    weighted_v1) │
     │                │              │                │
     │  fused_v1      │              │  fused_v2      │
     └────────┬───────┘              └────────┬───────┘
              │                               │
              ▼                               ▼
        L2 Normalize                    L2 Normalize
              │                               │
              ▼                               ▼
     Adaptive Gate (sigmoid)          Adaptive Gate (sigmoid)
     gate = σ(v·fused)               gate = σ(v·fused)
              │                               │
              ▼                               ▼
     Concat + Linear + Residual      Concat + Linear + Residual
     co_v1 = FC([v1; fused_v2])·g + v1    co_v2 = FC([v2; fused_v1])·g + v2
              │                               │
              ▼                               ▼
     SummaryAttn → [B, D]            SummaryAttn → [B, D]
     (out_img)                       (out_txt)
```

**Penjelasan langkah per langkah:**

1. **First Alignment**: Text query → Image keys (word→region) dan sebaliknya. Ini menghasilkan representasi cross-modal awal.
2. **Second Alignment (Refinement)**: Menggunakan hasil alignment pertama sebagai input untuk alignment kedua, memperdalam interaksi lintas-modal.
3. **Adaptive Gating**: Gate dihitung dari dot product antara representasi asli dan representasi fused (setelah L2 norm). `gate = σ(v_asli ⊙ fused)`. Gate ini mengontrol seberapa banyak informasi cross-modal yang dicampur.
4. **Concat Fusion + Residual**: Menggabungkan fitur asli dan fused, kemudian menambahkan koneksi residual untuk menjaga informasi asli.
5. **Summary Attention**: Mereduksi sequence menjadi satu vector per modalitas.

### 6.7 `ITINEmotionClassifier` (Model Lengkap)
**Baris 283–366** — Classifier end-to-end.

```
                ┌──────────────────────────────────────────────────────┐
                │              ITINEmotionClassifier                   │
                │                                                      │
                │  region_feats [B,36,2048]                            │
                │       │                                              │
                │       ▼                                              │
                │  EncoderImagePrecomp → [B, 36, 1024]                │
                │       │                                              │
                │       │    input_ids, attention_mask                 │
                │       │         │                                    │
                │       │         ▼                                    │
                │       │    BERTGRUContext → txt_seq [B,T,1024]       │
                │       │                    txt_ctx [B,1024]          │
                │       │         │                                    │
                │       ▼         ▼                                    │
                │    GatedFusionNew(img_seq, txt_seq)                  │
                │       │                                              │
                │       ▼                                              │
                │    fused [B, 1024]                                   │
                │       │                                              │
                │       │    image_tensor [B,3,224,224]                │
                │       │         │                                    │
                │       │         ▼                                    │
                │       │    ImageGlobalEncoder → img_ctx [B, 512]     │
                │       │         │                                    │
                │       │         │    va [B, 2] (opsional)            │
                │       │         │         │                          │
                │       │         │         ▼                          │
                │       │         │    VA Projection → [B, 64]        │
                │       │         │         │                          │
                │       ▼         ▼         ▼                          │
                │    Branch A: FC([fused; img_ctx; va_feat]) → logits  │
                │    Branch B: FC([fused; txt_ctx; va_feat]) → logits  │
                │       │              │                               │
                │       ▼              ▼                               │
                │    final_logits = 0.7 × logits_A + 0.3 × logits_B   │
                │       │                                              │
                │       ▼                                              │
                │    🎯 [Happiness, Sadness]                           │
                └──────────────────────────────────────────────────────┘
```

### `ITINConfig` — Konfigurasi Model
**Baris 266–280**

| Field | Default | Deskripsi |
|---|---|---|
| `img_dim` | 2048 | Dimensi fitur region (ResNet-50) |
| `embed_size` | 1024 | Dimensi shared embedding |
| `hidden_dim` | 1024 | Hidden size BiGRU (per arah) |
| `max_len` | 100 | Panjang maksimum token teks |
| `num_classes` | 2 | Jumlah kelas emosi |
| `freeze_bert` | True | Bekukan bobot BERT |
| `dropout` | 0.1 | Dropout rate |
| `w_img_branch` | 0.7 | Bobot cabang image |
| `w_txt_branch` | 0.3 | Bobot cabang text |
| `use_va` | False | Gunakan fitur VA |
| `va_dim` | 2 | Dimensi input VA |
| `va_proj_dim` | 64 | Dimensi proyeksi VA |

---

## 7. Tahap 4 — Training Model ITIN (`train_itin.py`)

### Tujuan

Melatih model **ITINEmotionClassifier** menggunakan data multimodal (gambar, teks, dan opsional VA) untuk klasifikasi emosi.

### Alur Kerja

```
1. Load Dataset:
   ├── Gambar dari Images/train/{Kelas}/*.jpg
   ├── Region features dari Bottom/Images/train/{Kelas}/*.npz
   ├── Teks dari Texts/Emotion_Train.csv
   └── VA features dari VA/va_train.csv (opsional)
        │
        ▼
2. Buat DataLoader (split train/val)
        │
        ▼
3. Inisialisasi Model:
   ├── BERT-base-uncased (frozen)
   ├── ResNet-18 (global image)
   └── ITINEmotionClassifier(cfg)
        │
        ▼
4. Training Loop:
   ├── Loss: CrossEntropyLoss
   ├── Optimizer: AdamW (lr=1e-3, weight_decay=1e-5)
   ├── Scheduler: StepLR (decay ×0.1 setiap 10 epoch)
   ├── AMP (Automatic Mixed Precision) untuk GPU
   └── Save best checkpoint berdasarkan val accuracy
        │
        ▼
5. Evaluasi & Visualisasi:
   ├── Training curves (loss & accuracy)
   ├── Confusion matrix (raw & normalized)
   ├── Classification report
   ├── ROC curve & PR curve
   ├── Per-class metrics bar chart
   ├── Calibration curve & ECE
   ├── VA scatter plot (jika VA diaktifkan)
   └── Error gallery (sampel yang salah diklasifikasi)
```

### Komponen Dataset

#### `EmotionMultimodalDataset`
**Baris 234–370** — Custom PyTorch Dataset.

Setiap sampel menghasilkan:

| Elemen | Shape | Deskripsi |
|---|---|---|
| `region_feats` | `[K, img_dim]` | Fitur region precomputed (float32) |
| `input_ids` | `[max_len]` | Token IDs dari BERT tokenizer |
| `attn_mask` | `[max_len]` | Attention mask (1=real, 0=padding) |
| `image_tensor` | `[3, 224, 224]` | Gambar global (ImageNet normalized) |
| `va_tensor` | `[2]` | Valence-Arousal (opsional) |
| `label` | scalar | Label kelas (0/1) |

**Proses per sampel:**
1. Load file `.npz` → pad/crop ke K region
2. Load gambar → resize 224×224 → normalize
3. Lookup teks dari CSV → tokenisasi BERT
4. Lookup VA dari va_train.csv (jika `use_va=True`)

### Training Loop

#### `train_one_epoch(model, loader, ...)`
**Baris 809–843** — Training satu epoch.

- **AMP (Automatic Mixed Precision)**: Menggunakan `torch.cuda.amp.autocast` + `GradScaler` untuk efisiensi GPU (float16 computations, float32 master weights)
- **Loss**: CrossEntropyLoss

#### `evaluate(model, loader, ...)`
**Baris 399–423** — Evaluasi akurasi sederhana (untuk monitoring selama training).

#### `evaluate_full(model, loader, ...)`
**Baris 426–468** — Evaluasi lengkap yang mengembalikan prediksi, label, probabilitas, dan VA values untuk analisis mendalam.

### Visualisasi yang Dihasilkan

| No | Output | Fungsi | Deskripsi |
|---|---|---|---|
| 1 | `training_curves.png` | `plot_training_curves()` | Kurva loss & accuracy per epoch |
| 2 | `confusion_matrix.png` | `plot_confusion_matrix()` | Heatmap raw counts & normalized |
| 3 | `classification_report.txt` | `save_classification_report()` | Precision, Recall, F1 per kelas |
| 4 | `roc_curve.png` | `plot_roc_curve()` | ROC curve + AUC |
| 5 | `pr_curve.png` | `plot_pr_curve()` | Precision-Recall curve + AP |
| 6 | `per_class_metrics.png` | `plot_per_class_metrics()` | Bar chart P/R/F1 per kelas |
| 7 | `calibration_curve.png` | `plot_calibration_curve()` | Reliability diagram |
| 8 | `calibration_bars.png` | `plot_calibration_bars()` | Calibration bar plot |
| 9 | `va_scatter.png` | `plot_va_scatter()` | VA scatter per kelas (jika VA aktif) |
| 10 | `error_gallery/` | `save_error_gallery()` | Grid gambar misklasifikasi |

### Metrik Evaluasi

#### `compute_ece(probs, labels, n_bins)`
**Baris 699–710** — Expected Calibration Error.

```
ECE = Σ (|bin_i| / N) × |accuracy(bin_i) − confidence(bin_i)|
```

ECE mengukur seberapa baik probabilitas model merefleksikan akurasi aktual.

### Parameter Penting

| Parameter | Default | Deskripsi |
|---|---|---|
| `--epochs` | 10 | Jumlah epoch |
| `--batch_size` | 16 | Ukuran batch |
| `--lr` | 1e-3 | Learning rate |
| `--weight_decay` | 1e-5 | Regularisasi L2 |
| `--val_ratio` | 0.1 | Rasio data validasi |
| `--use_va` | False | Aktifkan fitur VA |
| `--freeze_bert` | True | Bekukan BERT weights |
| `--dropout` | 0.1 | Dropout rate |
| `--amp` | True | Automatic Mixed Precision |

### Checkpoint

Model terbaik disimpan di `Dataset/Checkpoints/itin_best.pt` dengan konten:
```python
{
    "cfg": ITINConfig.__dict__,     # Konfigurasi model
    "classes": ["Happiness", "Sadness"],  # Nama kelas
    "state_dict": model.state_dict(),     # Bobot model
}
```

### Perintah Eksekusi

```powershell
# Baseline
python train_itin.py --epochs 20 --batch_size 16 --use_va `
  --k_regions 36 --img_dim 2048 --feature_mode bbox

# Fine-tuning (direkomendasikan)
python train_itin.py --epochs 30 --batch_size 16 --lr 3e-4 --weight_decay 1e-4 `
  --dropout 0.2 --val_ratio 0.2 --freeze_bert --use_va `
  --k_regions 36 --img_dim 2048 --feature_mode bbox
```

---

## 8. Tahap 5 — Prediksi (`predict.py`)

### Tujuan

Memprediksi emosi dari gambar dan teks baru menggunakan model ITIN yang sudah dilatih. Mendukung prediksi single dan batch.

### Alur Kerja

```
1. Persiapan folder:
   Dataset/Predict/
   ├── Images/   ← gambar input
   ├── Texts/    ← teks input (.txt)
   └── Bottom/   ← fitur .npz (auto-generate)

2. Auto-generate .npz:
   ├── Load region backbone (ResNet-50)
   ├── Untuk setiap gambar tanpa .npz:
   │   ├── Deteksi ink bounding boxes
   │   ├── Crop regions → ResNet → features
   │   └── Simpan .npz
   └── Cleanup GPU memory

3. Load model ITIN:
   ├── Load checkpoint (itin_best.pt)
   ├── Load BERT + ResNet-18
   └── Load VA regressor (opsional)

4. Prediksi per sampel:
   ├── Load region features (.npz)
   ├── Load gambar → transform → tensor global
   ├── Load teks → tokenisasi BERT
   ├── Prediksi VA (opsional)
   └── Forward pass → softmax → argmax

5. Output:
   ├── Console: prediksi, confidence, VA, top-3 probabilities
   ├── predictions.json: semua hasil dalam JSON
   └── Visuals/ (opsional): gambar dengan overlay prediksi
```

### Fungsi-Fungsi Utama

#### `extract_single_image_region_features(img_path, model, tf_img, device, k, det_cfg)`
**Baris 96–178** — Mengekstrak fitur region dari satu gambar (digunakan baik oleh `predict.py` maupun `main.py`).

#### `generate_npz_if_needed(img_path, npz_dir, ...)`
**Baris 200–263** — Auto-generate file `.npz` jika belum ada, dengan validasi dimensi.

- Cek apakah `.npz` sudah ada
- Cek apakah dimensi fitur sesuai dengan konfigurasi model
- Generate ulang jika mismatch

#### `predict_sample(model, region_feats, input_ids, attn_mask, img_tensor, device, class_names, va)`
**Baris 471–493** — Prediksi satu sampel.

- Unsqueeze semua input ke batch dimension
- Forward pass → logits
- Softmax → probabilitas per kelas
- Argmax → kelas terprediksi

#### `predict_va(text, va_tokenizer, va_model, device, max_len, label_scale)`
**Baris 389–403** — Memprediksi Valence-Arousal dari satu teks.

#### `map_va_to_8(valence, arousal, stats)`
**Baris 301–375** — Memetakan nilai VA ke 8 label emosi menggunakan z-score (atau fallback quantile).

| Valence | Arousal | Label |
|---|---|---|
| High | High | Excited |
| High | Mid | Happy |
| High | Low | Relaxed |
| Mid | Low | Calm |
| Mid | High | Angry |
| Low | High | Tense |
| Low | Mid | Sad |
| Low | Low | Depressed |

#### `save_prediction_visual(img_path, text, pred, confidence, ...)`
**Baris 412–451** — Menyimpan gambar dengan overlay informasi prediksi.

### Perintah Eksekusi

```powershell
# Prediksi semua gambar di Dataset/Predict/Images/
python predict.py --viz --backbone resnet50 --k 36

# Prediksi file spesifik
python predict.py --files "1.png" "2.jpg" --viz
```

---

## 9. Web Interface — FastAPI Server (`main.py`)

### Tujuan

Menyediakan antarmuka web dan REST API untuk prediksi emosi secara real-time menggunakan model ITIN.

### Arsitektur Server

```
Browser / Client
    │
    ▼
FastAPI Application
    │
    ├── GET /          → Halaman web UI (Jinja2 template)
    ├── GET /health    → Health check (status model, device, classes)
    └── POST /predict  → Prediksi emosi
              │
              ├── Upload gambar
              ├── Input teks
              │
              ▼
         Processing Pipeline:
         1. Read image → PIL
         2. Extract region features (ink-bbox)
         3. Transform untuk global image
         4. Tokenisasi teks (BERT)
         5. Prediksi VA (opsional)
         6. Forward pass ITIN model
              │
              ▼
         JSON Response:
         {
           "prediction": "Happiness",
           "confidence": 0.92,
           "probabilities": {...},
           "inference_time_s": 1.2,
           "va": {"valence": 0.71, "arousal": 0.34},
           "va_emotion_8": "Happy"
         }
```

### Lifecycle

1. **Startup** (`lifespan`): Load semua model ke memory (ITIN, BERT, ResNet-18, ResNet-50 backbone, VA regressor)
2. **Runtime**: Setiap request `/predict` menggunakan model yang sudah di-load
3. **Shutdown**: Cleanup state & GPU cache

### Endpoint

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/` | GET | — | Halaman web HTML |
| `/health` | GET | — | JSON status |
| `/predict` | POST | `image` (file), `text` (form) | JSON prediksi |
| `/docs` | GET | — | Swagger UI |

### Konfigurasi Server

```python
CHECKPOINT_PATH = "./Dataset/Checkpoints/itin_best.pt"
VA_MODEL_DIR    = "./Dataset/Checkpoints/va_regressor"
VA_STATS_PATH   = "./Dataset/VA/va_summary.json"
K_REGIONS       = 36
MAX_TEXT_LEN    = 64
VA_MAX_LEN      = 128
BACKBONE        = "resnet50"
```

### Perintah Eksekusi

```powershell
# Via Uvicorn
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Via Python langsung
python main.py
```

Akses: `http://localhost:8000` (Web UI) atau `http://localhost:8000/docs` (Swagger)

---

## 10. Diagram Alur Pipeline End-to-End

```
┌─────────────────────────────────────────────────────────────────────┐
│                    PIPELINE END-TO-END                              │
│                                                                     │
│  ┌─────────────────────────────────────┐                           │
│  │ TAHAP 1: extract_regions.py         │                           │
│  │                                     │                           │
│  │  Gambar Coretan                     │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  Ink Detection (OpenCV)             │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  Bounding Boxes → ResNet-50         │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  .npz files [K=36, D=2048]         │                           │
│  └──────────────┬──────────────────────┘                           │
│                 │                                                   │
│  ┌──────────────┼──────────────────────┐                           │
│  │ TAHAP 2: train_va_regressor.py      │                           │
│  │              │                      │                           │
│  │  EmoBank Dataset                    │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  RoBERTa-base (fine-tuned)         │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  VA Regressor Model                │                           │
│  └──────────────┬──────────────────────┘                           │
│                 │                                                   │
│  ┌──────────────┼──────────────────────┐                           │
│  │ TAHAP 3: extract_va.py             │                           │
│  │              │                      │                           │
│  │  Teks Dataset + VA Model            │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  Prediksi VA per teks              │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  va_train.csv, va_test.csv          │                           │
│  └──────────────┬──────────────────────┘                           │
│                 │                                                   │
│  ┌──────────────┼──────────────────────┐                           │
│  │ TAHAP 4: train_itin.py             │                           │
│  │              │                      │                           │
│  │  Region (.npz) + Gambar + Teks + VA │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  ITIN Model Training:              │                           │
│  │  ┌─────────────────────────────┐    │                           │
│  │  │ EncoderImagePrecomp        │    │                           │
│  │  │ BERTGRUContext             │    │                           │
│  │  │ GatedFusionNew             │    │                           │
│  │  │ ImageGlobalEncoder         │    │                           │
│  │  │ Weighted Logit Fusion      │    │                           │
│  │  └─────────────────────────────┘    │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  itin_best.pt (checkpoint)          │                           │
│  └──────────────┬──────────────────────┘                           │
│                 │                                                   │
│  ┌──────────────┼──────────────────────┐                           │
│  │ TAHAP 5: predict.py / main.py       │                           │
│  │              │                      │                           │
│  │  Gambar + Teks Baru                 │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  Prediksi Emosi                    │                           │
│  │       │                             │                           │
│  │       ▼                             │                           │
│  │  🎯 Happiness / Sadness            │                           │
│  │  📈 Confidence Score               │                           │
│  │  🧭 VA Emotion (8 labels)          │                           │
│  └─────────────────────────────────────┘                           │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 11. Ringkasan Komponen & Formula Kunci

### Formula Matematika Utama

#### 1. Scaled Dot-Product Attention
```
Attention(Q, K, V) = softmax(Q · Kᵀ / √dk) · V
```

#### 2. Adaptive Gate
```
gate = σ(Σ(v_norm ⊙ fused_norm))
```
di mana `σ` = sigmoid, `⊙` = element-wise product

#### 3. Weighted Logit Fusion
```
logits_final = 0.7 × logits_image_branch + 0.3 × logits_text_branch
```

#### 4. CCC Loss (VA Regressor)
```
CCC = 2·cov(x,y) / (σ²_x + σ²_y + (μ_x − μ_y)²)
L_CCC = 1 − CCC
L_total = (1 − w)·MSE + w·L_CCC
```

#### 5. Ink-Based Pseudo-Confidence Score
```
score = 0.7 × ink_ratio + 0.3 × min(1.0, rel_area × 5.0)
```

#### 6. Expected Calibration Error (ECE)
```
ECE = Σᵢ (|Bᵢ| / N) × |acc(Bᵢ) − conf(Bᵢ)|
```

### Tabel Ringkasan Model & Dimensi

| Komponen | Input | Output | Dimensi |
|---|---|---|---|
| ResNet-50 (region) | Region crop [224×224] | Feature vector | 2048 |
| ResNet-18 (global) | Full image [224×224] | Feature vector | 512 |
| BERT-base-uncased | Token IDs [T] | Token embeddings | [T, 768] |
| BiGRU | BERT output [T, 768] | Context features | [T, 1024] |
| EncoderImagePrecomp | [K, 2048] | Projected features | [K, 1024] |
| GatedFusionNew | img[K,1024] + txt[T,1024] | Fused vectors | [1024] + [1024] |
| VA Projector | [2] | Projected VA | [64] |
| Branch A (Image) | [1024 + 512 + 64] | Logits | [num_classes] |
| Branch B (Text) | [1024 + 1024 + 64] | Logits | [num_classes] |
| RoBERTa VA | Token IDs [128] | [valence, arousal] | [2] |

### Teknologi yang Digunakan

| Layer | Teknologi | Versi |
|---|---|---|
| Framework | PyTorch | ≥ 2.0 |
| GPU | CUDA | 11.8 |
| NLP | HuggingFace Transformers | ≥ 4.30 |
| CV | OpenCV + torchvision | ≥ 4.8 |
| Evaluasi | scikit-learn | ≥ 1.0 |
| Visualisasi | matplotlib + seaborn | ≥ 3.5 |
| Web | FastAPI + Uvicorn | ≥ 0.104 |
| Template | Jinja2 | ≥ 3.1 |

---

> **Catatan**: Dokumentasi ini mencakup seluruh tahapan kode yang diimplementasikan dalam proyek penelitian. Setiap tahap dirancang untuk dijalankan secara berurutan (sequential pipeline), di mana output dari tahap sebelumnya menjadi input untuk tahap berikutnya. Sistem mendukung akselerasi GPU (CUDA) untuk mempercepat proses training dan inferensi.
