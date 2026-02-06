# 🎨 Feature Extractor (extract_regions.py)

Modul ini bertanggung jawab untuk mengekstrak fitur visual dari gambar coretan anak menggunakan **ink-based bounding box detection**.

---

## 📋 Deskripsi

Script `extract_regions.py` mendeteksi region coretan pada gambar menggunakan segmentasi tinta berbasis OpenCV, kemudian mengekstrak fitur dari setiap region menggunakan backbone ResNet.

---

## 🏗️ Arsitektur Pipeline

```mermaid
flowchart TB
    subgraph Input ["📥 Input"]
        IMG[/"🖼️ Gambar Coretan<br/>(JPG/PNG)"/]
    end

    subgraph Detection ["🔍 Ink-Based Detection"]
        IMG --> BGR["cv2.imread()<br/>Load as BGR"]
        BGR --> GRAY["Grayscale<br/>Conversion"]
        GRAY --> INVERT{"Auto Invert?<br/>mean > 127"}
        INVERT -->|Yes| INV["Invert Image"]
        INVERT -->|No| NONINV["Keep Original"]
        INV --> BIN["Binarization<br/>(Otsu/Adaptive)"]
        NONINV --> BIN
        BIN --> MORPH["Morphology<br/>Close + Open"]
        MORPH --> CONTOUR["Find Contours<br/>cv2.findContours()"]
        CONTOUR --> BBOX["Extract<br/>Bounding Boxes"]
        BBOX --> MERGE["Merge Overlapping<br/>(IoU ≥ 0.15)"]
        MERGE --> SCORE["Calculate Scores<br/>(ink_ratio + area)"]
        SCORE --> TOPK["Keep Top-K<br/>Regions"]
    end

    subgraph Extraction ["🧠 Feature Extraction"]
        TOPK --> CROP["Crop Regions<br/>from Image"]
        CROP --> RESIZE["Resize to<br/>224×224"]
        RESIZE --> NORM["ImageNet<br/>Normalize"]
        NORM --> RESNET["ResNet Backbone<br/>(ResNet18/50)"]
        RESNET --> POOL["Global Average<br/>Pooling"]
        POOL --> FEAT["Feature Vector<br/>[K, D]"]
    end

    subgraph Output ["💾 Output"]
        FEAT --> NPZ[("📦 .npz File<br/>features, boxes,<br/>scores, h, w")]
    end

    style Input fill:#e8f5e9,stroke:#2e7d32
    style Detection fill:#e3f2fd,stroke:#1565c0
    style Extraction fill:#fff3e0,stroke:#ef6c00
    style Output fill:#f3e5f5,stroke:#7b1fa2
```

---

## 🔬 Detail Ink Detection

```mermaid
flowchart LR
    subgraph Step1 ["1️⃣ Preprocessing"]
        A["BGR Image"] --> B["Grayscale"]
        B --> C{"Mean > 127?"}
        C -->|Yes| D["Invert<br/>(white bg)"]
        C -->|No| E["Keep<br/>(dark bg)"]
    end

    subgraph Step2 ["2️⃣ Binarization"]
        D --> F["Otsu Threshold<br/>atau Adaptive"]
        E --> F
        F --> G["Binary Mask<br/>(ink = 255)"]
    end

    subgraph Step3 ["3️⃣ Morphology"]
        G --> H["Closing<br/>(fill gaps)"]
        H --> I["Opening<br/>(remove noise)"]
    end

    subgraph Step4 ["4️⃣ Contour Detection"]
        I --> J["findContours<br/>RETR_EXTERNAL"]
        J --> K["boundingRect<br/>per contour"]
        K --> L["Filter by<br/>min_area"]
    end

    subgraph Step5 ["5️⃣ Post-Processing"]
        L --> M["Merge Overlapping<br/>(IoU ≥ threshold)"]
        M --> N["Sort by Score"]
        N --> O["Keep Top-K"]
    end

    style Step1 fill:#e8f5e9
    style Step2 fill:#e3f2fd
    style Step3 fill:#fff3e0
    style Step4 fill:#fce4ec
    style Step5 fill:#f3e5f5
```

---

## 📊 Scoring Formula

Setiap bounding box diberi skor berdasarkan:

```
score = 0.7 × ink_ratio + 0.3 × min(1.0, relative_area × 5.0)
```

| Komponen | Deskripsi | Bobot |
|----------|-----------|-------|
| `ink_ratio` | Rasio piksel tinta dalam bounding box | 70% |
| `relative_area` | Rasio area box terhadap total gambar | 30% |

---

## 🔧 Feature Extraction per Region

```mermaid
flowchart TB
    subgraph PerRegion ["Per Region Processing"]
        A["Bounding Box<br/>[x1, y1, x2, y2]"] --> B["Crop from<br/>Original Image"]
        B --> C["PIL Image<br/>Crop"]
        C --> D["Resize<br/>224×224"]
        D --> E["ToTensor()"]
        E --> F["Normalize<br/>μ=[0.485,0.456,0.406]<br/>σ=[0.229,0.224,0.225]"]
    end

    subgraph Backbone ["ResNet Backbone"]
        F --> G["ResNet18/50<br/>(pretrained)"]
        G --> H["Remove FC Layer"]
        H --> I["Global Avg Pool"]
        I --> J["Feature<br/>[1, D]"]
    end

    subgraph Combine ["Combine All Regions"]
        J --> K["Stack Features"]
        K --> L["Pad/Crop to K"]
        L --> M["Final<br/>[K, D]"]
    end

    style PerRegion fill:#e3f2fd
    style Backbone fill:#fff3e0
    style Combine fill:#c8e6c9
```

---

## 📁 Output Format (.npz)

| Field | Shape | Dtype | Deskripsi |
|-------|-------|-------|-----------|
| `features` | `[K, D]` | float16 | Feature vectors per region |
| `boxes` | `[K, 4]` | float32 | Bounding boxes [x1, y1, x2, y2] |
| `scores` | `[K]` | float32 | Confidence scores per region |
| `image_h` | scalar | int32 | Original image height |
| `image_w` | scalar | int32 | Original image width |

> **Note**: K = jumlah region (default 36), D = feature dimension (512 untuk ResNet18, 2048 untuk ResNet50)

---

## ⚙️ Parameter Konfigurasi

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| `--k` | 36 | Jumlah region per gambar |
| `--backbone` | resnet50 | Backbone: resnet18 (512-d) atau resnet50 (2048-d) |
| `--invert` | auto | Invert gambar: auto/yes/no |
| `--binarize` | otsu | Metode binarisasi: otsu/adaptive |
| `--dilate` | 7 | Ukuran kernel morfologi |
| `--close_iter` | 2 | Iterasi closing (fill gaps) |
| `--open_iter` | 0 | Iterasi opening (remove noise) |
| `--min_area` | 300 | Area minimum bounding box |
| `--merge_iou` | 0.15 | IoU threshold untuk merge boxes |

---

## 🚀 Contoh Penggunaan

```bash
# Ekstrak fitur dengan visualisasi
python extract_regions.py \
    --dataset_dir "./Dataset" \
    --k 36 \
    --backbone resnet50 \
    --viz \
    --viz_samples 20

# Test dengan 50 gambar saja
python extract_regions.py \
    --dataset_dir "./Dataset" \
    --k 36 \
    --max_images 50 \
    --shuffle \
    --overwrite
```

---

## 📈 Output Visualisasi

Jika `--viz` diaktifkan, script akan menghasilkan:

1. **Sample Images** — Gambar dengan bounding boxes terdeteksi
2. **Histograms**:
   - `region_counts_hist.png` — Distribusi jumlah region per gambar
   - `region_scores_hist.png` — Distribusi skor confidence
   - `region_area_ratios_hist.png` — Distribusi rasio area
   - `region_feature_norms_hist.png` — Distribusi norm fitur
3. **Statistics** — `region_stats.json` dengan statistik summary
