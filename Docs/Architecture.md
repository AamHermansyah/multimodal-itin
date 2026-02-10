# 🧠 Arsitektur ITIN Multimodal Emotion Classifier

> **Update (2026-02-06)**: `extract_regions.py` sekarang menggunakan **ink-based bounding box detection** + ResNet per region.

Dokumentasi ini menjelaskan arsitektur sistem untuk **Klasifikasi Emosi Multimodal** dari coretan anak menggunakan pendekatan **ITIN (Image-Text Interaction Network)**.

---

## 📋 Ringkasan Sistem

Sistem ini mengklasifikasi emosi (Happiness/Sadness) berdasarkan:
1. **Gambar Coretan Anak** — diekstraksi sebagai region features berbasis ink-bbox + ResNet
2. **Teks Deskripsi** — diproses menggunakan BERT + BiGRU
3. **Valence-Arousal (VA)** — prediksi dari teks menggunakan regressor terlatih

Kedua modalitas (gambar dan teks) digabungkan menggunakan **Cross-Modal Gated Fusion** dan diklasifikasi melalui dual-branch classifier.

---

## 📖 Dokumentasi Model Detail

Untuk penjelasan lengkap setiap komponen, lihat dokumentasi terpisah:

| Model | File | Deskripsi |
|-------|------|-----------|
| Feature Extractor | [Model_FeatureExtractor.md](./Model_FeatureExtractor.md) | Ink-based bbox detection + ResNet |
| VA Regressor | [Model_VARegressor.md](./Model_VARegressor.md) | Valence-Arousal prediction |
| ITIN Classifier | [Model_ITINClassifier.md](./Model_ITINClassifier.md) | Cross-modal fusion architecture |
| Prediction Pipeline | [Model_Prediction.md](./Model_Prediction.md) | Inference & visualization |

---

## 🏗️ Arsitektur High-Level

```mermaid
flowchart TB
    subgraph Input ["📥 Input Data"]
        IMG[/"🖼️ Gambar Coretan"/]
        TXT[/"📝 Teks Deskripsi"/]
    end

    subgraph Preprocessing ["⚙️ Preprocessing & Feature Extraction"]
        direction TB
        IMG --> INK["Ink Detection<br/>(OpenCV)"]
        INK --> BBOX["Bounding Boxes<br/>[K regions]"]
        BBOX --> RESNET["ResNet50<br/>per Region"]
        RESNET --> IMGFEAT["Region Features<br/>[B, K, 2048]"]
        
        TXT --> VA_REG["VA Regressor<br/>(Transformer)"]
        VA_REG --> VA_FEAT["Valence-Arousal<br/>[B, 2]"]
    end

    subgraph Encoders ["🔧 Modal Encoders"]
        IMGFEAT --> IMG_ENC["EncoderImagePrecomp<br/>Linear → L2Norm"]
        IMG_ENC --> IMG_SEQ["Image Sequence<br/>[B, K, 1024]"]
        
        TXT --> BERT["BERT-base"]
        BERT --> GRU["BiGRU"]
        GRU --> TXT_SEQ["Text Tokens<br/>[B, T, 1024]"]
        GRU --> TXT_CTX["Text Context<br/>[B, 1024]"]
    end

    subgraph Fusion ["🔀 Cross-Modal Fusion (ITIN)"]
        IMG_SEQ --> GATED["GatedFusionNew<br/>QKV Attention + Gating"]
        TXT_SEQ --> GATED
        GATED --> FUSED_IMG["Fused Image<br/>[B, 1024]"]
        GATED --> FUSED_TXT["Fused Text<br/>[B, 1024]"]
    end

    subgraph GlobalContext ["🌐 Global Context"]
        IMG --> RESNET18["ResNet18<br/>Global Encoder"]
        RESNET18 --> IMG_CTX["Image Context<br/>[B, 512]"]
    end

    subgraph Classification ["🎯 Dual-Branch Classifier"]
        FUSED_IMG --> CONCAT_A["Concat"]
        IMG_CTX --> CONCAT_A
        VA_FEAT --> VA_PROJ["VA Projection<br/>[B, 64]"]
        VA_PROJ --> CONCAT_A
        VA_PROJ --> CONCAT_B
        
        CONCAT_A --> FC_IMG["FC Branch A<br/>(Image)"]
        FC_IMG --> LOGITS_A["Logits A<br/>w=0.7"]
        
        FUSED_TXT --> CONCAT_B["Concat"]
        TXT_CTX --> CONCAT_B
        CONCAT_B --> FC_TXT["FC Branch B<br/>(Text)"]
        FC_TXT --> LOGITS_B["Logits B<br/>w=0.3"]
        
        LOGITS_A --> WEIGHTED["Weighted Sum"]
        LOGITS_B --> WEIGHTED
        WEIGHTED --> OUTPUT[/"🏷️ Emotion Class<br/>(Happiness/Sadness)"/]
    end

    style Input fill:#e8f5e9,stroke:#2e7d32
    style Preprocessing fill:#e3f2fd,stroke:#1565c0
    style Encoders fill:#fff3e0,stroke:#ef6c00
    style Fusion fill:#fce4ec,stroke:#c2185b
    style GlobalContext fill:#f3e5f5,stroke:#7b1fa2
    style Classification fill:#e0f2f1,stroke:#00695c
```

---

## 📊 Pipeline Lengkap

```mermaid
flowchart LR
    subgraph Stage1 ["Stage 1: Feature Extraction"]
        A1[("Dataset/<br/>Images/train/<br/>Images/test")] --> B1["extract_regions.py<br/>(ink-bbox + ResNet)"]
        B1 --> C1[("Bottom/<br/>Images/train/*.npz<br/>Images/test/*.npz")]
    end

    subgraph Stage2 ["Stage 2: VA Regressor"]
        A2[("EmoBank<br/>Dataset")] --> B2["train_va_regressor.py"]
        B2 --> C2[("Checkpoints/<br/>va_regressor/")]
    end

    subgraph Stage3 ["Stage 3: Extract VA"]
        D1[("Texts/<br/>Emotion_Train.csv<br/>Emotion_Test.csv")] --> E1["extract_va.py"]
        C2 --> E1
        E1 --> F1[("VA/<br/>va_train.csv<br/>va_test.csv")]
    end

    subgraph Stage4 ["Stage 4: Train ITIN"]
        C1 --> G1["train_itin.py"]
        F1 --> G1
        D1 --> G1
        G1 --> H1[("Checkpoints/<br/>itin_best.pt")]
        G1 --> I1[("Results/<br/>*.png")]
    end

    subgraph Stage5 ["Stage 5: Prediction"]
        J1[("Predict/<br/>Images/<br/>Texts/")] --> K1["predict.py"]
        H1 --> K1
        C2 --> K1
        K1 --> L1[/"🎯 Emotion<br/>Prediction"/]
    end

    Stage1 --> Stage4
    Stage2 --> Stage3
    Stage3 --> Stage4
    Stage4 --> Stage5

    style Stage1 fill:#e8f5e9,stroke:#2e7d32
    style Stage2 fill:#e3f2fd,stroke:#1565c0
    style Stage3 fill:#fff3e0,stroke:#ef6c00
    style Stage4 fill:#fce4ec,stroke:#c2185b
    style Stage5 fill:#e0f2f1,stroke:#00695c
```

---

## 🔍 Komponen Utama

### 1️⃣ Feature Extraction (Ink-Based)

```mermaid
flowchart LR
    A["🖼️ Image"] --> B["Grayscale"]
    B --> C["Otsu/Adaptive<br/>Binarization"]
    C --> D["Morphology<br/>Close + Open"]
    D --> E["Find Contours"]
    E --> F["Bounding Boxes"]
    F --> G["Merge Overlapping"]
    G --> H["Crop Regions"]
    H --> I["ResNet50<br/>per region"]
    I --> J[("💾 .npz<br/>[K, 2048]")]

    style A fill:#fff9c4
    style J fill:#c8e6c9
```

> 📖 Detail lengkap: [Model_FeatureExtractor.md](./Model_FeatureExtractor.md)

---

### 2️⃣ VA Regressor

```mermaid
flowchart LR
    A["📝 Text"] --> B["RoBERTa<br/>Tokenizer"]
    B --> C["Transformer<br/>Encoder"]
    C --> D["Regression<br/>Head"]
    D --> E["Valence<br/>Arousal"]

    style A fill:#fff9c4
    style E fill:#c8e6c9
```

> 📖 Detail lengkap: [Model_VARegressor.md](./Model_VARegressor.md)

---

### 3️⃣ ITIN Cross-Modal Fusion

```mermaid
flowchart LR
    A["Image Regions<br/>[B, K, D]"] --> C["Cross-Modal<br/>QKV Attention"]
    B["Text Tokens<br/>[B, T, D]"] --> C
    C --> D["Adaptive<br/>Gating"]
    D --> E["Fused Features<br/>[B, D]"]

    style A fill:#e3f2fd
    style B fill:#fff3e0
    style E fill:#c8e6c9
```

> 📖 Detail lengkap: [Model_ITINClassifier.md](./Model_ITINClassifier.md)

---

### 4️⃣ Dual-Branch Classifier

```mermaid
flowchart LR
    subgraph BranchA ["Branch A (w=0.7)"]
        A1["Fused + ImgCtx + VA"] --> B1["FC → Logits"]
    end
    subgraph BranchB ["Branch B (w=0.3)"]
        A2["Fused + TxtCtx + VA"] --> B2["FC → Logits"]
    end
    B1 --> C["0.7×A + 0.3×B"]
    B2 --> C
    C --> D[/"Emotion Class"/]

    style BranchA fill:#e3f2fd
    style BranchB fill:#fff3e0
    style D fill:#c8e6c9
```

---

## 📁 Struktur Direktori

```
Dataset/
├── Images/
│   ├── train/
│   │   ├── Happiness/
│   │   └── Sadness/
│   └── test/
├── Texts/
│   ├── Emotion_Train.csv
│   └── Emotion_Test.csv
├── Bottom/
│   ├── Images/train/*.npz
│   └── Images/test/*.npz
├── VA/
│   ├── va_train.csv
│   ├── va_test.csv
│   └── va_summary.json
├── Checkpoints/
│   ├── itin_best.pt
│   └── va_regressor/
├── Results/
└── Predict/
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

## 🛠️ Quick Commands

```bash
# 1. Extract ink-bbox features
python extract_regions.py --dataset_dir "./Dataset" --k 36 --backbone resnet50 --viz

# 2. Train VA regressor
python train_va_regressor.py --epochs 10 --batch_size 16 --loss_type ccc_mse

# 3. Extract VA for texts
python extract_va.py --dataset_dir "./Dataset" --va_model_dir "./Dataset/Checkpoints/va_regressor"

# 4. Train ITIN
python train_itin.py --epochs 20 --batch_size 16 --use_va --k_regions 36

# 5. Predict
python predict.py --viz --backbone resnet50 --k 36
```

---

## 📚 Referensi

- **ITIN**: Image-Text Interaction Network
- **ResNet**: Deep Residual Learning for Image Recognition
- **BERT**: Bidirectional Encoder Representations from Transformers
- **EmoBank**: Corpus untuk analisis emosi dimensional

---

> 💡 **Catatan**: Arsitektur ini menggunakan **ink-based bounding box detection** untuk mendeteksi region coretan, sehingga tidak bergantung pada object detector COCO.
