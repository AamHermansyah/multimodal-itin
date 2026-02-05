# 🧠 Arsitektur ITIN Multimodal Emotion Classifier

Dokumentasi ini menjelaskan arsitektur sistem untuk **Klasifikasi Emosi Multimodal** dari coretan anak menggunakan pendekatan **ITIN (Image-Text Interaction Network)**.

---

## 📋 Ringkasan Sistem

Sistem ini mengklasifikasi emosi (Happiness/Sadness) berdasarkan:
1. **Gambar Coretan Anak** — diekstraksi sebagai global features menggunakan ResNet50
2. **Teks Deskripsi** — diproses menggunakan BERT + BiGRU
3. **Valence-Arousal (VA)** — prediksi dari teks menggunakan regressor terlatih

Kedua modalitas (gambar dan teks) digabungkan menggunakan **Cross-Modal Gated Fusion** dan diklasifikasi melalui dual-branch classifier.

---

## 🏗️ Arsitektur High-Level

```mermaid
flowchart TB
    subgraph Input ["📥 Input Data"]
        IMG[/"🖼️ Gambar Coretan"/]
        TXT[/"📝 Teks Deskripsi"/]
    end

    subgraph Preprocessing ["⚙️ Preprocessing & Feature Extraction"]
        direction LR
        IMG --> RESNET["ResNet50<br/>Global Pooling"]
        RESNET --> IMGFEAT["Image Features<br/>[B, 1, 2048]"]
        
        TXT --> VA_REG["VA Regressor<br/>(Transformer)"]
        VA_REG --> VA_FEAT["Valence-Arousal<br/>[B, 2]"]
    end

    subgraph Encoders ["🔧 Modal Encoders"]
        IMGFEAT --> IMG_ENC["EncoderImagePrecomp<br/>Linear → L2Norm"]
        IMG_ENC --> IMG_SEQ["Image Sequence<br/>[B, R, 1024]"]
        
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
        FC_IMG --> LOGITS_A["Logits A<br/>w=0.5"]
        
        FUSED_TXT --> CONCAT_B["Concat"]
        TXT_CTX --> CONCAT_B
        CONCAT_B --> FC_TXT["FC Branch B<br/>(Text)"]
        FC_TXT --> LOGITS_B["Logits B<br/>w=0.5"]
        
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
    subgraph Stage1 ["Stage 1: Persiapan Data"]
        A1[("Dataset/<br/>Images/Train/<br/>Images/Test")] --> B1["extract_regions.py"]
        B1 --> C1[("Bottom/<br/>Train/*.npz<br/>Test/*.npz")]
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

## 🔍 Detail Komponen

### 1️⃣ Feature Extraction (`extract_regions.py`)

```mermaid
flowchart LR
    A["🖼️ Image<br/>(JPG/PNG)"] --> B["PIL Load<br/>& Resize"]
    B --> C["Normalize<br/>(ImageNet)"]
    C --> D["ResNet50<br/>Backbone"]
    D --> E["Global Average<br/>Pooling"]
    E --> F["Feature Vector<br/>[1, 2048]"]
    F --> G[("💾 .npz file<br/>features, boxes,<br/>scores, hw")]

    style A fill:#fff9c4
    style G fill:#c8e6c9
```

**Penjelasan:**
- Menggunakan **ResNet50** pretrained pada ImageNet
- Menghasilkan **global features 2048-dimensi** per gambar
- Disimpan sebagai file `.npz` untuk efisiensi training

---

### 2️⃣ Valence-Arousal Regressor (`train_va_regressor.py`)

```mermaid
flowchart LR
    A["📝 Text Input"] --> B["Tokenizer<br/>(BERT-based)"]
    B --> C["Transformer<br/>(roberta-base)"]
    C --> D["Regression Head<br/>[hidden → 2]"]
    D --> E["Valence<br/>Arousal"]
    
    subgraph Training
        F[("EmoBank<br/>Dataset")] --> G["MSE + CCC<br/>Loss"]
        E --> G
        G --> H["Backprop"]
    end

    style A fill:#fff9c4
    style E fill:#c8e6c9
```

**Penjelasan:**
- Dilatih pada **EmoBank dataset** untuk memprediksi nilai valence (senang-sedih) dan arousal (tenang-semangat)
- Menggunakan **CCC (Concordance Correlation Coefficient)** + MSE loss untuk regresi yang lebih baik
- Output: 2 nilai kontinu untuk setiap teks

---

### 3️⃣ Text Encoder (BERT + BiGRU)

```mermaid
flowchart TB
    A["📝 Input Text"] --> B["BERT Tokenizer"]
    B --> C["input_ids<br/>[B, T]"]
    C --> D["BERT-base<br/>(frozen)"]
    D --> E["Token Embeddings<br/>[B, T, 768]"]
    E --> F["BiGRU<br/>(bidirectional)"]
    F --> G["Forward + Backward<br/>Average"]
    G --> H["Token Features<br/>[B, T, 1024]"]
    G --> I["Sentence Context<br/>[B, 1024]"]

    style A fill:#fff9c4
    style H fill:#bbdefb
    style I fill:#c8e6c9
```

**Penjelasan:**
- **BERT** dibekukan (frozen) untuk efisiensi
- **BiGRU** menangkap konteks sekuensial bidirectional
- Menghasilkan: token features untuk fusion dan sentence context untuk classification

---

### 4️⃣ Cross-Modal Fusion (GatedFusionNew)

```mermaid
flowchart TB
    subgraph Input
        V1["Image Regions<br/>[B, R, D]"]
        V2["Text Tokens<br/>[B, T, D]"]
    end

    subgraph FirstAlignment ["1st Alignment"]
        V1 --> Q1["Query₁"]
        V1 --> K1["Key₁"]
        V2 --> Q2["Query₂"]
        V2 --> K2["Key₂"]
        
        Q2 --> ATT1["QKV Attention<br/>(word→region)"]
        K1 --> ATT1
        V1 --> ATT1
        ATT1 --> WV1["Weighted V1<br/>[B, T, D]"]
        
        Q1 --> ATT2["QKV Attention<br/>(region→word)"]
        K2 --> ATT2
        V2 --> ATT2
        ATT2 --> WV2["Weighted V2<br/>[B, R, D]"]
    end

    subgraph SecondAlignment ["2nd Alignment (Refinement)"]
        WV1 --> WQ2["W_Query₂"]
        WV1 --> WK2["W_Key₂"]
        WV2 --> WQ1["W_Query₁"]
        WV2 --> WK1["W_Key₁"]
        
        WQ2 --> ATT3["QKV Attention"]
        WK1 --> ATT3
        WV2 --> ATT3
        ATT3 --> FV1["Fused V1"]
        
        WQ1 --> ATT4["QKV Attention"]
        WK2 --> ATT4
        WV1 --> ATT4
        ATT4 --> FV2["Fused V2"]
    end

    subgraph Gating ["Adaptive Gating"]
        FV1 --> L2_1["L2 Norm"]
        FV2 --> L2_2["L2 Norm"]
        V1 --> L2_3["L2 Norm"]
        V2 --> L2_4["L2 Norm"]
        
        L2_3 --> SIM1["Similarity"]
        L2_2 --> SIM1
        SIM1 --> GATE1["σ(gate₁)"]
        
        L2_4 --> SIM2["Similarity"]
        L2_1 --> SIM2
        SIM2 --> GATE2["σ(gate₂)"]
        
        GATE1 --> CONCAT1["Concat + Gate"]
        GATE2 --> CONCAT2["Concat + Gate"]
    end

    subgraph Output
        CONCAT1 --> FC1["Fusion MLP<br/>+ Residual"]
        CONCAT2 --> FC2["Fusion MLP<br/>+ Residual"]
        FC1 --> SUM1["SummaryAttn"]
        FC2 --> SUM2["SummaryAttn"]
        SUM1 --> OUT1["out_img<br/>[B, D]"]
        SUM2 --> OUT2["out_txt<br/>[B, D]"]
    end

    style Input fill:#fff3e0
    style FirstAlignment fill:#e3f2fd
    style SecondAlignment fill:#f3e5f5
    style Gating fill:#fce4ec
    style Output fill:#c8e6c9
```

**Penjelasan:**
- **Two-Stage Alignment**: Dua tahap cross-modal attention untuk alignment yang lebih baik
- **Adaptive Gating**: Gate menentukan seberapa besar informasi cross-modal yang dicampur
- **Residual Connection**: Menjaga informasi original dari masing-masing modalitas

---

### 5️⃣ Dual-Branch Classifier

```mermaid
flowchart LR
    subgraph BranchA ["Branch A: Image (w=0.5)"]
        A1["Fused Image<br/>[B, 1024]"] --> C1["Concat"]
        A2["Image Context<br/>[B, 512]"] --> C1
        A3["VA Features<br/>[B, 64]"] --> C1
        C1 --> D1["FC: 1600→64"]
        D1 --> E1["ReLU + Dropout"]
        E1 --> F1["FC: 64→C"]
        F1 --> G1["Logits A"]
    end

    subgraph BranchB ["Branch B: Text (w=0.5)"]
        B1["Fused Text<br/>[B, 1024]"] --> C2["Concat"]
        B2["Text Context<br/>[B, 1024]"] --> C2
        B3["VA Features<br/>[B, 64]"] --> C2
        C2 --> D2["FC: 2112→64"]
        D2 --> E2["ReLU + Dropout"]
        E2 --> F2["FC: 64→C"]
        F2 --> G2["Logits B"]
    end

    G1 --> H["0.5 × A + 0.5 × B"]
    G2 --> H
    H --> I[/"🎯 Final Logits<br/>[B, C]"/]

    style BranchA fill:#e3f2fd
    style BranchB fill:#fff3e0
    style I fill:#c8e6c9
```

**Penjelasan:**
- **Branch A (Image)**: Menggabungkan fused features dengan global image context
- **Branch B (Text)**: Menggabungkan fused features dengan text sentence context
- **Weighted Sum**: Kedua branch mendapat bobot seimbang (0.5) karena gambar coretan dan deskripsi teks sama-sama penting untuk prediksi emosi

---

## 📁 Struktur Direktori

```
Dataset/
├── Images/
│   ├── Train/
│   │   ├── Happiness/
│   │   │   └── *.jpg
│   │   └── Sadness/
│   │       └── *.jpg
│   └── Test/
│       ├── Happiness/
│       └── Sadness/
├── Texts/
│   ├── Emotion_Train.csv    # filename, text, emotion
│   └── Emotion_Test.csv
├── Bottom/
│   ├── Train/
│   │   └── *.npz            # precomputed features
│   └── Test/
├── VA/
│   ├── va_train.csv         # id, valence, arousal
│   ├── va_test.csv
│   └── va_summary.json      # statistics for normalization
├── Checkpoints/
│   ├── itin_best.pt         # trained ITIN model
│   └── va_regressor/        # trained VA regressor
├── Results/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── ...
└── Predict/
    ├── Images/
    ├── Texts/
    ├── NPZ/
    └── Visuals/
```

---

## 🔄 Alur Data Training

```mermaid
sequenceDiagram
    participant User
    participant ExtractRegions as extract_regions.py
    participant TrainVA as train_va_regressor.py
    participant ExtractVA as extract_va.py
    participant TrainITIN as train_itin.py

    Note over User,TrainITIN: Stage 1: Prepare Image Features
    User->>ExtractRegions: python extract_regions.py --k 1 --global_backbone resnet50
    ExtractRegions->>ExtractRegions: Load images from Dataset/Images/
    ExtractRegions->>ExtractRegions: Extract ResNet50 features
    ExtractRegions-->>User: Save .npz to Dataset/Bottom/

    Note over User,TrainITIN: Stage 2: Train VA Regressor
    User->>TrainVA: python train_va_regressor.py --epochs 10
    TrainVA->>TrainVA: Load EmoBank dataset
    TrainVA->>TrainVA: Train roberta-base regressor
    TrainVA-->>User: Save model to Checkpoints/va_regressor/

    Note over User,TrainITIN: Stage 3: Extract VA for Dataset
    User->>ExtractVA: python extract_va.py
    ExtractVA->>ExtractVA: Load texts from Emotion_*.csv
    ExtractVA->>ExtractVA: Predict VA using trained regressor
    ExtractVA-->>User: Save va_train.csv, va_test.csv

    Note over User,TrainITIN: Stage 4: Train ITIN Classifier
    User->>TrainITIN: python train_itin.py --use_va --epochs 20
    TrainITIN->>TrainITIN: Load .npz, texts, VA
    TrainITIN->>TrainITIN: Train ITIN model
    TrainITIN-->>User: Save itin_best.pt + evaluation plots
```

---

## 🎯 Alur Data Prediction

```mermaid
sequenceDiagram
    participant User
    participant Predict as predict.py
    participant Model as ITIN Model
    participant VAModel as VA Regressor

    User->>Predict: python predict.py --viz
    
    Note over Predict: Load Models
    Predict->>Model: Load itin_best.pt
    Predict->>VAModel: Load va_regressor/
    
    Note over Predict: Process Each Sample
    loop For each image + text pair
        Predict->>Predict: Load image
        Predict->>Predict: Generate .npz if not exists
        Predict->>Predict: Load text from .txt
        
        Predict->>VAModel: Predict VA(text)
        VAModel-->>Predict: [valence, arousal]
        
        Predict->>Model: Forward pass
        Note over Model: region_feats, input_ids,<br/>attention_mask, image_tensor, va
        Model-->>Predict: logits [B, C]
        
        Predict->>Predict: Softmax → probabilities
        Predict->>Predict: Argmax → predicted class
    end
    
    Predict-->>User: Print results + save visualizations
```

---

## 📈 Hyperparameters Default

| Parameter | Nilai | Deskripsi |
|-----------|-------|-----------|
| `img_dim` | 2048 | Dimensi fitur ResNet50 |
| `embed_size` | 1024 | Dimensi shared embedding |
| `hidden_dim` | 1024 | Hidden size BiGRU |
| `max_len` | 100 | Panjang maksimum token teks |
| `dropout` | 0.1 | Dropout rate |
| `w_img_branch` | 0.5 | Bobot branch image |
| `w_txt_branch` | 0.5 | Bobot branch text |
| `va_proj_dim` | 64 | Dimensi proyeksi VA |
| `freeze_bert` | True | Bekukan BERT weights |

---

## 🛠️ Command Reference

### Training Pipeline Lengkap

```bash
# 1. Extract global image features
python extract_regions.py --dataset_dir "./Dataset" \
    --global_backbone resnet50 --k 1 --viz

# 2. Train VA regressor (on EmoBank)
python train_va_regressor.py --epochs 10 --batch_size 16 \
    --loss_type ccc_mse --ccc_weight 0.5

# 3. Extract VA for dataset texts
python extract_va.py --dataset_dir "./Dataset" \
    --va_model_dir "./Dataset/Checkpoints/va_regressor"

# 4. Train ITIN classifier
python train_itin.py --epochs 20 --batch_size 16 \
    --use_va --k_regions 1 --img_dim 2048 --feature_mode global
```

### Prediction

```bash
python predict.py --viz \
    --viz_dir "./Dataset/Predict/Visuals" \
    --va_model_dir "./Dataset/Checkpoints/va_regressor" \
    --global_backbone resnet50 --k 1
```

---

## 📚 Referensi

- **ITIN**: Image-Text Interaction Network untuk multimodal understanding
- **ResNet**: Deep Residual Learning for Image Recognition
- **BERT**: Bidirectional Encoder Representations from Transformers
- **EmoBank**: Corpus untuk analisis emosi dimensional (Valence-Arousal)
- **CCC Loss**: Concordance Correlation Coefficient untuk regresi yang lebih robust

---

> 💡 **Catatan**: Arsitektur ini dioptimalkan untuk dataset coretan anak dengan background putih. Penggunaan global features (bukan R-CNN region features) dipilih karena coretan abstrak tidak kompatibel dengan object detector pretrained COCO.
