# 🎯 Prediction Pipeline (predict.py)

Modul ini menjalankan prediksi emosi untuk gambar dan teks baru menggunakan model ITIN yang sudah dilatih.

---

## 📋 Deskripsi

Script `predict.py` mengintegrasikan semua komponen untuk melakukan inferensi:
1. Load gambar dan ekstrak **region features** (ink-bbox, disimpan sebagai `.npz`)
2. Load teks dan prediksi VA values
3. Jalankan ITIN classifier untuk prediksi emosi

---

## 🏗️ Pipeline Prediksi

```mermaid
flowchart TB
    subgraph Input ["📥 Input"]
        IMG_DIR[/"📁 Predict/Images/<br/>*.jpg, *.png"/]
        TXT_DIR[/"📁 Predict/Texts/<br/>*.txt"/]
    end

    subgraph LoadModels ["⚙️ Load Models"]
        M1[("ITIN Model<br/>itin_best.pt")]
        M2[("VA Regressor<br/>va_regressor/")]
        M3[("ResNet Backbone<br/>(for new images)")]
    end

    subgraph ProcessImage ["🖼️ Process Image"]
        IMG_DIR --> CHECK{".npz exists in Bottom/?"}
        CHECK -->|No| GEN["Generate .npz<br/>(extract features)"]
        CHECK -->|Yes| LOAD["Load .npz"]
        GEN --> NPZ["Region Features<br/>[K, D]"]
        LOAD --> NPZ
        
        IMG_DIR --> RESIZE["Resize 224×224"]
        RESIZE --> NORM["Normalize"]
        NORM --> IMG_TENSOR["Image Tensor<br/>[1, 3, 224, 224]"]
    end

    subgraph ProcessText ["📝 Process Text"]
        TXT_DIR --> READ["Read .txt file"]
        READ --> TEXT["Text String"]
        TEXT --> VA_PRED["VA Regressor<br/>Predict"]
        VA_PRED --> VA["[valence, arousal]"]
        
        TEXT --> TOKENIZE["BERT Tokenizer"]
        TOKENIZE --> IDS["input_ids<br/>[1, T]"]
        TOKENIZE --> MASK["attention_mask<br/>[1, T]"]
    end

    subgraph Inference ["🧠 ITIN Inference"]
        NPZ --> MODEL["ITINEmotionClassifier"]
        IDS --> MODEL
        MASK --> MODEL
        IMG_TENSOR --> MODEL
        VA --> MODEL
        MODEL --> LOGITS["Logits<br/>[1, C]"]
        LOGITS --> SOFTMAX["Softmax"]
        SOFTMAX --> PROBS["Probabilities"]
        PROBS --> ARGMAX["Argmax"]
        ARGMAX --> PRED["Predicted Class"]
    end

    subgraph Output ["📤 Output"]
        PRED --> PRINT["Print Results"]
        PRED --> VIZ["Save Visualization"]
    end

    style Input fill:#e8f5e9
    style LoadModels fill:#f3e5f5
    style ProcessImage fill:#e3f2fd
    style ProcessText fill:#fff3e0
    style Inference fill:#fce4ec
    style Output fill:#c8e6c9
```

---

## 🔄 Alur Detail

```mermaid
sequenceDiagram
    participant User
    participant Script as predict.py
    participant VA as VA Regressor
    participant Global as ResNet Backbone
    participant ITIN as ITIN Classifier

    User->>Script: python predict.py --viz
    
    Note over Script: Load Models
    Script->>ITIN: Load itin_best.pt
    Script->>VA: Load va_regressor/
    Script->>Global: Load ResNet backbone (resnet50/resnet18)

    Note over Script: Setup Folders
    Script->>Script: Create Predict/Images, Texts, Bottom

    loop For each sample
        Note over Script: Process Image
        Script->>Script: Load image
        Script->>Script: Check if .npz exists in Bottom/
        alt .npz not exists
            Script->>Global: Extract features
            Global-->>Script: [K, D] features
            Script->>Script: Save to Bottom/*.npz
        end
        Script->>Script: Load Bottom/*.npz

        Note over Script: Process Text
        Script->>Script: Load .txt file
        Script->>VA: Predict VA(text)
        VA-->>Script: [valence, arousal]
        Script->>Script: Map VA to 8 labels

        Note over Script: ITIN Inference
        Script->>ITIN: Forward pass
        ITIN-->>Script: logits [1, C]
        Script->>Script: Softmax → probs
        Script->>Script: Argmax → class

        Note over Script: Output
        Script->>Script: Print result
        alt --viz enabled
            Script->>Script: Save visualization
        end
    end

    Script-->>User: Results + Visuals
```

---

## 🏷️ VA to 8-Label Mapping

Model memetakan nilai Valence-Arousal ke 8 label emosi:

```mermaid
graph TB
    subgraph Quadrant ["VA Space Quadrants"]
        Q1["High Valence<br/>High Arousal<br/>😃 Excited, Happy"]
        Q2["Low Valence<br/>High Arousal<br/>😠 Angry, Anxious"]
        Q3["Low Valence<br/>Low Arousal<br/>😢 Sad, Depressed"]
        Q4["High Valence<br/>Low Arousal<br/>😌 Calm, Content"]
    end

    subgraph Labels ["8 Labels (Output)"]
        L1["Excited"]
        L2["Happy"]
        L3["Relaxed"]
        L4["Calm"]
        L5["Tense"]
        L6["Sad"]
        L7["Depressed"]
        L8["Angry"]
    end
```

**Mapping Logic:**
```python
def level(z):
    if z >= 0.5:   return "high"
    elif z <= -0.5:return "low"
    else:          return "mid"

# z-score mode (default jika mean/std tersedia), fallback ke quantile q33/q66
# kombinasi level -> label:
# high-high: Excited, high-mid: Happy, high-low: Relaxed
# mid-low: Calm, low-high: Tense, low-mid: Sad
# low-low: Depressed, mid-high: Angry
```

---

## 📊 Visualization Output

```mermaid
flowchart LR
    subgraph Visual ["Prediction Visual"]
        A["Original Image"]
        B["Predicted Class<br/>(Happiness/Sadness)"]
        C["Confidence %"]
        D["VA Values<br/>(valence, arousal)"]
        E["VA Label<br/>(8-class)"]
        F["Text Description"]
    end

    A --> G["Combined<br/>Visualization"]
    B --> G
    C --> G
    D --> G
    E --> G
    F --> G
    G --> H[("📊 Visual.png")]

    style Visual fill:#e3f2fd
    style H fill:#c8e6c9
```

---

## ⚙️ Parameter

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| `--checkpoint` | `./Dataset/Checkpoints/itin_best.pt` | Path ke model checkpoint |
| `--viz` | False | Simpan visualisasi |
| `--viz_dir` | `./Dataset/Predict/Visuals` | Output directory |
| `--viz_samples` | 12 | Max samples to visualize |
| `--va_model_dir` | `./Dataset/Checkpoints/va_regressor` | Path VA regressor |
| `--va_stats` | `./Dataset/VA/va_summary.json` | VA statistics untuk mapping |
| `--backbone` | resnet50 | Backbone region features (alias: `--global_backbone`, `--region_backbone`) |
| `--k` | 36 | Jumlah region |

---

## 🚀 Contoh Penggunaan

```bash
# Prediksi dengan visualisasi
python predict.py \
    --viz \
    --viz_dir "./Dataset/Predict/Visuals" \
    --va_model_dir "./Dataset/Checkpoints/va_regressor" \
    --va_stats "./Dataset/VA/va_summary.json" \
    --backbone resnet50 \
    --k 36
```

---

## 📁 Struktur Input

```
Dataset/Predict/
├── Images/
│   ├── sample1.jpg
│   ├── sample2.png
│   └── ...
├── Texts/
│   ├── sample1.txt     # Harus match dengan nama image
│   ├── sample2.txt
│   └── ...
├── Bottom/              # Auto-generated (.npz)
│   ├── sample1.npz
│   └── ...
└── Visuals/             # Output visualizations
    ├── sample1_pred.png
    └── ...
```

---

## 📤 Output Format

### Console Output:
```
================================================================================
Sample: sample1
  Image: sample1.jpg
  Text:  "A child drawing of a sunny day with flowers..."
  VA:    valence=0.72, arousal=0.35
  VA Label: Happy
  
  Prediction: Happiness (confidence: 87.3%)
================================================================================
```

### Visual Output:
- Gambar dengan overlay prediksi, confidence, dan VA values
- Grid visualization untuk batch predictions
