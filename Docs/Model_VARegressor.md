# 💚 VA Regressor (train_va_regressor.py)

Modul ini melatih model **Valence-Arousal Regressor** menggunakan transformer untuk memprediksi nilai emosi dimensional dari teks.

---

## 📋 Deskripsi

VA Regressor memprediksi dua nilai kontinu:
- **Valence**: Tingkat positif/negatif emosi (1 = sangat negatif, 5 = sangat positif)
- **Arousal**: Tingkat aktivasi emosi (1 = sangat tenang, 5 = sangat aktif)

> **Note**: Dataset EmoBank menggunakan skala **1-5** untuk kedua dimensi.

Model dilatih pada dataset **EmoBank** dan digunakan untuk memperkaya fitur teks dalam klasifikasi emosi.

---

## 🏗️ Arsitektur Model

```mermaid
flowchart TB
    subgraph Input ["📥 Input"]
        TXT[/"📝 Text<br/>(English)"/]
    end

    subgraph Tokenization ["🔤 Tokenization"]
        TXT --> TOK["AutoTokenizer<br/>(roberta-base)"]
        TOK --> IDS["input_ids<br/>[B, T]"]
        TOK --> MASK["attention_mask<br/>[B, T]"]
    end

    subgraph Encoder ["🧠 Transformer Encoder"]
        IDS --> ROBERTA["RoBERTa-base<br/>(pretrained)"]
        MASK --> ROBERTA
        ROBERTA --> HIDDEN["Hidden States<br/>[B, T, 768]"]
        HIDDEN --> CLS["[CLS] Token<br/>[B, 768]"]
    end

    subgraph Head ["🎯 Regression Head"]
        CLS --> FC["Linear Layer<br/>768 → 2"]
        FC --> OUT["Output<br/>[B, 2]"]
    end

    subgraph Output ["📤 Output"]
        OUT --> VAL["Valence<br/>(1 to 5)"]
        OUT --> ARO["Arousal<br/>(1 to 5)"]
    end

    style Input fill:#e8f5e9,stroke:#2e7d32
    style Tokenization fill:#e3f2fd,stroke:#1565c0
    style Encoder fill:#fff3e0,stroke:#ef6c00
    style Head fill:#fce4ec,stroke:#c2185b
    style Output fill:#c8e6c9,stroke:#2e7d32
```

---

## 📊 Training Pipeline

```mermaid
flowchart LR
    subgraph Data ["📚 Data Preparation"]
        A[("EmoBank<br/>Dataset")] --> B["Load & Split<br/>train/dev/test"]
        B --> C["Tokenize<br/>(max_len=128)"]
        C --> D["Normalize Labels (Opsional)<br/>(aktif jika --normalize_labels)"]
    end

    subgraph Training ["🏋️ Training Loop"]
        D --> E["DataLoader<br/>(batch=16)"]
        E --> F["Forward Pass"]
        F --> G["Calculate Loss<br/>(MSE + CCC)"]
        G --> H["Backward Pass"]
        H --> I["Optimizer Step<br/>(AdamW)"]
        I --> J["LR Scheduler<br/>(linear warmup)"]
    end

    subgraph Eval ["📈 Evaluation"]
        J --> K["Validation<br/>per epoch"]
        K --> L["Metrics:<br/>MSE, RMSE, Pearson,<br/>Spearman, CCC"]
        L --> M{"Best Model?"}
        M -->|Yes| N["Save Checkpoint"]
        M -->|No| E
    end

    style Data fill:#e3f2fd
    style Training fill:#fff3e0
    style Eval fill:#c8e6c9
```

---

## 📉 Loss Function

Model menggunakan kombinasi **MSE** dan **CCC (Concordance Correlation Coefficient)**:

```mermaid
flowchart LR
    subgraph MSE ["MSE Loss"]
        A["Predicted"] --> B["(pred - target)²"]
        C["Target"] --> B
        B --> D["Mean"]
    end

    subgraph CCC ["CCC Loss"]
        E["Predicted"] --> F["Correlation<br/>+ Mean Match"]
        G["Target"] --> F
        F --> H["1 - CCC"]
    end

    D --> I["Combined Loss"]
    H --> I
    I --> J["ccc_weight × CCC<br/>+ (1-ccc_weight) × MSE"]

    style MSE fill:#e3f2fd
    style CCC fill:#fce4ec
```

**Formula CCC:**
```
CCC = (2 × ρ × σ_pred × σ_target) / (σ²_pred + σ²_target + (μ_pred - μ_target)²)
```

---

## 📊 Metrik Evaluasi

| Metrik | Deskripsi | Target |
|--------|-----------|--------|
| **MSE** | Mean Squared Error | ↓ Lower is better |
| **RMSE** | Root Mean Squared Error | ↓ Lower is better |
| **Pearson r** | Linear correlation | ↑ Higher is better |
| **Spearman ρ** | Rank correlation | ↑ Higher is better |
| **CCC** | Concordance Correlation | ↑ Higher is better |

---

## ⚙️ Hyperparameters

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| `--epochs` | 5 | Jumlah epoch training |
| `--batch_size` | 16 | Batch size |
| `--lr` | 2e-5 | Learning rate |
| `AdamW weight_decay` | 0.01 | Nilai default optimizer AdamW (implicit, tidak diekspos sebagai argumen CLI) |
| `--max_len` | 128 | Panjang maksimum token |
| `--loss_type` | ccc_mse | Loss: mse/ccc/ccc_mse |
| `--ccc_weight` | 0.5 | Bobot CCC dalam combined loss |
| `--base_model` | roberta-base | Pretrained model |

---

## 🚀 Contoh Penggunaan

```bash
# Training dengan combined loss
python train_va_regressor.py \
    --epochs 10 \
    --batch_size 16 \
    --loss_type ccc_mse \
    --ccc_weight 0.5

# Training dengan pure CCC loss
python train_va_regressor.py \
    --epochs 10 \
    --loss_type ccc
```

---

## 💾 Output

```
Dataset/Checkpoints/va_regressor/
├── pytorch_model.bin       # Model weights
├── config.json            # Model config
├── tokenizer files        # tokenizer.json, tokenizer_config.json, dst
├── metrics.json           # Best epoch + best validation metrics
├── label_scale.json       # Normalization params
├── training_history.json  # Training metrics
├── va_training_curves.png # Loss/metric plots
├── va_pred_vs_true_valence.png
└── va_pred_vs_true_arousal.png
```

---

## 🔗 Integrasi dengan ITIN

VA Regressor digunakan dalam pipeline ITIN untuk:
1. **Extract VA Features** (`extract_va.py`) — Prediksi VA untuk teks dataset
2. **Prediction** (`predict.py`) — Prediksi VA real-time untuk input baru

```mermaid
flowchart LR
    A["Text Input"] --> B["VA Regressor"]
    B --> C["[valence, arousal]"]
    C --> D["VA Projection<br/>(Linear → 64-d)"]
    D --> E["Concat with<br/>Fused Features"]
    E --> F["Classification<br/>Branch"]

    style B fill:#fce4ec
    style D fill:#e3f2fd
```
