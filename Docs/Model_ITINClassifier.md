# 🧠 ITIN Emotion Classifier (itin_model.py)

Modul ini mengimplementasikan arsitektur **ITIN (Image-Text Interaction Network)** untuk klasifikasi emosi multimodal.

---

## 📋 Deskripsi

ITIN Emotion Classifier menggabungkan informasi dari **gambar coretan** dan **deskripsi teks** menggunakan mekanisme cross-modal attention untuk mengklasifikasi emosi (Happiness/Sadness).

---

## 🏗️ Arsitektur Lengkap

```mermaid
flowchart TB
    subgraph Inputs ["📥 Inputs"]
        IMG[/"🖼️ Image<br/>[B, 3, 224, 224]"/]
        REGION[/"📦 Region Features<br/>[B, K, 2048]"/]
        TXT[/"📝 Text<br/>[B, T]"/]
        VA[/"💚 VA Values<br/>[B, 2]"/]
    end

    subgraph ImageEncoder ["🖼️ Image Encoding"]
        REGION --> ENC_IMG["EncoderImagePrecomp<br/>Linear(2048→1024)"]
        ENC_IMG --> L2_IMG["L2 Normalize"]
        L2_IMG --> IMG_SEQ["Image Sequence<br/>[B, K, 1024]"]
        
        IMG --> RESNET18["ResNet18<br/>Global Encoder"]
        RESNET18 --> IMG_CTX["Image Context<br/>[B, 512]"]
    end

    subgraph TextEncoder ["📝 Text Encoding"]
        TXT --> BERT["BERT-base<br/>(frozen)"]
        BERT --> BERT_OUT["BERT Output<br/>[B, T, 768]"]
        BERT_OUT --> BIGRU["BiGRU<br/>(bidirectional)"]
        BIGRU --> TXT_SEQ["Text Tokens<br/>[B, T, 1024]"]
        BIGRU --> TXT_CTX["Text Context<br/>[B, 1024]"]
    end

    subgraph Fusion ["🔀 GatedFusionNew"]
        IMG_SEQ --> GATED["Cross-Modal<br/>Attention + Gating"]
        TXT_SEQ --> GATED
        GATED --> FUSED_IMG["Fused Image<br/>[B, 1024]"]
        GATED --> FUSED_TXT["Fused Text<br/>[B, 1024]"]
    end

    subgraph VAProj ["💚 VA Projection"]
        VA --> VA_FC["Linear(2→64)<br/>+ ReLU + Dropout"]
        VA_FC --> VA_FEAT["VA Features<br/>[B, 64]"]
    end

    subgraph Classification ["🎯 Dual-Branch Classifier"]
        FUSED_IMG --> CAT_A["Concat"]
        IMG_CTX --> CAT_A
        VA_FEAT --> CAT_A
        VA_FEAT --> CAT_B
        
        CAT_A --> FC_A["FC Branch A<br/>1600→64→C"]
        FC_A --> LOGITS_A["Logits A"]
        
        FUSED_TXT --> CAT_B["Concat"]
        TXT_CTX --> CAT_B
        CAT_B --> FC_B["FC Branch B<br/>2112→64→C"]
        FC_B --> LOGITS_B["Logits B"]
        
        LOGITS_A --> WEIGHTED["0.5×A + 0.5×B"]
        LOGITS_B --> WEIGHTED
        WEIGHTED --> OUTPUT[/"🏷️ Emotion Class"/]
    end

    style Inputs fill:#e8f5e9,stroke:#2e7d32
    style ImageEncoder fill:#e3f2fd,stroke:#1565c0
    style TextEncoder fill:#fff3e0,stroke:#ef6c00
    style Fusion fill:#fce4ec,stroke:#c2185b
    style VAProj fill:#c8e6c9,stroke:#2e7d32
    style Classification fill:#f3e5f5,stroke:#7b1fa2
```

---

## 🔍 Detail: EncoderImagePrecomp

```mermaid
flowchart LR
    A["Region Features<br/>[B, K, img_dim]"] --> B["Linear Layer<br/>(img_dim → embed_size)"]
    B --> C{"L2 Normalize?"}
    C -->|Yes| D["L2 Norm<br/>(dim=-1)"]
    C -->|No| E["Skip"]
    D --> F["Output<br/>[B, K, embed_size]"]
    E --> F

    style A fill:#e3f2fd
    style F fill:#c8e6c9
```

**Code:**
```python
class EncoderImagePrecomp(nn.Module):
    def __init__(self, img_dim: int, embed_size: int, no_imgnorm: bool = False):
        self.fc = nn.Linear(img_dim, embed_size)
        self.no_imgnorm = no_imgnorm
    
    def forward(self, regions: torch.Tensor):
        feat = self.fc(regions)
        if not self.no_imgnorm:
            feat = l2norm(feat, dim=-1)
        return feat
```

---

## 🔍 Detail: BERTGRUContext

```mermaid
flowchart TB
    subgraph BERT ["BERT Layer"]
        A["input_ids<br/>[B, T]"] --> B["BERT-base<br/>(frozen)"]
        C["attention_mask<br/>[B, T]"] --> B
        B --> D["last_hidden_state<br/>[B, T, 768]"]
        D --> E["Dropout"]
    end

    subgraph GRU ["BiGRU Layer"]
        E --> F["BiGRU<br/>(hidden=1024)"]
        F --> G["Forward: [B, T, 1024]<br/>Backward: [B, T, 1024]"]
        G --> H["Average<br/>Forward + Backward"]
        H --> I["Token Features<br/>[B, T, 1024]"]
        I --> J["Mean Pooling"]
        J --> K["Sentence Context<br/>[B, 1024]"]
    end

    style BERT fill:#e3f2fd
    style GRU fill:#fff3e0
```

---

## 🔍 Detail: GatedFusionNew (Cross-Modal Attention)

```mermaid
flowchart TB
    subgraph Input ["Input Modalities"]
        V1["Image Regions<br/>[B, R, D]"]
        V2["Text Tokens<br/>[B, T, D]"]
    end

    subgraph Stage1 ["Stage 1: First Alignment"]
        V1 --> Q1["img_query_fc"]
        V1 --> K1["img_key_fc"]
        V2 --> Q2["txt_query_fc"]
        V2 --> K2["txt_key_fc"]
        
        Q2 --> ATT1["QKV Attention<br/>Q=txt, K=img, V=img"]
        K1 --> ATT1
        V1 --> ATT1
        ATT1 --> WV1["weighted_v1<br/>(word→region)"]
        
        Q1 --> ATT2["QKV Attention<br/>Q=img, K=txt, V=txt"]
        K2 --> ATT2
        V2 --> ATT2
        ATT2 --> WV2["weighted_v2<br/>(region→word)"]
    end

    subgraph Stage2 ["Stage 2: Second Alignment"]
        WV1 --> WQ2["w_txt_query_fc"]
        WV1 --> WK2["w_txt_key_fc"]
        WV2 --> WQ1["w_img_query_fc"]
        WV2 --> WK1["w_img_key_fc"]
        
        WQ2 --> ATT3["QKV Attention"]
        WK1 --> ATT3
        WV2 --> ATT3
        ATT3 --> FV1["fused_v1"]
        
        WQ1 --> ATT4["QKV Attention"]
        WK2 --> ATT4
        WV1 --> ATT4
        ATT4 --> FV2["fused_v2"]
    end

    subgraph Stage3 ["Stage 3: Gating"]
        FV1 --> L2A["L2 Norm"]
        FV2 --> L2B["L2 Norm"]
        V1 --> L2C["L2 Norm"]
        V2 --> L2D["L2 Norm"]
        
        L2C --> DOT1["Dot Product"]
        L2B --> DOT1
        DOT1 --> GATE1["σ(gate_v1)"]
        
        L2D --> DOT2["Dot Product"]
        L2A --> DOT2
        DOT2 --> GATE2["σ(gate_v2)"]
    end

    subgraph Stage4 ["Stage 4: Fusion + Reduction"]
        V1 --> CAT1["Concat<br/>[v1, fused_v2]"]
        FV2 --> CAT1
        GATE1 --> CAT1
        CAT1 --> FUSE1["fuse_img MLP<br/>+ Residual"]
        FUSE1 --> SUM1["SummaryAttn"]
        SUM1 --> OUT1["out_img<br/>[B, D]"]
        
        V2 --> CAT2["Concat<br/>[v2, fused_v1]"]
        FV1 --> CAT2
        GATE2 --> CAT2
        CAT2 --> FUSE2["fuse_txt MLP<br/>+ Residual"]
        FUSE2 --> SUM2["SummaryAttn"]
        SUM2 --> OUT2["out_txt<br/>[B, D]"]
    end

    style Input fill:#e8f5e9
    style Stage1 fill:#e3f2fd
    style Stage2 fill:#fff3e0
    style Stage3 fill:#fce4ec
    style Stage4 fill:#c8e6c9
```

---

## 🔍 Detail: QKV Attention

```mermaid
flowchart LR
    Q["Query<br/>[B, Lq, D]"] --> MATMUL1["Q × K^T"]
    K["Key<br/>[B, Lk, D]"] --> MATMUL1
    MATMUL1 --> SCALE["÷ √D"]
    SCALE --> SOFTMAX["Softmax<br/>(dim=-1)"]
    SOFTMAX --> ATTN["Attention<br/>[B, Lq, Lk]"]
    ATTN --> MATMUL2["Attn × V"]
    V["Value<br/>[B, Lk, Dv]"] --> MATMUL2
    MATMUL2 --> OUT["Output<br/>[B, Lq, Dv]"]

    style Q fill:#e3f2fd
    style K fill:#e3f2fd
    style V fill:#fff3e0
    style OUT fill:#c8e6c9
```

**Formula:**
```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

---

## 🔍 Detail: SummaryAttn

```mermaid
flowchart LR
    X["Sequence<br/>[B, L, D]"] --> MLP["MLP<br/>(D→D→1)"]
    MLP --> SCORES["Scores<br/>[B, L]"]
    SCORES --> SOFTMAX["Softmax"]
    SOFTMAX --> WEIGHTS["Weights<br/>[B, L]"]
    WEIGHTS --> BMM["Weighted Sum"]
    X --> BMM
    BMM --> OUT["Summary<br/>[B, D]"]

    style X fill:#e3f2fd
    style OUT fill:#c8e6c9
```

---

## ⚙️ Konfigurasi (ITINConfig)

```python
@dataclass
class ITINConfig:
    img_dim: int = 2048          # ResNet50 feature dimension
    embed_size: int = 1024       # Shared embedding dimension
    hidden_dim: int = 1024       # GRU hidden size
    max_len: int = 100           # Max text tokens
    num_classes: int = 2         # Happiness/Sadness
    freeze_bert: bool = True     # Freeze BERT weights
    dropout: float = 0.1         # Dropout rate
    w_img_branch: float = 0.5    # Image branch weight
    w_txt_branch: float = 0.5    # Text branch weight
    use_va: bool = False         # Use VA features
    va_dim: int = 2              # VA input dimension
    va_proj_dim: int = 64        # VA projection dimension
```

---

## 🎯 Forward Pass Summary

```mermaid
sequenceDiagram
    participant Input
    participant ImgEnc as Image Encoder
    participant TxtEnc as Text Encoder
    participant Fuser as GatedFusion
    participant Classifier

    Input->>ImgEnc: region_feats [B, K, 2048]
    ImgEnc->>ImgEnc: Linear + L2Norm
    ImgEnc-->>Fuser: img_seq [B, K, 1024]

    Input->>TxtEnc: input_ids [B, T]
    TxtEnc->>TxtEnc: BERT → BiGRU
    TxtEnc-->>Fuser: txt_seq [B, T, 1024]
    TxtEnc-->>Classifier: txt_ctx [B, 1024]

    Input->>ImgEnc: image [B, 3, 224, 224]
    ImgEnc->>ImgEnc: ResNet18
    ImgEnc-->>Classifier: img_ctx [B, 512]

    Fuser->>Fuser: Cross-Modal Attention
    Fuser-->>Classifier: fused [B, 1024]

    Classifier->>Classifier: Branch A: [fused, img_ctx, va]
    Classifier->>Classifier: Branch B: [fused, txt_ctx, va]
    Classifier->>Classifier: 0.5×A + 0.5×B
    Classifier-->>Input: logits [B, C]
```

---

## 📊 Parameter Count

| Component | Parameters |
|-----------|------------|
| EncoderImagePrecomp | ~2.1M |
| BERT-base (frozen) | 110M |
| BiGRU | ~12.6M |
| GatedFusionNew | ~16.8M |
| ImageGlobalEncoder | ~11.2M |
| VA Projection | ~192 |
| FC Branches | ~0.2M |
| **Total Trainable** | ~32M |

> Note: BERT parameters are frozen by default, reducing trainable params significantly.
