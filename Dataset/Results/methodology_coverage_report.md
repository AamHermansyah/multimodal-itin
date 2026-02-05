# Laporan Cakupan Metodologi Penelitian

Dokumen ini menganalisis apakah program yang telah dibuat sudah mencakup semua komponen metodologi penelitian yang diharapkan.

---

## Ringkasan Status

| Komponen | Status | File Terkait |
|----------|--------|--------------|
| 3.1 Arsitektur Umum Model | ✅ Tercakup | [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py) |
| 3.2 Ekstraksi Fitur Visual | ✅ Tercakup | [extract_regions.py](file:///c:/Users/Asus/Desktop/TA/Program/extract_regions.py) |
| 3.3 Ekstraksi Fitur Teks | ✅ Tercakup | [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py) |
| 3.4 Cross-Modal Alignment Module | ✅ Tercakup | [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py) |
| 3.5 Cross-Modal Gating Module | ✅ Tercakup | [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py) |
| 3.6 Integrasi Contextual Features | ✅ Tercakup | [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py) |
| 3.7 Klasifikasi Emosi | ✅ Tercakup | [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py) |

---

## Analisis Detail

### 3.1 Arsitektur Umum Model ✅

**Requirement:**
- Input: Gambar coretan + teks refleksi anak
- Backbone visual dan tekstual  
- Interaksi lintas-modal

**Implementasi:**

Class [ITINEmotionClassifier](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py#L279-L340) adalah arsitektur utama yang:

```python
# Input multimodal yang diterima:
def forward(self, region_feats: torch.Tensor,       # Fitur gambar [B, R, img_dim]
            input_ids: torch.Tensor,                 # Token teks [B, T]
            attention_mask: Optional[torch.Tensor],  # Mask attention [B, T]  
            image_tensor: torch.Tensor):             # Gambar global [B, 3, 224, 224]
```

- **Backbone Visual**: `EncoderImagePrecomp` untuk region features + `ImageGlobalEncoder` (ResNet18) untuk global context
- **Backbone Tekstual**: `BERTGRUContext` (BERT + BiGRU)
- **Interaksi Lintas-Modal**: `GatedFusionNew` untuk fusi region-word

---

### 3.2 Ekstraksi Fitur Visual ✅

**Requirement:**
- Region proposal (Faster R-CNN atau alternatif ringan)
- Representasi region coretan

**Implementasi:**

File [extract_regions.py](file:///c:/Users/Asus/Desktop/TA/Program/extract_regions.py) menggunakan:

```python
# Faster R-CNN dengan ResNet-101 FPN backbone
backbone = resnet_fpn_backbone(
    backbone_name='resnet101',
    weights=ResNet101_Weights.IMAGENET1K_V2,
    trainable_layers=3
)
model = FasterRCNN(backbone, num_classes=91)  # COCO pretrained
```

**Region Proposal & Representasi:**
- ROI Pooling: `model.roi_heads.box_roi_pool(feats, [boxes_resized], images.image_sizes)`
- Feature Dimension: 1024-dim dari `box_head`
- Output per gambar: `features [K, 1024]`, `boxes [K, 4]`, `scores [K]`

---

### 3.3 Ekstraksi Fitur Teks ✅

**Requirement:**
- Embedding kata (BERT/DistilBERT)
- Encoding konteks dengan Bi-GRU

**Implementasi:**

Class [BERTGRUContext](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py#L110-L152):

```python
class BERTGRUContext(nn.Module):
    """BERT -> BiGRU"""
    def __init__(self, bert: nn.Module, hidden_dim: int = 1024,
                 n_layers: int = 1, bidirectional: bool = True, ...):
        # BERT untuk word embedding
        self.bert = bert  # bert-base-uncased (768-dim)
        
        # BiGRU untuk context encoding
        self.gru = nn.GRU(
            input_size=768,           # BERT embedding
            hidden_size=hidden_dim,    # 1024
            bidirectional=True,        # Bi-directional
            ...
        )
    
    def forward(self, input_ids, attention_mask):
        bert_out = self.bert(input_ids, attention_mask).last_hidden_state  # [B, T, 768]
        outs, _ = self.gru(bert_out)  # [B, T, 2048] bidirectional
        
        # Average forward/backward
        outs = (outs[:, :, :self.hidden_dim] + outs[:, :, self.hidden_dim:]) / 2.0  # [B, T, 1024]
        sent_ctx = outs.mean(dim=1)  # Sentence-level context [B, 1024]
        
        return outs, sent_ctx  # token_feats, sentence_context
```

---

### 3.4 Cross-Modal Alignment Module ✅

**Requirement:**
- Pembentukan matriks afinitas region–word
- Mekanisme attention lintas modal

**Implementasi:**

Class [GatedFusionNew](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py#L173-L259) dengan fungsi `qkv_attention`:

```python
def qkv_attention(query, key, value, dropout=None):
    """
    Scaled dot-product attention:
        attn = softmax(QK^T / sqrt(dk))  # Affinity matrix
        out  = attn V
    """
    dk = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(dk)  # Affinity matrix [B, Lq, Lk]
    attn = F.softmax(scores, dim=-1)  # Normalized attention
    out = torch.matmul(attn, value)
    return out, attn

# Dalam GatedFusionNew.forward():
# Cross-modal alignment: word -> region dan region -> word
weighted_v1, _ = qkv_attention(q2, k1, v1)  # Text query, Image key/value -> [B, T, D]
weighted_v2, _ = qkv_attention(q1, k2, v2)  # Image query, Text key/value -> [B, R, D]
```

**Matriks Afinitas Region-Word:**
- `scores = torch.matmul(query, key.transpose(-2, -1))` menghasilkan matriks afinitas `[B, Region, Word]` atau `[B, Word, Region]`

---

### 3.5 Cross-Modal Gating Module ✅

**Requirement:**
- Penghitungan gate value
- Penyaringan pasangan region–word yang tidak relevan

**Implementasi:**

Dalam [GatedFusionNew.forward()](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py#L217-L259):

```python
# L2 normalize untuk gating yang stabil
fused_v1 = l2norm(fused_v1, dim=-1)
fused_v2 = l2norm(fused_v2, dim=-1)
v1n = l2norm(v1, dim=-1)
v2n = l2norm(v2, dim=-1)

# Gate value calculation: seberapa banyak informasi cross-modal yang di-mix
gate_v1 = torch.sigmoid(torch.sum(v1n * fused_v2, dim=-1, keepdim=True))  # [B, R, 1]
gate_v2 = torch.sigmoid(torch.sum(v2n * fused_v1, dim=-1, keepdim=True))  # [B, T, 1]

# Gated fusion: filter pasangan yang tidak relevan dengan nilai gate rendah
co_v1 = torch.cat([v1, fused_v2], dim=-1) * gate_v1  # Gate mengontrol kontribusi
co_v2 = torch.cat([v2, fused_v1], dim=-1) * gate_v2
```

**Mekanisme:**
- Gate bernilai mendekati 0 → pasangan region-word tidak relevan akan difilter
- Gate bernilai mendekati 1 → pasangan relevan akan dipertahankan

---

### 3.6 Integrasi Contextual Features ✅

**Requirement:**
- Visual context (CNN global)
- Textual context (sentence-level)
- Fusi berbobot

**Implementasi:**

**Visual Context - CNN Global:**
Class [ImageGlobalEncoder](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py#L155-L166):

```python
class ImageGlobalEncoder(nn.Module):
    """Global image feature extractor: returns 512-dim features from resnet18 backbone."""
    def __init__(self, resnet18: nn.Module):
        self.backbone = nn.Sequential(*list(resnet18.children())[:-1])  # [B, 512, 1, 1]
    
    def forward(self, x: torch.Tensor):
        return self.backbone(x).flatten(1)  # [B, 512]
```

**Textual Context - Sentence Level:**
Dari `BERTGRUContext.forward()`:
```python
sent_ctx = outs.mean(dim=1)  # Mean pooling -> [B, 1024]
```

**Fusi Berbobot:**
Dalam [ITINEmotionClassifier](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py#L319-L339):

```python
# Config weights
w_img_branch: float = 0.2    # weight untuk branch image
w_txt_branch: float = 0.8    # weight untuk branch text

# Forward:
# Branch A: fused + global image
logits_img = self.fc_img(torch.cat([fused, img_ctx], dim=-1))  # [fused 1024, img_ctx 512] -> logits

# Branch B: fused + text context  
logits_txt = self.fc_txt(torch.cat([fused, txt_ctx], dim=-1))  # [fused 1024, txt_ctx 1024] -> logits

# Weighted fusion
logits = self.cfg.w_img_branch * logits_img + self.cfg.w_txt_branch * logits_txt
```

---

### 3.7 Klasifikasi Emosi ✅

**Requirement:**
- Fully Connected Layer
- Softmax / Sigmoid

**Implementasi:**

**Fully Connected Layers:**
```python
# Branch A: Image-centric classification
self.fc_img = nn.Sequential(
    nn.Linear(cfg.embed_size + 512, 64),   # 1024+512=1536 -> 64
    nn.ReLU(inplace=True),
    nn.Dropout(cfg.dropout),
    nn.Linear(64, cfg.num_classes),         # 64 -> num_classes
)

# Branch B: Text-centric classification
self.fc_txt = nn.Sequential(
    nn.Linear(cfg.embed_size + cfg.hidden_dim, 64),  # 1024+1024=2048 -> 64
    nn.ReLU(inplace=True),
    nn.Dropout(cfg.dropout),
    nn.Linear(64, cfg.num_classes),                   # 64 -> num_classes
)
```

**Softmax via CrossEntropyLoss:**
Dalam [train_itin.py](file:///c:/Users/Asus/Desktop/TA/Program/train_itin.py#L586):
```python
criterion = nn.CrossEntropyLoss()  # Implicit softmax + NLL loss
```

**Explicit Softmax untuk Prediksi:**
Dalam [predict.py](file:///c:/Users/Asus/Desktop/TA/Program/predict.py#L198-L218):
```python
def predict_sample(model, ...):
    logits = model(...)
    probs = torch.softmax(logits, dim=1)  # Explicit softmax untuk probabilitas
    pred_idx = torch.argmax(probs, dim=1)
```

---

## Kesimpulan

> [!TIP]
> **Semua 7 komponen metodologi penelitian sudah tercakup dengan lengkap dalam implementasi program Anda!**

### File Utama:

| File | Fungsi |
|------|--------|
| [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py) | Arsitektur model ITIN (3.1, 3.3, 3.4, 3.5, 3.6, 3.7) |
| [extract_regions.py](file:///c:/Users/Asus/Desktop/TA/Program/extract_regions.py) | Ekstraksi fitur visual dengan Faster R-CNN (3.2) |
| [train_itin.py](file:///c:/Users/Asus/Desktop/TA/Program/train_itin.py) | Training dan evaluasi model |
| [predict.py](file:///c:/Users/Asus/Desktop/TA/Program/predict.py) | Prediksi emosi pada data baru |
| [evaluate_model.py](file:///c:/Users/Asus/Desktop/TA/Program/evaluate_model.py) | Evaluasi model terlatih |

### Arsitektur Lengkap:

```mermaid
graph TD
    subgraph Input
        A[Gambar Coretan] 
        B[Teks Refleksi]
    end
    
    subgraph "3.2 Visual Feature Extraction"
        C[Faster R-CNN ResNet-101]
        D[Region Features 36x1024]
    end
    
    subgraph "3.3 Text Feature Extraction"
        E[BERT Embedding]
        F[BiGRU Encoding]
        G[Token Features Tx1024]
    end
    
    subgraph "3.4/3.5 Cross-Modal Fusion"
        H[QKV Attention - Affinity Matrix]
        I[Gating Module]
        J[Fused Features]
    end
    
    subgraph "3.6 Contextual Integration"
        K[ResNet18 Global CNN]
        L[Sentence Context]
        M[Weighted Fusion 0.2/0.8]
    end
    
    subgraph "3.7 Classification"
        N[FC Layers]
        O[Softmax]
        P[Emotion: Happiness/Sadness]
    end
    
    A --> C --> D
    B --> E --> F --> G
    D --> H
    G --> H
    H --> I --> J
    A --> K
    F --> L
    J --> M
    K --> M
    L --> M
    M --> N --> O --> P
```
