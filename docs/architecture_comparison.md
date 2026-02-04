# Perbandingan Arsitektur ITIN: Lama vs Baru (Global-Local Alignment)

Dokumen ini menjelaskan perbedaan arsitektur antara model ITIN lama dan model ITIN baru dengan fitur **Global-Local Alignment**.

---

## 1. Arsitektur Lama (Local Alignment Only)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              INPUT                                       │
│     Gambar Coretan                      Teks Refleksi Anak              │
│     [B, 3, 224, 224]                    [B, T]                          │
└──────────┬──────────────────────────────────┬───────────────────────────┘
           │                                  │
           ▼                                  ▼
┌──────────────────────┐            ┌──────────────────────┐
│   FASTER R-CNN       │            │   BERT Tokenizer     │
│   ResNet-101-FPN     │            │   bert-base-uncased  │
│   (extract_regions)  │            │                      │
└──────────┬───────────┘            └──────────┬───────────┘
           │                                   │
           ▼                                   ▼
┌──────────────────────┐            ┌──────────────────────┐
│   Region Features    │            │   BERT Embedding     │
│   [B, 36, 1024]      │            │   [B, T, 768]        │
└──────────┬───────────┘            └──────────┬───────────┘
           │                                   │
           ▼                                   ▼
┌──────────────────────┐            ┌──────────────────────┐
│   EncoderImagePrecomp│            │   BiGRU Encoding     │
│   Linear Projection  │            │   Bidirectional GRU  │
│   [B, 36, 1024]      │            │   [B, T, 1024]       │
└──────────┬───────────┘            └──────────┬───────────┘
           │                                   │
           └─────────────────┬─────────────────┘
                             │
                             ▼
           ┌─────────────────────────────────────┐
           │        LOCAL ALIGNMENT ONLY         │
           │        (GatedFusionNew)             │
           │                                     │
           │   ┌─────────────────────────────┐   │
           │   │  QKV Cross-Modal Attention  │   │
           │   │  Region ←→ Word             │   │
           │   │  Affinity Matrix            │   │
           │   └──────────────┬──────────────┘   │
           │                  │                  │
           │   ┌──────────────▼──────────────┐   │
           │   │  Gating Mechanism           │   │
           │   │  Filter irrelevant pairs    │   │
           │   └──────────────┬──────────────┘   │
           │                  │                  │
           │   ┌──────────────▼──────────────┐   │
           │   │  Summary Attention          │   │
           │   │  Reduce to [B, 1024]        │   │
           │   └──────────────┬──────────────┘   │
           └──────────────────┬──────────────────┘
                              │
                       fused [B, 1024]
                              │
    ┌─────────────────────────┼─────────────────────────┐
    │                         │                         │
    ▼                         │                         ▼
┌───────────────┐             │             ┌───────────────┐
│ ResNet18      │             │             │ Sentence Ctx  │
│ Global Image  │             │             │ Mean Pooling  │
│ [B, 512]      │             │             │ [B, 1024]     │
└───────┬───────┘             │             └───────┬───────┘
        │                     │                     │
        ▼                     ▼                     ▼
┌───────────────────┐   ┌───────────────────┐
│ Branch A          │   │ Branch B          │
│ [fused, img_ctx]  │   │ [fused, txt_ctx]  │
│ FC → logits       │   │ FC → logits       │
└─────────┬─────────┘   └─────────┬─────────┘
          │                       │
          │    ┌──────────────────┘
          ▼    ▼
    ┌─────────────────┐
    │ Weighted Sum    │
    │ 0.2×A + 0.8×B   │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │ Softmax         │
    │ → Emotion Class │
    └─────────────────┘
```

### Karakteristik Arsitektur Lama:

| Aspek | Deskripsi |
|-------|-----------|
| **Alignment** | Hanya Local (Region ↔ Word) |
| **Global Context** | Digunakan secara terpisah tanpa cross-modal interaction |
| **Kelebihan** | Baik untuk teks yang eksplisit merujuk region gambar |
| **Kelemahan** | Lemah untuk teks abstrak yang tidak merujuk region spesifik |

---

## 2. Arsitektur Baru (Global-Local Alignment)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              INPUT                                       │
│     Gambar Coretan                      Teks Refleksi Anak              │
│     [B, 3, 224, 224]                    [B, T]                          │
└──────────┬──────────────────────────────────┬───────────────────────────┘
           │                                  │
           ▼                                  ▼
┌──────────────────────┐            ┌──────────────────────┐
│   FASTER R-CNN       │            │   BERT Tokenizer     │
│   ResNet-101-FPN     │            │   bert-base-uncased  │
│   (extract_regions)  │            │                      │
└──────────┬───────────┘            └──────────┬───────────┘
           │                                   │
           ▼                                   ▼
┌──────────────────────┐            ┌──────────────────────┐
│   Region Features    │            │   BERT Embedding     │
│   [B, 36, 1024]      │            │   [B, T, 768]        │
└──────────┬───────────┘            └──────────┬───────────┘
           │                                   │
           ▼                                   ▼
┌──────────────────────┐            ┌──────────────────────┐
│   EncoderImagePrecomp│            │   BiGRU Encoding     │
│   Linear Projection  │            │   Bidirectional GRU  │
│   [B, 36, 1024]      │            │   [B, T, 1024]       │
└──────────┬───────────┘            └──────────┬───────────┘
           │                                   │
           │                                   ├──────────────────┐
           │                                   │                  │
           └─────────────────┬─────────────────┘                  │
                             │                                    │
                             ▼                                    ▼
           ┌─────────────────────────────────────┐    ┌─────────────────────┐
           │        LOCAL ALIGNMENT              │    │   Sentence Context  │
           │        (GatedFusionNew)             │    │   Mean Pooling      │
           │                                     │    │   [B, 1024]         │
           │   Region [B,36,1024] ←→ Word [B,T,1024] │    └─────────┬───────────┘
           │                                     │                  │
           │   • QKV Cross-Modal Attention       │                  │
           │   • Gating Mechanism                │                  │
           │   • Summary Attention               │                  │
           └──────────────────┬──────────────────┘                  │
                              │                                     │
                       local_fused [B, 1024]                        │
                              │                                     │
    ┌─────────────────────────┼─────────────────────────────────────┘
    │                         │                                     
    ▼                         │                                     
┌───────────────┐             │                                     
│ ResNet18      │             │                                     
│ Global Image  │             │                                     
│ [B, 512]      │             │                                     
└───────┬───────┘             │                                     
        │                     │                                     
        │     ┌───────────────┘                                     
        │     │                                                     
        ▼     ▼                                                     
┌─────────────────────────────────────────────────────────────────┐
│                    ★ NEW: GLOBAL ALIGNMENT ★                     │
│                    (GlobalCrossModalAlignment)                   │
│                                                                  │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │  Global Image [B, 512]  ←→  Sentence [B, 1024]          │   │
│   │                                                          │   │
│   │  ┌─────────────────────────────────────────────────┐    │   │
│   │  │  1. Project to common space (1024-dim)          │    │   │
│   │  │  2. Bilinear Interaction                        │    │   │
│   │  │  3. Gating Mechanism                            │    │   │
│   │  │  4. Layer Normalization                         │    │   │
│   │  └─────────────────────────────────────────────────┘    │   │
│   └──────────────────────────┬──────────────────────────────┘   │
│                              │                                   │
│                       global_fused [B, 1024]                     │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                 ★ NEW: LOCAL-GLOBAL FUSION ★                     │
│                 (LocalGlobalFusion)                              │
│                                                                  │
│   local_fused [B, 1024]  ─────┬───── global_fused [B, 1024]     │
│                               │                                  │
│                               ▼                                  │
│   ┌───────────────────────────────────────────────────────┐     │
│   │  Learnable Importance Scoring                         │     │
│   │  α = importance(local)                                │     │
│   │  β = importance(global)                               │     │
│   │  weights = softmax([α, β])  → for visualization       │     │
│   └───────────────────────────────────────────────────────┘     │
│                               │                                  │
│                               ▼                                  │
│   ┌───────────────────────────────────────────────────────┐     │
│   │  Adaptive Combination                                 │     │
│   │  combined = α × local + β × global                    │     │
│   │  fused = LayerNorm(proj(combined) + local)            │     │
│   └───────────────────────────────────────────────────────┘     │
│                               │                                  │
└───────────────────────────────┼──────────────────────────────────┘
                                │
                         fused [B, 1024]
                                │
                                ▼
          ┌─────────────────────────────────────┐
          │        CLASSIFICATION               │
          │                                     │
          │   ├── Branch A: [fused, img_ctx]    │
          │   │   └── FC → logits_img           │
          │   │                                 │
          │   └── Branch B: [fused, txt_ctx]    │
          │       └── FC → logits_txt           │
          │                                     │
          │   logits = 0.2×A + 0.8×B            │
          └──────────────────┬──────────────────┘
                             │
                             ▼
                   ┌─────────────────┐
                   │ Softmax         │
                   │ → Emotion Class │
                   │ + Alignment     │
                   │   Weights       │
                   └─────────────────┘
```

### Karakteristik Arsitektur Baru:

| Aspek | Deskripsi |
|-------|-----------|
| **Alignment** | Local (Region ↔ Word) + Global (Image ↔ Sentence) |
| **Global Context** | Digunakan dengan cross-modal bilinear interaction |
| **Adaptive Fusion** | Bobot local/global ditentukan per sample secara otomatis |
| **Visualization** | Output alignment weights untuk analisis |
| **Kelebihan** | Menangani teks eksplisit DAN abstrak |

---

## 3. Perbandingan Detail

### 3.1 Komponen yang Sama

| Komponen | Fungsi |
|----------|--------|
| Faster R-CNN | Ekstraksi region features (36 regions × 1024-dim) |
| BERT + BiGRU | Ekstraksi token features (T tokens × 1024-dim) |
| GatedFusionNew | Local alignment dengan QKV attention + gating |
| ResNet18 | Global image context (512-dim) |
| Classification Heads | Dual-branch FC dengan weighted sum |

### 3.2 Komponen Baru

| Komponen Baru | Fungsi | Dimensi |
|---------------|--------|---------|
| **GlobalCrossModalAlignment** | Cross-modal interaction pada level global | (512 + 1024) → 1024 |
| **LocalGlobalFusion** | Adaptive weighting local vs global | (1024 + 1024) → 1024 |

### 3.3 Perbedaan Aliran Data

```
ARSITEKTUR LAMA:
Region + Token → Local Alignment → fused → [fused + ctx] → Classification
                                            ↑
                        (context hanya di-concat, tidak di-align)

ARSITEKTUR BARU:
Region + Token → Local Alignment  → local_fused ─┐
                                                 ├→ Adaptive Fusion → fused → Classification
Image + Sentence → Global Alignment → global_fused ─┘
                                                 ↑
                        (context di-align cross-modal, lalu di-fuse adaptif)
```

---

## 4. Kapan Global Alignment Membantu?

### Contoh Kasus:

| Tipe Teks | Local Alignment | Global Alignment | Winner |
|-----------|----------------|------------------|--------|
| "Gambar awan hitam di atas rumah" | ✅ Baik (merujuk region spesifik) | ⚠️ Netral | Local |
| "Saya merasa sedih hari ini" | ⚠️ Lemah (tidak merujuk region) | ✅ Baik (semantik global) | Global |
| "Warna gelap menggambarkan perasaan saya" | ✅ Cukup baik | ✅ Baik | Balanced |

### Adaptive Weighting:

Model secara otomatis belajar kapan harus lebih mengandalkan:
- **Local alignment**: Ketika teks eksplisit merujuk visual
- **Global alignment**: Ketika teks abstrak/emosional

Output `alignment_weights` memungkinkan analisis per-sample.

---

## 5. Visualisasi Alignment Weights

Saat menjalankan `predict.py`, file `alignment_weights.png` akan menampilkan:

```
┌─────────────────────────────────────────────────────────────┐
│  Per-Sample Alignment          │  Average Distribution      │
│                                │                            │
│  sample1.png ████████░░ 80/20  │      ████████░░            │
│  sample2.png ███░░░░░░░ 30/70  │       Local: 55%           │
│  sample3.png █████░░░░░ 50/50  │       Global: 45%          │
│              ↑Local  ↑Global   │                            │
└─────────────────────────────────────────────────────────────┘
```

---

## 6. Ringkasan Perbedaan

| Aspek | Lama | Baru |
|-------|------|------|
| **Alignment Level** | Local only | Local + Global |
| **Global Context** | Concat only | Cross-modal aligned |
| **Fusion Strategy** | Fixed concat | Adaptive weighted |
| **Interpretability** | Limited | Alignment weights |
| **Abstract Text** | Weak | Strong |
| **Explicit Text** | Strong | Strong |
| **Model Size** | Smaller | +2 modules |
| **Backward Compat** | - | ✅ Supported |
