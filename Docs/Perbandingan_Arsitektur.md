# 📊 Perbandingan Arsitektur: ITIN Referensi vs Implementasi

Dokumen ini menjelaskan **perbedaan arsitektur** antara model ITIN dari artikel ilmiah referensi dengan arsitektur yang diimplementasikan di project ini.

---

## 📋 Ringkasan Perbedaan

| # | Aspek | ITIN Referensi (Artikel) | Implementasi Kita | Alasan / Kelebihan Implementasi |
|---|-------|--------------------------|-------------------|--------------------------------|
| 1 | **Region Detection** | Faster RCNN (ResNet101 backbone) | Ink-based Bounding Box Detection (OpenCV) | Faster RCNN dilatih pada COCO (natural images) sehingga kurang cocok untuk mendeteksi goresan/coretan anak. Ink-based detection secara langsung mendeteksi area tinta tanpa perlu model deteksi objek berat, lebih ringan dan domain-specific. |
| 2 | **Region Feature Backbone** | ResNet101 (via Faster RCNN) | ResNet50 standalone per crop (2048-d) | ResNet50 lebih ringan secara komputasi namun tetap menghasilkan fitur yang cukup representatif (2048-d). Karena deteksi region sudah dilakukan oleh ink detection, tidak perlu backbone seberat ResNet101. |
| 3 | **Cross-Modal Fusion** | Single-stage attention + single gated output | **Two-stage** QKV attention + **dual** gated output | Dua tahap cross-attention memungkinkan alignment yang lebih mendalam — tahap pertama menangkap relasi awal, tahap kedua melakukan refinement. Ini meningkatkan kualitas representasi multimodal. |
| 4 | **Fused Output** | Satu vektor `C` (Fused Alignment Feature) | Dua vektor: `out_img` dan `out_txt` | Mempertahankan dua representasi terpisah memungkinkan setiap branch classifier fokus pada modalitas dominannya, sehingga informasi tidak hilang akibat kompresi ke satu vektor. |
| 5 | **Context Fusion** | Concat + MLP → F1, F2 (dua representasi) | **Dual-branch classifier** langsung dari concat | Desain lebih sederhana dan langsung — setiap branch sudah mendapat fused feature, context, dan VA yang di-concat lalu diprediksi secara independen, mengurangi parameter MLP tambahan. |
| 6 | **Final Fusion** | Weighted feature: `λ·F1 + (1-λ)·F2` → Softmax | Weighted **logits**: `0.7·logits_A + 0.3·logits_B` | Fusi di level logits (late fusion) lebih fleksibel karena setiap branch menghasilkan prediksi independen. Ini memungkinkan analisis kontribusi per-branch dan lebih robust terhadap noise pada salah satu modalitas. |
| 7 | **Valence-Arousal (VA)** | ❌ Tidak ada | ✅ VA features dari RoBERTa regressor | Menambahkan dimensi afektif (valence-arousal) dari teks deskripsi anak memberikan sinyal emosional eksplisit yang tidak ditangkap oleh fitur visual maupun semantik biasa. Ini merupakan **novelty utama**. |
| 8 | **Sequence Reduction** | Tidak ada mekanisme khusus; **sentence representation diperoleh dari Bi-GRU dan average pooling word features** | **SummaryAttn** (learned attention pooling) | SummaryAttn secara adaptif mempelajari bobot pentingnya setiap token, lebih ekspresif dibanding average pooling yang memperlakukan semua token secara sama. |
| 9 | **Residual Connection** | **Tidak digunakan dalam arsitektur ITIN** | ✅ Residual pada fusion MLP | Residual connection membantu aliran gradien saat training sehingga mempermudah optimisasi dan meningkatkan stabilitas training, terutama pada jaringan yang lebih dalam. |

---

## 🔍 Detail Perbedaan

### 1. Region Detection

```mermaid
flowchart LR
    subgraph Referensi ["📚 ITIN Referensi"]
        RI[Image] --> FRCNN["Faster RCNN\n(ResNet101 backbone)"]
        FRCNN --> RRF["Region Features"]
    end
    
    subgraph Implementasi ["🆕 Implementasi Kita"]
        MI[Image] --> GRAY["Grayscale\n+ Binarization"]
        GRAY --> MORPH["Morphology\n(Close/Open)"]
        MORPH --> CONT["Find Contours"]
        CONT --> MERGE["Merge Boxes"]
        MERGE --> CROP["Crop Regions"]
        CROP --> RESNET["ResNet50\nper Region"]
        RESNET --> MRF["Region Features"]
    end
    
    style Referensi fill:#fff3e0,stroke:#ef6c00
    style Implementasi fill:#e8f5e9,stroke:#2e7d32
```

**Penjelasan:**
- **Referensi**: Menggunakan **Faster RCNN** dengan backbone **ResNet101** yang sudah di-pretrain pada COCO dataset untuk mendeteksi objek dan mengekstrak fitur region.
- **Implementasi**: Menggunakan **ink-based bounding box detection** berbasis OpenCV — mendeteksi area tinta pada gambar coretan anak melalui binarisasi, morfologi, dan deteksi kontur. Setiap region yang terdeteksi kemudian di-crop dan diekstrak fiturnya menggunakan **ResNet50** yang berdiri sendiri (bukan bagian dari Faster RCNN).

> [!IMPORTANT]
> Perubahan ini dilakukan karena domain gambar yang berbeda — coretan anak bukan natural image yang cocok untuk Faster RCNN berbasis COCO. Ink-based detection lebih sesuai untuk mendeteksi goresan/coretan.

---

### 2. Cross-Modal Fusion (Perbedaan Struktural Terbesar)

#### Referensi: Single-Stage + Single Output

```mermaid
flowchart TB
    RE["Region Embeddings"] --> CMA["Cross Modal Alignment\n(Attention)"]
    WF["Word Features"] --> CMA
    CMA --> IF["Interactive Features"]
    
    RE --> CMG["Cross Modal Gating"]
    IF --> CMG
    CMG --> C["Fused Alignment Feature\n(Satu Vektor C)"]
    
    style C fill:#c8e6c9,stroke:#2e7d32,stroke-width:3px
```

#### Implementasi: Two-Stage + Dual Output

```mermaid
flowchart TB
    subgraph Stage1 ["Stage 1: First Cross-Attention"]
        V1["Image [B,R,D]"] --> ATT1["QKV: txt→img"]
        V2["Text [B,T,D]"] --> ATT1
        V1 --> ATT2["QKV: img→txt"]
        V2 --> ATT2
        ATT1 --> WV1["weighted_v1"]
        ATT2 --> WV2["weighted_v2"]
    end
    
    subgraph Stage2 ["Stage 2: Refined Cross-Attention"]
        WV1 --> ATT3["QKV: refined"]
        WV2 --> ATT3
        WV1 --> ATT4["QKV: refined"]
        WV2 --> ATT4
        ATT3 --> FV1["fused_v1"]
        ATT4 --> FV2["fused_v2"]
    end
    
    subgraph Stage3 ["Stage 3: Gating + Reduction"]
        FV1 --> GATE["Adaptive Gates\n(σ dot product)"]
        FV2 --> GATE
        GATE --> FUSE["Concat + MLP\n+ Residual"]
        FUSE --> SUM["SummaryAttn"]
        SUM --> OUT1["out_img [B,D]"]
        SUM --> OUT2["out_txt [B,D]"]
    end
    
    style OUT1 fill:#e3f2fd,stroke:#1565c0,stroke-width:3px
    style OUT2 fill:#fff3e0,stroke:#ef6c00,stroke-width:3px
```

**Perbedaan kunci:**

| Aspek | Referensi | Implementasi | Alasan / Kelebihan Implementasi |
|-------|-----------|--------------|---------------------------------|
| Tahap alignment | 1 tahap | **2 tahap** (initial + refined) | Refinement di tahap kedua meningkatkan presisi alignment antar-modalitas |
| Output fusion | 1 vektor (`C`) | **2 vektor** (`out_img`, `out_txt`) | Representasi terpisah memungkinkan branch classifier yang lebih spesifik per modalitas |
| Gating | Gate pada alignment saja | Gate **+ concat + MLP + residual** | Residual menjaga informasi asli, MLP menambah kapasitas non-linear |
| Reduksi sequence | Tidak spesifik | **SummaryAttn** (learned pooling) | Attention pooling lebih ekspresif dibanding average pooling statis |

---

### 3. Context Fusion & Final Representasi

#### Referensi: Feature-Level Fusion

```mermaid
flowchart LR
    VC["Visual Context\n(ResNet18)"] --> CONCAT1["Concat"]
    C["Fused C"] --> CONCAT1
    CONCAT1 --> MLP1["MLP"] --> F1["F1"]
    
    TC["Text Context\n(Avg Pooling)"] --> CONCAT2["Concat"]
    C --> CONCAT2
    CONCAT2 --> MLP2["MLP"] --> F2["F2"]
    
    F1 --> WS["λ·F1 + (1-λ)·F2"]
    F2 --> WS
    WS --> F["Final Feature"]
    F --> SOFTMAX["Softmax → Label"]
    
    style WS fill:#fce4ec,stroke:#c2185b
```

#### Implementasi: Logit-Level Fusion

```mermaid
flowchart LR
    FIMG["Fused Image\n(out_img)"] --> CONCAT_A["Concat"]
    ICTX["Image Context\n(ResNet18, 512d)"] --> CONCAT_A
    VA["VA (64d)"] --> CONCAT_A
    CONCAT_A --> FC_A["FC: 1600→64→C"] --> LA["Logits A"]
    
    FTXT["Fused Text\n(out_txt)"] --> CONCAT_B["Concat"]
    TCTX["Text Context\n(mean pool, 1024d)"] --> CONCAT_B
    VA --> CONCAT_B
    CONCAT_B --> FC_B["FC: 2112→64→C"] --> LB["Logits B"]
    
    LA --> WS["0.7·A + 0.3·B"]
    LB --> WS
    WS --> OUT["Final Logits → Label"]
    
    style WS fill:#fce4ec,stroke:#c2185b
    style VA fill:#c8e6c9,stroke:#2e7d32,stroke-width:3px
```

**Perbedaan kunci:**
- **Referensi**: Menggabungkan di level **fitur** (F1, F2) → weighted sum → **satu FC** → Softmax
- **Implementasi**: Setiap branch punya **FC sendiri** yang langsung menghasilkan logits → weighted sum di level **logits**
- **Implementasi** menambahkan **VA features** ke kedua branch

---

### 4. Penambahan Valence-Arousal (VA)

Ini adalah **novelty utama** yang tidak ada di arsitektur referensi.

```mermaid
flowchart LR
    TEXT["Teks Deskripsi"] --> ROBERTA["RoBERTa-base\n(pretrained EmoBank)"]
    ROBERTA --> VA["VA Values\n[valence, arousal]"]
    VA --> PROJ["Linear(2→64)\n+ ReLU + Dropout"]
    PROJ --> VA_FEAT["VA Features\n[B, 64]"]
    
    VA_FEAT --> BA["Branch A\n(Image)"]
    VA_FEAT --> BB["Branch B\n(Text)"]
    
    style VA_FEAT fill:#c8e6c9,stroke:#2e7d32,stroke-width:3px
```

---

## 🏗️ Arsitektur Akhir Implementasi (Lengkap)

```mermaid
flowchart TB
    subgraph Input ["📥 Input"]
        I[/"🖼️ Gambar Coretan"/]
        T[/"📝 Teks Deskripsi"/]
    end

    subgraph RegionExtraction ["📦 Region Feature Extraction (Ink-Based)"]
        I --> INK["Ink Detection\n(Grayscale → Binarize → Morphology)"]
        INK --> BBOX["Bounding Boxes\n+ Merge Overlapping"]
        BBOX --> CROP["Crop K Regions"]
        CROP --> RESNET50["ResNet50\nper Region"]
        RESNET50 --> RF["Region Features\n[B, K, 2048]"]
    end

    subgraph ImageEncoding ["🖼️ Image Encoding"]
        RF --> LP["Linear Projection\n(2048 → 1024)"]
        LP --> L2["L2 Normalize"]
        L2 --> RE["Region Embeddings\n[B, K, 1024]"]
        
        I --> RESNET18["ResNet18\nGlobal Encoder"]
        RESNET18 --> VC["Visual Context\n[B, 512]"]
    end

    subgraph TextEncoding ["📝 Text Encoding"]
        T --> BERT["BERT-base\n(frozen)"]
        BERT --> DROPOUT["Dropout"]
        DROPOUT --> BIGRU["BiGRU\n(bidirectional, hidden=1024)"]
        BIGRU --> WF["Word Features\n[B, T, 1024]"]
        BIGRU --> TC["Text Context\n(Mean Pooling)\n[B, 1024]"]
    end

    subgraph VAExtraction ["💚 VA Extraction"]
        T --> ROBERTA["RoBERTa Regressor\n(pretrained EmoBank)"]
        ROBERTA --> VA["VA Values [B, 2]"]
        VA --> VAPROJ["Linear(2→64)\n+ ReLU + Dropout"]
        VAPROJ --> VAFEAT["VA Features [B, 64]"]
    end

    subgraph CrossModalFusion ["🔀 Cross-Modal Gated Fusion (Two-Stage)"]
        RE --> STAGE1["Stage 1: Cross-Attention\n(QKV Bidirectional)"]
        WF --> STAGE1
        STAGE1 --> STAGE2["Stage 2: Refined\nCross-Attention"]
        STAGE2 --> GATING["Adaptive Gating\n(σ dot product)"]
        RE --> GATING
        WF --> GATING
        GATING --> FUSMLP["Concat + MLP\n+ Residual Connection"]
        FUSMLP --> SUMATT["SummaryAttn\n(Learned Pooling)"]
        SUMATT --> FIMG["Fused Image [B, 1024]"]
        SUMATT --> FTXT["Fused Text [B, 1024]"]
    end

    subgraph DualBranch ["🎯 Dual-Branch Classifier"]
        FIMG --> CATA["Concat"]
        VC --> CATA
        VAFEAT --> CATA
        CATA --> FCA["FC Branch A\n(1600→64→C)"]
        FCA --> LA["Logits A\n(w=0.7)"]
        
        FTXT --> CATB["Concat"]
        TC --> CATB
        VAFEAT --> CATB
        CATB --> FCB["FC Branch B\n(2112→64→C)"]
        FCB --> LB["Logits B\n(w=0.3)"]
        
        LA --> WS["Weighted Sum\n0.7×A + 0.3×B"]
        LB --> WS
        WS --> OUT[/"🏷️ Emotion Class\n(Happiness / Sadness)"/]
    end

    style Input fill:#e8f5e9,stroke:#2e7d32
    style RegionExtraction fill:#e0f7fa,stroke:#00838f
    style ImageEncoding fill:#e3f2fd,stroke:#1565c0
    style TextEncoding fill:#fff3e0,stroke:#ef6c00
    style VAExtraction fill:#c8e6c9,stroke:#2e7d32
    style CrossModalFusion fill:#fce4ec,stroke:#c2185b
    style DualBranch fill:#f3e5f5,stroke:#7b1fa2
```

---

## 📐 Perbandingan Dimensi Feature

| Tahap | Referensi | Implementasi | Alasan / Kelebihan Implementasi |
|-------|-----------|--------------|---------------------------------|
| Region features | ResNet101 via FRCNN | ResNet50: **2048-d** | Lebih ringan secara komputasi, fitur 2048-d tetap representatif |
| Region embeddings | Linear → D | Linear → **1024** + L2Norm | L2 normalization menstabilkan skala fitur antar-region |
| Word embeddings | BERT-base → 768 | BERT-base → **768** | Sama dengan referensi, sudah optimal |
| Word features (after GRU) | BiGRU → D | BiGRU → **1024** (avg fwd+bwd) | Dimensi 1024 seimbang dengan region embedding |
| Visual context | ResNet18 → D | ResNet18 → **512** | ResNet18 cukup untuk global context, efisien |
| Text context | Average pooling → D | Mean pooling → **1024** | Konsisten dengan dimensi BiGRU output |
| Fused alignment | Satu vektor C | **Dua vektor** (1024 each) | Dual output memungkinkan prediksi per-branch yang independen |
| VA features | ❌ | **64-d** | Menambah sinyal afektif eksplisit sebagai novelty |
| Branch A input | [C, visual_ctx] | [fused_img, img_ctx, va] = **1600** | Informasi lebih kaya: fused + context + VA |
| Branch B input | [C, text_ctx] | [fused_txt, txt_ctx, va] = **2112** | Informasi lebih kaya: fused + context + VA |
| Final output | Softmax(F) | **Weighted sum logits → argmax** | Late fusion logits lebih fleksibel dan interpretable |

---

## ✅ Kesimpulan

Implementasi ini **terinspirasi** dari arsitektur ITIN referensi namun memiliki **beberapa modifikasi signifikan**:

1. **Ink-based detection** menggantikan Faster RCNN — lebih sesuai untuk domain coretan anak
2. **Two-stage cross-attention** dengan refined alignment — lebih mendalam dibanding referensi
3. **Dual output** dari fusion menghasilkan representasi terpisah untuk image dan text
4. **Logit-level fusion** (bukan feature-level) — setiap branch menghasilkan prediksi sendiri
5. **VA features** sebagai **novelty** utama — menambahkan dimensi afektif yang tidak ada di referensi
6. **SummaryAttn** dan **residual connection** — teknik tambahan untuk stabilitas training
