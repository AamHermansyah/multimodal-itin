# Skenario Penerapan: Pipeline Text & VA

## Pendahuluan

Dokumen ini menjelaskan secara manual (step-by-step) bagaimana **jalur teks dan Valence-Arousal (VA)** pada sistem ITIN memproses teks refleksi anak, mulai dari kalimat mentah hingga menjadi representasi fitur yang siap masuk ke modul fusi dan klasifikasi. Semua angka dan dimensi mengikuti implementasi aktual di `itin_model.py`, `extract_va.py`, dan `predict.py`.

---

## Input Awal

Sebuah teks refleksi anak yang menjelaskan gambar coretannya, misalnya:

```
"I drew a sunny day with my family playing in the park because it makes me happy."
```

- **Sumber:** Kolom teks pada file CSV dataset KIDO (`Emotion_Train.csv`)
- **Label emosi:** Happy
- **Panjang:** 16 kata

---

## BAGIAN A: Text Encoder (BERT + BiGRU)

> **Kelas:** `BERTGRUContext` di `itin_model.py`

### Tahap 1: Tokenisasi BERT

```
Input:  String teks mentah
Output: input_ids [1, T] dan attention_mask [1, T]
```

Teks diproses oleh **BERT Tokenizer** (`bert-base-uncased`) yang melakukan:

1. **Lowercasing:** Semua huruf dijadikan kecil
2. **WordPiece Tokenization:** Kata dipecah menjadi sub-kata
3. **Penambahan token spesial:** `[CLS]` di awal, `[SEP]` di akhir
4. **Padding/Truncation:** Dientensi ke `max_len = 100`

**Contoh manual:**

```
Teks asli:
  "I drew a sunny day with my family playing in the park because it makes me happy."

Setelah tokenisasi:
  [CLS] i drew a sunny day with my family playing in the park because it makes me happy . [SEP]

Token IDs (contoh):
  [101, 1045, 4850, 1037, 11560, 2154, 2007, 2026, 2155, 2652, 1999, 1996, 2380, 2138, 2009, 3084, 2033, 3407, 1012, 102, 0, 0, ..., 0]
   ↑CLS                                                                                          ↑SEP  ↑padding...

Attention Mask:
  [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, ..., 0]
   ↑ token nyata (20 token)                                         ↑ padding (80 nol)
```

**Dimensi output:**
| Komponen | Shape | Deskripsi |
|----------|-------|-----------|
| `input_ids` | [1, 100] | ID token setelah padding |
| `attention_mask` | [1, 100] | 1 = token nyata, 0 = padding |

### Tahap 2: BERT Encoding

```
Input:  input_ids [B, T=100], attention_mask [B, T=100]
Output: Hidden states [B, T=100, 768]
```

Token IDs dimasukkan ke **BERT-base** (12 layers, 768 hidden dim, 12 attention heads). BERT menghasilkan representasi kontekstual setiap token dengan memperhatikan konteks kiri DAN kanan secara bersamaan (bidirectional).

**Contoh manual (simplified untuk 3 token):**

| Token | ID | BERT Hidden State (768-dim, ditampilkan 4 nilai) |
|-------|-----|--------------------------------------------------|
| `[CLS]` | 101 | [0.12, −0.45, 0.78, 0.03, ...] |
| `i` | 1045 | [−0.22, 0.67, 0.11, −0.55, ...] |
| `drew` | 4850 | [0.34, −0.18, 0.92, 0.44, ...] |
| ... | ... | ... |
| `happy` | 3407 | [0.88, 0.71, −0.15, 0.62, ...] |
| `[SEP]` | 102 | [0.05, −0.33, 0.56, 0.19, ...] |
| `[PAD]` | 0 | [0.00, 0.00, 0.00, 0.00, ...] |

> **Catatan:** Parameter BERT **dibekukan** (`freeze_bert=True`), artinya bobot BERT tidak berubah selama pelatihan ITIN. BERT hanya berperan sebagai feature extractor tetap.

### Tahap 3: BiGRU (Bidirectional GRU)

```
Input:  BERT hidden states [B, T=100, 768]
Output: token_feats [B, T=100, 1024], sent_ctx [B, 1024]
```

Output BERT kemudian diproses oleh **Bidirectional GRU** untuk menangkap dependensi sekuensial:

#### 3.1 Forward GRU dan Backward GRU

GRU memproses sequence dari **dua arah**:
- **Forward:** `[CLS]` → `i` → `drew` → ... → `happy` → `[SEP]`
- **Backward:** `[SEP]` → `happy` → ... → `drew` → `i` → `[CLS]`

Masing-masing menghasilkan hidden state 1024-dim:
```
Forward GRU:  [B, T, 1024]
Backward GRU: [B, T, 1024]
```

#### 3.2 Penggabungan (Averaging)

```
Input:  Forward [B, T, 1024] + Backward [B, T, 1024]
Output: Token features [B, T, 1024]
```

Forward dan backward GRU di-**rata-ratakan** (bukan concatenation):

$$\text{token\_feats}_t = \frac{\overrightarrow{h_t} + \overleftarrow{h_t}}{2}$$

**Contoh manual (token "happy", posisi ke-17):**
- Forward GRU hidden: [0.55, 0.82, −0.30, 0.41, ...]
- Backward GRU hidden: [0.71, 0.64, −0.12, 0.53, ...]
- Rata-rata: [(0.55+0.71)/2, (0.82+0.64)/2, ...] = **[0.63, 0.73, −0.21, 0.47, ...]**

#### 3.3 Sentence Context (Mean Pooling)

```
Input:  Token features [B, T, 1024]
Output: Sentence context [B, 1024]
```

Semua token di-rata-ratakan sepanjang dimensi waktu:

$$\text{sent\_ctx} = \frac{1}{T} \sum_{t=1}^{T} \text{token\_feats}_t$$

Hasilnya adalah representasi **kalimat secara keseluruhan** dalam 1024 dimensi.

**Dimensi output Text Encoder:**

| Komponen | Shape | Digunakan Untuk |
|----------|-------|-----------------|
| `token_feats` (txt_seq) | [B, 100, 1024] | Input ke GatedFusionNew (alignment dengan region image) |
| `sent_ctx` (txt_ctx) | [B, 1024] | Input ke Text Branch classifier |

---

## BAGIAN B: VA Regressor (RoBERTa)

> **Fungsi:** `predict_va()` di `predict.py`, model dari `extract_va.py`

### Tahap 4: Tokenisasi RoBERTa

```
Input:  String teks mentah
Output: input_ids [1, 128], attention_mask [1, 128]
```

Teks yang **sama** juga diproses oleh **RoBERTa Tokenizer** (terpisah dari BERT tokenizer pada text encoder).

**Perbedaan dengan BERT Tokenizer:**
| Aspek | BERT Tokenizer | RoBERTa Tokenizer |
|-------|----------------|-------------------|
| Algoritma | WordPiece | Byte-Pair Encoding (BPE) |
| Case | Uncased (lowercase) | Cased (mempertahankan huruf besar) |
| Token spesial | `[CLS]`, `[SEP]` | `<s>`, `</s>` |
| Max length | 100 | 128 |

**Contoh manual:**
```
Teks asli:
  "I drew a sunny day with my family playing in the park because it makes me happy."

RoBERTa tokens:
  <s> I drew a sunny day with my family playing in the park because it makes me happy . </s>

Token IDs:
  [0, 100, 3233, 10, 26365, 183, 19, 127, 284, 328, 11, 5, 799, 142, ...]
```

### Tahap 5: Forward Pass RoBERTa + Regression Head

```
Input:  Token IDs [1, 128]
Output: VA values [2] → (Valence, Arousal)
```

Model RoBERTa-base yang telah di-*fine-tune* pada dataset **EmoBank** menghasilkan 2 nilai kontinu:

1. **RoBERTa Encoder**: Token IDs → Hidden states [1, 128, 768]
2. **Sequence Classification Head**: CLS token → Linear → **[Valence, Arousal]**

**Contoh manual:**

```
Raw output model: [0.72, 0.48]
```

### Tahap 6: Denormalisasi (Jika Diperlukan)

```
Input:  Raw predictions [Valence_norm, Arousal_norm]
Output: Nilai VA pada skala asli [1-5]
```

Jika model dilatih dengan normalisasi label, prediksi dikembalikan ke skala asli EmoBank (1-5):

$$\text{pred\_original} = \text{pred\_norm} \times \text{std} + \text{mean}$$

**Contoh manual:**

| Dimensi | Pred Norm | Mean | Std | Pred Original |
|---------|-----------|------|-----|---------------|
| Valence | 0.72 | 3.02 | 0.58 | 0.72 × 0.58 + 3.02 = **3.44** |
| Arousal | 0.48 | 3.14 | 0.27 | 0.48 × 0.27 + 3.14 = **3.27** |

### Interpretasi Nilai VA

```
Valence = 3.44 (di atas rata-rata 3.02 → cenderung positif)
Arousal = 3.27 (di atas rata-rata 3.14 → cenderung aktif)
```

Berdasarkan Circumplex Model (Russell, 1980):
- **Valence tinggi + Arousal tinggi** → kuadran 1 → emosi seperti "Happy", "Excited"
- Konsisten dengan label ground truth: **Happy** ✅

---

## BAGIAN C: Integrasi pada Model ITIN

> **Kelas:** `ITINEmotionClassifier.forward()` di `itin_model.py`

### Tahap 7: Cross-Modal Fusion (GatedFusionNew)

```
Input:  img_seq [B, 36, 1024] + txt_seq [B, 100, 1024]
Output: fused_img [B, 1024] (dipakai), fused_txt [B, 1024] (tidak dipakai)
```

Modul `GatedFusionNew` melakukan alignment dua tahap:

#### 7.1 First Alignment

```
Word→Region: Q=txt, K=img, V=img → weighted_img [B, 100, 1024]
Region→Word: Q=img, K=txt, V=txt → weighted_txt [B, 36, 1024]
```

Setiap token teks "melihat" region gambar yang paling relevan, dan sebaliknya.

**Contoh manual (simplified):**

Token "sunny" (indeks 3) menghasilkan skor atensi terhadap region:
| Region | Skor Atensi | Interpretasi |
|--------|-------------|--------------|
| Region 1 (Pohon) | 0.15 | Kurang relevan |
| Region 2 (Matahari) | **0.72** | Sangat relevan! |
| Region 3-36 (padding) | ~0.00 | Diabaikan |

Hasilnya, representasi "sunny" diperkaya dengan fitur visual matahari.

#### 7.2 Second Alignment (Refinement)

Alignment diulang sekali lagi dengan proyeksi yang telah diperbaharui, menghasilkan representasi yang lebih tajam.

#### 7.3 Gating

```
gate_img = σ(img_norm ⊙ fused_txt)  → [B, 36, 1]
gate_txt = σ(txt_norm ⊙ fused_img)  → [B, 100, 1]
```

Gate menentukan **seberapa banyak informasi lintas modal** yang diterima. Nilai gate mendekati 1 berarti informasi lintas modal sangat relevan.

#### 7.4 Summary Attention

```
Input:  Fused sequences [B, R/T, 1024]
Output: Summary vectors [B, 1024]
```

Sequence dirangkum menjadi satu vektor menggunakan learned attention weights.

**Output akhir GatedFusionNew:**
- `fused_img`: [B, **1024**] — representasi image yang telah diperkaya informasi teks
- `fused_txt`: [B, **1024**] — (tidak digunakan dalam implementasi saat ini)

### Tahap 8: VA Projection

```
Input:  VA values [B, 2] → (Valence=3.44, Arousal=3.27)
Output: VA features [B, 64]
```

Nilai VA diproyeksikan ke dimensi 64 melalui:

$$\text{va\_feat} = \text{Dropout}(\text{ReLU}(W_{va} \cdot [v, a] + b_{va}))$$

**Contoh manual:**
```
Input:  [3.44, 3.27]   → shape [1, 2]
Linear: W[64×2] × [2] + b[64]  → shape [1, 64]
ReLU:   max(0, x)      → shape [1, 64]
Dropout (0.1)           → shape [1, 64]
Output: [0.42, 0.18, 0.91, 0.00, 0.33, ...]  → shape [1, 64]
```

### Tahap 9: Dual-Branch Classification

```
Input:
  - fused_img: [B, 1024]  (dari GatedFusionNew)
  - img_ctx:   [B, 512]   (dari ResNet18 global)
  - txt_ctx:   [B, 1024]  (dari BiGRU sentence context)
  - va_feat:   [B, 64]    (dari VA Projection)

Output: logits [B, 2]  → (skor Happy, skor Sad)
```

#### Branch A — Image Branch

```
Concat: [fused_img(1024), img_ctx(512), va_feat(64)] → [B, 1600]
FC:     [1600] → Linear+ReLU+Dropout → [64] → Linear → [2]
Output: logits_img = [0.82, −0.35]
```

#### Branch B — Text Branch

```
Concat: [fused_img(1024), txt_ctx(1024), va_feat(64)] → [B, 2112]
FC:     [2112] → Linear+ReLU+Dropout → [64] → Linear → [2]
Output: logits_txt = [0.91, −0.42]
```

#### Weighted Fusion

$$\text{logits} = 0.7 \times \text{logits\_img} + 0.3 \times \text{logits\_txt}$$

**Contoh manual:**
```
logits_img = [0.82, −0.35]
logits_txt = [0.91, −0.42]

logits = 0.7 × [0.82, −0.35] + 0.3 × [0.91, −0.42]
       = [0.574, −0.245] + [0.273, −0.126]
       = [0.847, −0.371]
```

### Tahap 10: Softmax & Prediksi

```
Input:  logits [1, 2] = [0.847, −0.371]
Output: probabilities [1, 2] + predicted class
```

$$P(\text{class}_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

**Contoh manual:**
```
e^0.847 = 2.333
e^(−0.371) = 0.690
sum = 2.333 + 0.690 = 3.023

P(Happy) = 2.333 / 3.023 = 0.772  (77.2%)
P(Sad)   = 0.690 / 3.023 = 0.228  (22.8%)

Prediksi: Happy ✅ (confidence = 77.2%)
```

---

## Ringkasan Alur Lengkap Pipeline Teks & VA

```
Teks Refleksi: "I drew a sunny day with my family playing in the park..."
    │
    ├─► [BAGIAN A: Text Encoder]
    │   │
    │   ├─ Tahap 1: BERT Tokenizer → input_ids [1, 100]
    │   ├─ Tahap 2: BERT Encoding → hidden states [1, 100, 768]
    │   └─ Tahap 3: BiGRU
    │       ├─ token_feats (txt_seq) → [1, 100, 1024] → GatedFusionNew
    │       └─ sent_ctx (txt_ctx) → [1, 1024] → Text Branch
    │
    ├─► [BAGIAN B: VA Regressor]
    │   │
    │   ├─ Tahap 4: RoBERTa Tokenizer → input_ids [1, 128]
    │   ├─ Tahap 5: RoBERTa + Regression → [Valence=3.44, Arousal=3.27]
    │   └─ Tahap 6: Denormalisasi → skala 1-5
    │
    └─► [BAGIAN C: Integrasi ITIN]
        │
        ├─ Tahap 7: GatedFusionNew (img_seq + txt_seq) → fused [1, 1024]
        ├─ Tahap 8: VA Projection [2] → [64]
        ├─ Tahap 9: Dual-Branch Classifier
        │   ├─ Image Branch: [fused + img_ctx + va] → logits_img
        │   └─ Text Branch:  [fused + txt_ctx + va] → logits_txt
        │   └─ Weighted: 0.7 × img + 0.3 × txt → logits
        └─ Tahap 10: Softmax → P(Happy)=77.2%, P(Sad)=22.8%
                      Prediksi: Happy ✅
```

### Tabel Ringkasan Dimensi

| Tahap | Komponen | Shape | Deskripsi |
|-------|----------|-------|-----------|
| 1 | `input_ids` (BERT) | [B, 100] | Token IDs setelah padding |
| 2 | BERT output | [B, 100, 768] | Hidden states kontekstual |
| 3 | `txt_seq` | [B, 100, 1024] | Token features (BiGRU) |
| 3 | `txt_ctx` | [B, 1024] | Sentence context (mean pool) |
| 4 | `input_ids` (RoBERTa) | [B, 128] | Token IDs untuk VA |
| 5-6 | VA output | [B, 2] | Valence & Arousal (skala 1-5) |
| 7 | `fused_img` | [B, 1024] | Cross-modal fused representation |
| 8 | `va_feat` | [B, 64] | Projected VA features |
| 9 | `logits` | [B, 2] | Skor kelas (Happy, Sad) |
| 10 | `probs` | [B, 2] | Probabilitas setelah softmax |
