# 🆕 Kebaruan Penelitian (Research Novelty)

Dokumen ini menjelaskan **kebaruan penelitian** dari sistem klasifikasi emosi berbasis gambar coretan anak (children's doodles) yang dikembangkan, dibandingkan dengan penelitian-penelitian sebelumnya.

---

## 📌 Kontribusi Utama

Penelitian ini mengintegrasikan **fitur Valence-Arousal (VA)** ke dalam arsitektur multimodal ITIN, yang belum pernah dilakukan pada penelitian klasifikasi emosi berbasis coretan anak sebelumnya.

---

## 🔍 Perbandingan dengan Penelitian Sebelumnya

```mermaid
flowchart LR
    subgraph Previous ["📚 Penelitian Sebelumnya"]
        P1["Image Features"] --> PCLASS["Classifier"]
        P2["Text Features"] --> PCLASS
        PCLASS --> PLABEL["Emotion Label<br/>(Discrete)"]
    end
    
    subgraph Ours ["🆕 Penelitian Ini"]
        O1["Image Features"] --> OCLASS["ITIN Classifier"]
        O2["Text Features"] --> OCLASS
        O3["VA Features<br/>(Valence + Arousal)"] --> OCLASS
        OCLASS --> OLABEL["Emotion Label<br/>(Enriched)"]
    end
    
    style Previous fill:#fff3e0,stroke:#ef6c00
    style Ours fill:#e8f5e9,stroke:#2e7d32
    style O3 fill:#c8e6c9,stroke:#2e7d32,stroke-width:3px
```

| Aspek | Penelitian Sebelumnya | **Penelitian Ini** |
|-------|----------------------|-------------------|
| **Input** | Gambar + Teks | Gambar + Teks + **VA** |
| **Representasi Emosi** | Label diskret saja | Label + **dimensi kontinu VA** |
| **Informasi Afektif** | Tidak ada | **Valence (pleasure) + Arousal (activation)** |
| **Sumber VA** | - | **EmoBank dataset** (1-5 scale) |
| **Model VA** | - | **RoBERTa-base** regressor |

---

## 💡 Mengapa Valence-Arousal?

### Keterbatasan Pendekatan Label-Only

Penelitian sebelumnya hanya mengandalkan **label emosi diskret** (misalnya: Happiness, Sadness), yang memiliki keterbatasan:

1. **Tidak menangkap nuansa emosi** - Emosi manusia bersifat kontinu, bukan kategorikal
2. **Ambiguitas label** - Satu gambar bisa memiliki interpretasi emosi yang berbeda
3. **Loss of information** - Proyeksi ke label diskret kehilangan informasi afektif

### Keunggulan Pendekatan VA

**Valence** dan **Arousal** adalah dua dimensi fundamental dari model afektif (Russell's Circumplex Model):

```mermaid
quadrantChart
    title Circumplex Model of Affect
    x-axis Low Valence --> High Valence
    y-axis Low Arousal --> High Arousal
    quadrant-1 Excited, Happy
    quadrant-2 Tense, Angry
    quadrant-3 Sad, Depressed
    quadrant-4 Calm, Relaxed
```

- **Valence**: Tingkat kesenangan (1 = sangat negatif, 5 = sangat positif)
- **Arousal**: Tingkat aktivasi/energi (1 = sangat tenang, 5 = sangat aktif)

---

## 🏗️ Implementasi VA dalam Arsitektur

### 1. VA Feature Extraction

```mermaid
flowchart LR
    TXT["Text Description"] --> ROBERTA["RoBERTa-base<br/>(pretrained on EmoBank)"]
    ROBERTA --> VA["VA Values<br/>[valence, arousal]"]
    
    style ROBERTA fill:#fff3e0,stroke:#ef6c00
    style VA fill:#c8e6c9,stroke:#2e7d32
```

### 2. VA Integration in ITIN

```mermaid
flowchart TB
    VA["VA Values<br/>[B, 2]"] --> PROJ["Linear(2→64)<br/>+ ReLU + Dropout"]
    PROJ --> VA_FEAT["VA Features<br/>[B, 64]"]
    
    VA_FEAT --> BRANCH_A["Image Branch<br/>[fused_img, img_ctx, va]"]
    VA_FEAT --> BRANCH_B["Text Branch<br/>[fused_txt, txt_ctx, va]"]
    
    BRANCH_A --> FC_A["FC → Logits A"]
    BRANCH_B --> FC_B["FC → Logits B"]
    
    FC_A --> FUSE["Weighted Sum"]
    FC_B --> FUSE
    FUSE --> OUT["Final Prediction"]
    
    style VA fill:#c8e6c9,stroke:#2e7d32,stroke-width:3px
    style VA_FEAT fill:#c8e6c9,stroke:#2e7d32
```

---

## 📊 Hipotesis dan Manfaat

### Hipotesis

> Integrasi fitur Valence-Arousal akan meningkatkan akurasi klasifikasi emosi karena menyediakan **informasi afektif kontinu** yang melengkapi fitur visual dan tekstual.

### Manfaat yang Diharapkan

| # | Manfaat |
|---|---------|
| 1 | **Representasi emosi lebih kaya** - VA menangkap spektrum emosi, bukan hanya kategori |
| 2 | **Mengurangi ambiguitas** - VA memberikan anchor afektif untuk interpretasi |
| 3 | **Transfer learning** - VA model pretrained pada EmoBank memberikan pengetahuan afektif |
| 4 | **Multimodal synergy** - VA melengkapi visual dan tekstual dengan dimensi afektif |

---

## 🔬 Sumber Data VA

### EmoBank Dataset

- **Sumber**: Corpus beranotasi untuk emosi dimensional
- **Skala**: 1-5 untuk Valence dan Arousal
- **Ukuran**: ~10,000 kalimat
- **Referensi**: Buechel & Hahn (2017)

### VA Statistics (dari dataset)

```
Valence: min=1.24, max=4.42, mean=3.02
Arousal: min=2.48, max=4.10, mean=3.14
```

---

## 📝 Kesimpulan

Penelitian ini berkontribusi dengan memperkenalkan **integrasi fitur Valence-Arousal** ke dalam arsitektur klasifikasi emosi multimodal untuk coretan anak. Pendekatan ini melengkapi pendekatan label-only yang digunakan penelitian sebelumnya dengan informasi afektif kontinu yang lebih kaya.

---

## 📚 Referensi

1. Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*.
2. Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. *EACL*.
3. ITIN Architecture - Image-Text Interaction Network for multimodal fusion.
