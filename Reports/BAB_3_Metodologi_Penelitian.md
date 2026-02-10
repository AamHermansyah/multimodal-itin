# BAB 3
# METODOLOGI PENELITIAN

---

## 3.1 Metode Penelitian

Penelitian ini menggunakan **metode eksperimental** dengan pendekatan *deep learning* untuk mengembangkan sistem klasifikasi emosi berbasis gambar coretan anak (*children's doodles*) secara multimodal. Metode eksperimental dipilih karena penelitian ini bertujuan untuk menguji hipotesis bahwa integrasi fitur Valence-Arousal (VA) dapat meningkatkan akurasi klasifikasi emosi dibandingkan dengan pendekatan konvensional yang hanya mengandalkan label diskret (Russell, 1980).

Penelitian ini mengadopsi arsitektur **ITIN (Image-Text Interaction Network)** (Shen et al., 2021) yang dimodifikasi dengan penambahan komponen Valence-Arousal sebagai kontribusi utama. Pendekatan multimodal ini menggabungkan tiga sumber informasi: (1) fitur visual dari gambar coretan, (2) fitur tekstual dari deskripsi gambar, dan (3) fitur afektif dari nilai Valence-Arousal (Buechel & Hahn, 2017).

---

## 3.2 Alur Penelitian

Secara keseluruhan, penelitian ini dilaksanakan melalui beberapa tahapan yang sistematis sebagaimana ditunjukkan pada diagram berikut:

```mermaid
flowchart TB
    subgraph Tahap1 ["Tahap 1: Persiapan"]
        A1[Studi Literatur] --> A2[Pengumpulan Dataset]
        A2 --> A3[Analisis Kebutuhan Sistem]
    end
    
    subgraph Tahap2 ["Tahap 2: Pengembangan Model VA"]
        B1[Preprocessing Data EmoBank] --> B2[Training VA Regressor]
        B2 --> B3[Evaluasi Model VA]
        B3 --> B4[Ekstraksi Fitur VA]
    end
    
    subgraph Tahap3 ["Tahap 3: Pengembangan Sistem ITIN"]
        C1[Preprocessing Gambar] --> C2[Ekstraksi Fitur Region]
        C2 --> C3[Preprocessing Teks]
        C3 --> C4[Integrasi Multimodal]
        C4 --> C5[Training Classifier]
    end
    
    subgraph Tahap4 ["Tahap 4: Evaluasi"]
        D1[Pengujian Model] --> D2[Analisis Hasil]
        D2 --> D3[Penarikan Kesimpulan]
    end
    
    Tahap1 --> Tahap2
    Tahap2 --> Tahap3
    Tahap3 --> Tahap4
```

**[Gambar 3.1 Diagram Alur Penelitian]**

---

## 3.3 Dataset

### 3.3.1 Dataset Utama: KIDO (Children's Drawings Dataset)

Dataset utama yang digunakan dalam penelitian ini adalah **KIDO** (*Children's Drawings Dataset*) yang dikembangkan oleh Çiftçi et al. (2021) dan tersedia secara publik di GitHub (https://github.com/serdarciftci/KIDO). KIDO merupakan dataset gambar coretan anak yang telah dianotasi dengan label emosi, dengan karakteristik sebagai berikut:

| Parameter | Nilai |
|-----------|-------|
| **Nama Dataset** | KIDO (Children's Drawings Dataset) |
| **Jumlah Subjek** | 5.430 siswa |
| **Rentang Usia** | 6 – 14 tahun |
| **Jumlah Gambar** | 10.860 gambar |
| **Jumlah Kelas Emosi** | 2 kelas (Happy dan Sad) |
| **Data Pendukung** | Teks refleksi anak terkait alasan gambar merepresentasikan emosi tertentu |
| **Pembagian Data** | 85% data latih dan 15% data uji |

Dataset KIDO memiliki keunikan berupa adanya teks refleksi yang ditulis oleh anak-anak untuk menjelaskan mengapa gambar yang mereka buat merepresentasikan emosi tertentu (Çiftçi et al., 2021). Hal ini menjadikan KIDO sangat cocok untuk pendekatan multimodal yang menggabungkan informasi visual dan tekstual.

**[Gambar 3.2 Contoh Sampel Dataset KIDO]**

Struktur direktori dataset diorganisasikan sebagai berikut:

```
Dataset/
├── Images/
│   ├── train/
│   │   ├── Happiness/
│   │   └── Sadness/
│   └── test/
│       ├── Happiness/
│       └── Sadness/
└── Texts/
    ├── Emotion_Train.csv
    └── Emotion_Test.csv
```

### 3.3.2 Dataset Sekunder: EmoBank

Untuk melatih model regresi Valence-Arousal, penelitian ini menggunakan dataset **EmoBank** yang dikembangkan oleh Buechel dan Hahn (2017). EmoBank merupakan corpus berbahasa Inggris yang dianotasi secara dimensional untuk analisis emosi. Dataset ini dipilih karena menyediakan anotasi Valence-Arousal dalam skala kontinu yang diperlukan untuk melatih VA Regressor.

Karakteristik dataset EmoBank:

| Parameter | Nilai |
|-----------|-------|
| Jumlah sampel | ~10.000 kalimat |
| Skala Valence | 1 – 5 (negatif → positif) |
| Skala Arousal | 1 – 5 (tenang → aktif) |
| Bahasa | Inggris |

Statistik distribusi nilai VA pada dataset EmoBank (Buechel & Hahn, 2017):

| Dimensi | Min | Max | Mean | Std |
|---------|-----|-----|------|-----|
| Valence | 1.24 | 4.42 | 3.02 | 0.58 |
| Arousal | 2.48 | 4.10 | 3.14 | 0.27 |

---

## 3.4 Arsitektur Sistem

### 3.4.1 Arsitektur Keseluruhan

Sistem yang dikembangkan terdiri dari beberapa komponen utama yang terintegrasi dalam arsitektur ITIN yang dimodifikasi (Shen et al., 2021). Diagram arsitektur keseluruhan ditunjukkan pada Gambar 3.3.

```mermaid
flowchart TB
    subgraph Input ["Input Layer"]
        IMG[/"Gambar Coretan"/]
        TXT[/"Deskripsi Teks"/]
    end
    
    subgraph FeatureExtraction ["Feature Extraction"]
        IMG --> REGION["Region Feature Extractor<br/>(ResNet50 + Ink-based Detection)"]
        IMG --> GLOBAL["Global Feature Extractor<br/>(ResNet18)"]
        TXT --> BERT["BERT Encoder"]
        TXT --> VA_REG["VA Regressor<br/>(RoBERTa)"]
        
        REGION --> FEAT_R["Region Features<br/>[K × 2048]"]
        GLOBAL --> FEAT_G["Global Features<br/>[512]"]
        BERT --> BIGRU["BiGRU"]
        BIGRU --> FEAT_T["Text Features<br/>[T × 1024]"]
        VA_REG --> FEAT_VA["VA Features<br/>[2]"]
    end
    
    subgraph Fusion ["Cross-Modal Fusion"]
        FEAT_R --> GATED["GatedFusionNew<br/>(Cross-Modal Attention)"]
        FEAT_T --> GATED
        GATED --> FUSED["Fused Features"]
    end
    
    subgraph Classification ["Dual-Branch Classifier"]
        FUSED --> BRANCH_A["Image Branch"]
        FUSED --> BRANCH_B["Text Branch"]
        FEAT_G --> BRANCH_A
        FEAT_VA --> BRANCH_A
        FEAT_VA --> BRANCH_B
        
        BRANCH_A --> LOGITS["Weighted Fusion"]
        BRANCH_B --> LOGITS
        LOGITS --> OUTPUT[/"Prediksi Emosi"/]
    end
    
    Input --> FeatureExtraction
    FeatureExtraction --> Fusion
    Fusion --> Classification
```

**[Gambar 3.3 Arsitektur Sistem ITIN dengan Integrasi VA]**

### 3.4.2 Komponen Feature Extraction

#### A. Region Feature Extractor

Ekstraksi fitur region menggunakan pendekatan **ink-based detection** yang dirancang khusus untuk menangani karakteristik unik gambar coretan anak. Backbone yang digunakan adalah **ResNet50** (He et al., 2016) yang telah di-pretrain pada ImageNet. Proses ekstraksi fitur region meliputi:

```mermaid
flowchart LR
    A["Gambar Input"] --> B["Grayscale Conversion"]
    B --> C["Binarization<br/>(Otsu/Adaptive)"]
    C --> D["Morphological Operations<br/>(Dilate, Close, Open)"]
    D --> E["Contour Detection"]
    E --> F["Bounding Box Extraction"]
    F --> G["Region Cropping"]
    G --> H["ResNet50 Backbone"]
    H --> I["Region Features<br/>[K × 2048]"]
```

**[Gambar 3.4 Pipeline Ekstraksi Fitur Region]**

Parameter default untuk deteksi ink-based:

| Parameter | Nilai | Deskripsi |
|-----------|-------|-----------|
| `k` | 36 | Jumlah region per gambar |
| `backbone` | ResNet50 | Model backbone untuk ekstraksi fitur (He et al., 2016) |
| `dilate` | 7 | Ukuran kernel morfologi |
| `min_area` | 300 | Area minimum region (piksel) |
| `merge_iou` | 0.15 | Threshold IoU untuk penggabungan |

#### B. Text Encoder

Encoding teks menggunakan arsitektur **BERT** (Devlin et al., 2019) yang dikombinasikan dengan **BiGRU** (Cho et al., 2014) untuk menghasilkan representasi kontekstual:

```mermaid
flowchart LR
    A["Teks Input"] --> B["BERT Tokenizer"]
    B --> C["BERT-base<br/>(frozen)"]
    C --> D["Hidden States<br/>[B, T, 768]"]
    D --> E["BiGRU"]
    E --> F["Token Features<br/>[B, T, 1024]"]
    E --> G["Sentence Context<br/>[B, 1024]"]
```

**[Gambar 3.5 Arsitektur Text Encoder]**

#### C. VA Regressor

Model regresi Valence-Arousal menggunakan arsitektur **RoBERTa** (Liu et al., 2019) dengan regression head. RoBERTa dipilih karena performanya yang lebih baik pada tugas regresi dibandingkan BERT standar:

```mermaid
flowchart LR
    A["Teks Input"] --> B["RoBERTa Tokenizer"]
    B --> C["RoBERTa-base"]
    C --> D["[CLS] Token<br/>[768]"]
    D --> E["Linear Layer<br/>(768 → 2)"]
    E --> F["Valence"]
    E --> G["Arousal"]
```

**[Gambar 3.6 Arsitektur VA Regressor]**

### 3.4.3 Cross-Modal Fusion

Mekanisme fusi lintas modalitas menggunakan **GatedFusionNew** yang mengimplementasikan dua tahap attention dan adaptive gating. Mekanisme ini diadaptasi dari arsitektur ITIN (Shen et al., 2021):

```mermaid
flowchart TB
    subgraph Stage1 ["Tahap 1: First Alignment"]
        V1["Region Features"] --> QKV1["QKV Attention"]
        V2["Text Features"] --> QKV1
        QKV1 --> WV1["Word→Region Alignment"]
        QKV1 --> WV2["Region→Word Alignment"]
    end
    
    subgraph Stage2 ["Tahap 2: Second Alignment"]
        WV1 --> QKV2["QKV Attention"]
        WV2 --> QKV2
        QKV2 --> FV1["Refined Region"]
        QKV2 --> FV2["Refined Text"]
    end
    
    subgraph Stage3 ["Tahap 3: Gating"]
        FV1 --> GATE["Adaptive Gates<br/>(Sigmoid)"]
        FV2 --> GATE
        V1 --> GATE
        V2 --> GATE
    end
    
    subgraph Stage4 ["Tahap 4: Fusion"]
        GATE --> CAT["Concatenation + MLP"]
        CAT --> ATTN["Summary Attention"]
        ATTN --> OUT_I["Fused Image<br/>[B, 1024]"]
        ATTN --> OUT_T["Fused Text<br/>[B, 1024]"]
    end
```

**[Gambar 3.7 Mekanisme GatedFusionNew]**

Formula *scaled dot-product attention* yang digunakan (Vaswani et al., 2017):

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

### 3.4.4 Dual-Branch Classifier

Klasifikasi akhir menggunakan arsitektur dual-branch yang menggabungkan informasi dari kedua modalitas:

| Branch | Input Features | Dimensi Total |
|--------|---------------|---------------|
| Image Branch | [fused_img, img_ctx, va_proj] | 1024 + 512 + 64 = 1600 |
| Text Branch | [fused_txt, txt_ctx, va_proj] | 1024 + 1024 + 64 = 2112 |

Output akhir dihitung dengan weighted fusion:

$$\text{logits} = w_{img} \cdot \text{logits}_A + w_{txt} \cdot \text{logits}_B$$

Dengan bobot default: $w_{img} = 0.7$ dan $w_{txt} = 0.3$.

---

## 3.5 Implementasi

### 3.5.1 Lingkungan Pengembangan

Penelitian ini diimplementasikan menggunakan spesifikasi perangkat keras dan perangkat lunak sebagai berikut:

#### A. Spesifikasi Perangkat Keras

| Komponen | Spesifikasi |
|----------|-------------|
| **Laptop** | ASUS TUF Gaming F15 FX506HC |
| **Processor** | Intel Core i5-11400H @ 2.70GHz (6 Core, 12 Thread) |
| **RAM** | 16 GB |
| **Storage** | Intel SSD NVMe 512 GB (SSDPEKNU512GZ) |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |

#### B. Spesifikasi Perangkat Lunak

| Komponen | Spesifikasi |
|----------|-------------|
| **Sistem Operasi** | Windows 10/11 |
| **Bahasa Pemrograman** | Python 3.8+ |
| **Framework Deep Learning** | PyTorch (Paszke et al., 2019) |
| **Library NLP** | Hugging Face Transformers (Wolf et al., 2020) |
| **Computer Vision** | OpenCV, torchvision |
| **IDE** | Visual Studio Code |

### 3.5.2 Tahapan Implementasi

#### Tahap 1: Training VA Regressor

```mermaid
flowchart LR
    A["Load EmoBank Dataset"] --> B["Preprocessing"]
    B --> C["Train/Val Split"]
    C --> D["Training Loop"]
    D --> E["Evaluate CCC/MSE"]
    E --> F["Save Best Model"]
```

Hyperparameter training VA Regressor:

| Parameter | Nilai |
|-----------|-------|
| Base Model | RoBERTa-base (Liu et al., 2019) |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Epochs | 5 |
| Loss Function | CCC + MSE (Lin, 1989) |
| Max Sequence Length | 128 |

#### Tahap 2: Ekstraksi Fitur

Proses ekstraksi fitur dilakukan untuk setiap sampel dalam dataset:

1. **Ekstraksi Region Features**: Menggunakan ink-based detection + ResNet50 (He et al., 2016)
2. **Ekstraksi VA Features**: Menggunakan VA Regressor yang telah dilatih

Output disimpan dalam format NPZ untuk efisiensi loading.

#### Tahap 3: Training ITIN Classifier

```mermaid
flowchart LR
    A["Load Multimodal Dataset"] --> B["Initialize ITIN Model"]
    B --> C["Training Loop<br/>(CrossEntropy Loss)"]
    C --> D["Evaluate Accuracy"]
    D --> E["Save Best Checkpoint"]
    E --> F["Generate Evaluation Outputs"]
```

Hyperparameter training ITIN:

| Parameter | Nilai |
|-----------|-------|
| Learning Rate | 1e-3 |
| Batch Size | 16 |
| Epochs | 10 |
| Weight Decay | 1e-5 |
| Dropout | 0.1 |
| img_dim | 2048 |
| embed_size | 1024 |
| hidden_dim | 1024 |
| Optimizer | AdamW (Loshchilov & Hutter, 2019) |
| Scheduler | StepLR (γ=0.1, step=10) |

---

## 3.6 Evaluasi

### 3.6.1 Metrik Evaluasi

Evaluasi model dilakukan menggunakan beberapa metrik standar dalam bidang *machine learning* (Sokolova & Lapalme, 2009):

#### A. Metrik Klasifikasi

| Metrik | Formula | Deskripsi |
|--------|---------|-----------|
| Accuracy | $\frac{TP + TN}{TP + TN + FP + FN}$ | Proporsi prediksi benar |
| Precision | $\frac{TP}{TP + FP}$ | Ketepatan prediksi positif |
| Recall | $\frac{TP}{TP + FN}$ | Sensitivitas deteksi |
| F1-Score | $2 \cdot \frac{P \cdot R}{P + R}$ | Harmonic mean P dan R |

#### B. Metrik Regresi VA

| Metrik | Deskripsi |
|--------|-----------|
| MSE | Mean Squared Error |
| CCC | Concordance Correlation Coefficient (Lin, 1989) |

Formula CCC:

$$\text{CCC} = \frac{2 \rho \sigma_y \sigma_{\hat{y}}}{\sigma_y^2 + \sigma_{\hat{y}}^2 + (\mu_y - \mu_{\hat{y}})^2}$$

#### C. Metrik Kalibrasi

**Expected Calibration Error (ECE)** digunakan untuk mengukur kualitas kalibrasi model (Guo et al., 2017):

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \cdot |\text{acc}(B_m) - \text{conf}(B_m)|$$

### 3.6.2 Visualisasi Evaluasi

Sistem menghasilkan beberapa visualisasi untuk analisis:

1. **Confusion Matrix** - Distribusi prediksi vs ground truth
2. **ROC Curve** - Kurva karakteristik operasi penerima
3. **Precision-Recall Curve** - Trade-off precision dan recall
4. **Training Curves** - Grafik loss dan akurasi training
5. **Calibration Curve** - Reliability diagram (Guo et al., 2017)
6. **VA Scatter Plot** - Distribusi VA per kelas emosi
7. **Error Gallery** - Galeri sampel yang salah diklasifikasi

### 3.6.3 Skenario Pengujian

Pengujian dilakukan dengan beberapa skenario untuk memvalidasi kontribusi penelitian:

| Skenario | Deskripsi | Tujuan |
|----------|-----------|--------|
| **Baseline** | ITIN tanpa VA | Baseline perbandingan |
| **ITIN + VA** | ITIN dengan integrasi VA | Validasi kontribusi VA |
| **Ablation Study** | Variasi bobot branch | Analisis sensitivitas |

---

## 3.7 Diagram Alur Data

Berikut adalah diagram alur data lengkap dari input hingga output:

```mermaid
flowchart TB
    subgraph DataPreparation ["Persiapan Data"]
        RAW_IMG["Gambar Mentah"] --> PREPROCESS_IMG["Preprocessing<br/>(Resize, Normalize)"]
        RAW_TXT["Teks Mentah"] --> PREPROCESS_TXT["Tokenization"]
        
        PREPROCESS_IMG --> REGION_FEAT["Ekstraksi Region Features<br/>(ink-based + ResNet50)"]
        PREPROCESS_TXT --> TEXT_FEAT["BERT Encoding"]
        PREPROCESS_TXT --> VA_FEAT["VA Regression<br/>(RoBERTa)"]
        
        REGION_FEAT --> NPZ["Simpan .npz"]
        VA_FEAT --> CSV["Simpan .csv"]
    end
    
    subgraph Training ["Training Phase"]
        NPZ --> LOADER["DataLoader"]
        CSV --> LOADER
        TEXT_FEAT --> LOADER
        
        LOADER --> MODEL["ITIN Model"]
        MODEL --> LOSS["CrossEntropy Loss"]
        LOSS --> OPTIM["AdamW Optimizer"]
        OPTIM --> MODEL
    end
    
    subgraph Inference ["Inference Phase"]
        NEW_IMG["Gambar Baru"] --> PIPE["Pipeline"]
        NEW_TXT["Teks Baru"] --> PIPE
        PIPE --> TRAINED["Trained ITIN"]
        TRAINED --> PRED["Prediksi Emosi"]
        TRAINED --> CONF["Confidence Score"]
    end
```

**[Gambar 3.8 Diagram Alur Data]**

---

## 3.8 Kerangka Kerja Penelitian

Secara ringkas, kerangka kerja penelitian ini dapat diilustrasikan sebagai berikut:

```mermaid
flowchart TB
    subgraph Problem ["Permasalahan"]
        P1["Klasifikasi emosi berbasis<br/>gambar coretan anak"]
        P2["Keterbatasan pendekatan<br/>label-only"]
    end
    
    subgraph Solution ["Solusi"]
        S1["Arsitektur ITIN Multimodal<br/>(Shen et al., 2021)"]
        S2["Integrasi Fitur VA<br/>(Russell, 1980)"]
        S3["Cross-Modal Attention<br/>(Vaswani et al., 2017)"]
    end
    
    subgraph Contribution ["Kontribusi"]
        C1["Peningkatan akurasi<br/>klasifikasi emosi"]
        C2["Representasi emosi<br/>lebih kaya"]
    end
    
    Problem --> Solution
    Solution --> Contribution
```

**[Gambar 3.9 Kerangka Kerja Penelitian]**

---

## 3.9 Ringkasan

Bab ini telah menguraikan metodologi penelitian yang digunakan dalam pengembangan sistem klasifikasi emosi berbasis gambar coretan anak dengan integrasi fitur Valence-Arousal. Metodologi ini mencakup:

1. **Pengumpulan dan persiapan dataset** - Dataset KIDO (Çiftçi et al., 2021) dan EmoBank (Buechel & Hahn, 2017)
2. **Pengembangan model VA Regressor** - Berbasis RoBERTa (Liu et al., 2019) untuk ekstraksi fitur afektif
3. **Pengembangan arsitektur ITIN modifikasi** - Dengan integrasi VA ke dalam dual-branch classifier (Shen et al., 2021)
4. **Evaluasi komprehensif** - Menggunakan metrik klasifikasi, regresi, dan kalibrasi

Kebaruan utama penelitian ini terletak pada **integrasi fitur Valence-Arousal** ke dalam arsitektur multimodal, yang melengkapi pendekatan label-only dengan dimensi afektif kontinu (Russell, 1980).

---

## Daftar Pustaka

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics*, 578-585. https://doi.org/10.18653/v1/E17-2092

Cho, K., Van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 1724-1734. https://doi.org/10.3115/v1/D14-1179

Çiftçi, S., Akyüz, S., Eser, H. Y., & Sürer, E. (2021). KIDO: Emotion recognition in children's drawings using neural networks. *Children's Drawings and Emotion Recognition Dataset*. https://github.com/serdarciftci/KIDO

Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics*, 4171-4186. https://doi.org/10.18653/v1/N19-1423

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning*, 1321-1330. https://proceedings.mlr.press/v70/guo17a.html

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 770-778. https://doi.org/10.1109/CVPR.2016.90

Lin, L. I. K. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics*, *45*(1), 255-268. https://doi.org/10.2307/2532051

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., ... & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv preprint arXiv:1907.11692*. https://arxiv.org/abs/1907.11692

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *Proceedings of the International Conference on Learning Representations*. https://openreview.net/forum?id=Bkg6RiCqY7

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems*, *32*, 8026-8037. https://papers.nips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library

Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, *39*(6), 1161-1178. https://doi.org/10.1037/h0077714

Shen, X., Liu, W., Luo, Y., & Chen, Y. (2021). ITIN: Image-text interaction network for multimodal representation. *Proceedings of the 29th ACM International Conference on Multimedia*, 4321-4329. https://doi.org/10.1145/3474085.3475419

Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management*, *45*(4), 427-437. https://doi.org/10.1016/j.ipm.2009.03.002

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, *30*, 5998-6008. https://papers.nips.cc/paper/7181-attention-is-all-you-need

Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., ... & Rush, A. M. (2020). Transformers: State-of-the-art natural language processing. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, 38-45. https://doi.org/10.18653/v1/2020.emnlp-demos.6

---

**[Halaman selanjutnya: BAB 4 - Hasil dan Pembahasan]**
