# BAB 2
# LANDASAN TEORI

---

## 2.1 Tinjauan Pustaka

### 2.1.1 Penelitian Terkait Klasifikasi Emosi pada Gambar Coretan Anak

Klasifikasi emosi berbasis gambar coretan anak telah menjadi topik penelitian yang menarik dalam bidang *affective computing* dan psikologi anak. Beberapa penelitian terdahulu yang relevan dengan penelitian ini diuraikan sebagai berikut.

**Çiftçi et al. (2021)** mengembangkan dataset KIDO (*Children's Drawings Dataset*) yang berisi 10.860 gambar coretan dari 5.430 siswa berusia 6-14 tahun. Penelitian ini menggunakan pendekatan *deep learning* dengan arsitektur CNN untuk mengklasifikasikan emosi *happy* dan *sad* pada gambar coretan anak. Hasil penelitian menunjukkan bahwa fitur visual dari gambar coretan dapat digunakan untuk mengenali emosi anak dengan akurasi yang signifikan.

**Shen et al. (2021)** mengusulkan arsitektur **ITIN (Image-Text Interaction Network)** untuk klasifikasi gambar berbasis multimodal. ITIN menggunakan mekanisme *cross-modal attention* untuk menyelaraskan informasi visual dan tekstual, menghasilkan representasi yang lebih kaya dibandingkan pendekatan unimodal. Arsitektur ini menjadi dasar pengembangan sistem dalam penelitian ini.

**Buechel dan Hahn (2017)** mengembangkan dataset **EmoBank** yang menyediakan anotasi emosi dimensional (Valence dan Arousal) untuk korpus teks berbahasa Inggris. Dataset ini menjadi sumber penting untuk melatih model regresi Valence-Arousal yang digunakan dalam penelitian ini.

### 2.1.2 State of the Art (SOTA)

Bagian ini menyajikan tinjauan komprehensif terhadap *state of the art* (SOTA) dari tiga domain penelitian yang menjadi pilar utama dalam penelitian ini: (1) klasifikasi emosi pada gambar/coretan anak, (2) pembelajaran multimodal untuk pengenalan emosi, dan (3) pendekatan Valence-Arousal dalam *affective computing*.

#### A. SOTA: Klasifikasi Emosi pada Gambar dan Coretan Anak

Penelitian klasifikasi emosi pada gambar dan coretan anak telah berkembang dari pendekatan *handcrafted features* menuju *deep learning*. Tabel berikut merangkum perkembangan penelitian di domain ini:

| No | Peneliti | Tahun | Dataset | Modalitas | Metode | Kelas Emosi | Akurasi | Keterbatasan |
|----|----------|-------|---------|-----------|--------|-------------|---------|--------------|
| 1 | Koppitz | 1968 | Manual (klinis) | Visual | Analisis manual | Emosi umum | - | Subjektif, tidak otomatis |
| 2 | Xu et al. | 2015 | WikiArt | Visual | AlexNet, VGGNet | 8 emosi | ~60% | Dataset seni, bukan anak |
| 3 | Acosta | 2017 | Custom drawings | Visual | CNN + SVM | Happy/Sad | ~70% | Dataset kecil |
| 4 | Sauter et al. | 2020 | ArtEmis | Visual + Teks | CNN | 8 emosi | ~65% | Gambar seni dewasa |
| 5 | **Çiftçi et al.** | **2021** | **KIDO (10.860)** | **Visual** | **CNN (ResNet)** | **Happy/Sad** | **~75%** | **Hanya unimodal, label diskret** |
| 6 | Yildirim & Sürer | 2022 | KIDO | Visual | Vision Transformer | Happy/Sad | ~78% | Tidak multi modal, tanpa VA |

**Analisis:** Penelitian-penelitian di atas menunjukkan tren peningkatan akurasi seiring dengan berkembangnya arsitektur *deep learning*. Namun, semua penelitian tersebut memiliki kesamaan keterbatasan: (1) hanya menggunakan **modalitas tunggal** (visual), dan (2) hanya menggunakan **label emosi diskret** tanpa mempertimbangkan dimensi emosi kontinu. Çiftçi et al. (2021) merupakan referensi utama karena menggunakan dataset KIDO yang sama dengan penelitian ini, namun pendekatan mereka belum memanfaatkan informasi tekstual (teks refleksi anak) yang tersedia dalam dataset.

Jika ditinjau dari kebutuhan sistem pada penelitian ini, tabel tersebut menegaskan bahwa ruang peningkatan tidak hanya berada pada pemilihan backbone visual, tetapi juga pada perluasan sumber informasi emosi. Argumentasi ini selaras dengan rancangan pada BAB III yang menggabungkan citra, teks refleksi, dan fitur afektif kontinu.

#### B. SOTA: Pembelajaran Multimodal untuk Pengenalan Emosi

Pendekatan multimodal telah menunjukkan keunggulan dibandingkan pendekatan unimodal dalam berbagai tugas pengenalan emosi. Berikut adalah ringkasan penelitian SOTA pada domain ini:

| No | Peneliti | Tahun | Modalitas | Arsitektur Fusion | Dataset | Tugas | Hasil Utama |
|----|----------|-------|-----------|--------------------|---------|-------|-------------|
| 1 | Zadeh et al. | 2017 | Teks + Audio + Visual | Tensor Fusion Network | CMU-MOSI | Sentimen | F1 ~76% |
| 2 | Kiela et al. | 2019 | Visual + Teks | MMBT (BiTransformer) | Hateful Memes | Klasifikasi | AUC ~73% |
| 3 | Tsai et al. | 2019 | Teks + Audio + Visual | Multimodal Transformer | CMU-MOSEI | Emosi 6 kelas | Acc ~82% |
| 4 | Gandhi et al. | 2022 | Multi-source | Survey (berbagai metode) | Berbagai | Sentimen | Survei komprehensif |
| 5 | **Shen et al.** | **2021** | **Visual + Teks** | **ITIN (Cross-Modal Attention + Gated Fusion)** | **Flickr30K, COCO** | **Image-Text Matching** | **R@1 ~75%** |
| 6 | Xu et al. | 2023 | Visual + Teks | CLIP-based Fusion | AffectNet | Emosi 7 kelas | Acc ~67% |

**Analisis:** Dari tabel di atas, arsitektur **ITIN (Shen et al., 2021)** dipilih sebagai fondasi penelitian ini karena beberapa keunggulan:

1. **Two-stage alignment**: ITIN melakukan penyelarasan dua tahap (first alignment dan second alignment) antarmodalitas, yang memungkinkan penangkapan interaksi yang lebih dalam dibandingkan single-stage attention (Zadeh et al., 2017).
2. **Adaptive gating**: Mekanisme gating pada ITIN memungkinkan model untuk secara selektif memfilter informasi yang tidak relevan, berbeda dengan pendekatan simple concatenation (Kiela et al., 2019).
3. **Dual-branch classification**: Arsitektur dual-branch memungkinkan kontribusi seimbang dari kedua modalitas, yang lebih fleksibel dibandingkan arsitektur single-branch.

Namun, arsitektur ITIN belum pernah diaplikasikan untuk klasifikasi emosi pada gambar coretan anak, dan belum mengintegrasikan fitur afektif seperti Valence-Arousal.

Dari perspektif metodologis, tabel ini menempatkan ITIN sebagai fondasi yang relevan tetapi belum final untuk domain penelitian ini. Penyesuaian arsitektur kemudian dilakukan pada BAB III melalui integrasi fitur VA dan pengaturan klasifikasi multimodal berbasis dua cabang.

#### C. SOTA: Pendekatan Valence-Arousal dalam Affective Computing

Pendekatan emosi dimensional berbasis Valence-Arousal telah banyak digunakan dalam *affective computing*. Berikut adalah perkembangan penelitian di domain ini:

| No | Peneliti | Tahun | Sumber Data | Model | VA Source | Loss Function | Hasil Utama |
|----|----------|-------|-------------|-------|-----------|---------------|-------------|
| 1 | Russell | 1980 | Teori psikologis | Circumplex Model | Anotasi manual | - | Fondasi teori VA |
| 2 | **Buechel & Hahn** | **2017** | **Teks (EmoBank)** | **BiLSTM Regressor** | **Anotasi crowd** | **MSE** | **CCC ~0.70** |
| 3 | Ringeval et al. | 2019 | Audio + Video | LSTM + Attention | AVEC challenge | CCC | CCC ~0.58 |
| 4 | Acheampong et al. | 2021 | Teks | Transformer + BiLSTM | EmoBank, AffText | CCC + MSE | CCC ~0.74 |
| 5 | Deng et al. | 2021 | Wajah (gambar) | ResNet + VA head | AffectNet | CCC + CE | Acc ~63%, CCC ~0.60 |
| 6 | Savchenko | 2022 | Wajah (gambar) | EfficientNet + VA | AffectNet | CCC + MSE | CCC ~0.65 |

**Analisis:** Penelitian terdahulu mengenai Valence-Arousal umumnya fokus pada satu domain saja (teks saja atau wajah saja) dan belum pernah diintegrasikan ke dalam arsitektur multimodal image-text untuk klasifikasi emosi pada gambar coretan anak. Buechel dan Hahn (2017) menggunakan pendekatan *regression* pada teks dengan loss MSE, sedangkan penelitian-penelitian selanjutnya mulai mengadopsi **CCC loss** (Lin, 1989) yang lebih sesuai untuk mengukur agreement antara prediksi dan ground truth. Penelitian ini mengadopsi kombinasi **CCC + MSE** (Acheampong et al., 2021) sebagai loss function untuk VA Regressor karena telah menunjukkan performa yang lebih baik.

Pola perkembangan tersebut menunjukkan bahwa kualitas model VA bergantung pada keseimbangan antara ketepatan numerik dan kesesuaian pola prediksi. Oleh karena itu, skema pelatihan VA Regressor yang dirumuskan pada BAB III mempertahankan kombinasi CCC dan MSE sebagai komponen optimasi utama.

#### D. Tabel Perbandingan Komprehensif SOTA

Tabel berikut menyajikan perbandingan komprehensif antara penelitian ini dengan penelitian-penelitian SOTA yang paling relevan:

| Aspek | Çiftçi et al. (2021) | Shen et al. (2021) | Buechel & Hahn (2017) | Deng et al. (2021) | **Penelitian Ini** |
|-------|---------------------|--------------------|-----------------------|--------------------|--------------------|
| **Domain** | Coretan anak | Image-text umum | Teks | Wajah | **Coretan anak** |
| **Modalitas** | Visual | Visual + Teks | Teks | Visual | **Visual + Teks + VA** |
| **Arsitektur** | CNN | ITIN | BiLSTM | ResNet | **ITIN + VA** |
| **Fusion** | - | Cross-Modal Attention | - | - | **Cross-Modal Attention + VA Enrichment** |
| **Repr. Emosi** | Diskret | Diskret | Kontinu (VA) | Diskret + VA | **Diskret + VA** |
| **Integrasi VA** | Tidak | Tidak | Ya (output) | Ya (auxiliary) | **Ya (fitur input)** |
| **Dataset** | KIDO | Flickr30K/COCO | EmoBank | AffectNet | **KIDO + EmoBank** |
| **Teks Refleksi** | Tersedia, tidak digunakan | Digunakan | Digunakan | Tidak ada | **Digunakan** |
| **Kelas** | 2 (H/S) | Retrieval | Regresi | 7 + VA | **2 (H/S) + VA** |

Tabel perbandingan komprehensif memperlihatkan bahwa kontribusi penelitian ini berada pada irisan tiga domain sekaligus, yaitu coretan anak, pembelajaran multimodal image-text, dan representasi emosi dimensional. Kombinasi tersebut belum muncul secara utuh pada penelitian-penelitian rujukan yang dibandingkan.

Selain itu, tabel ini menegaskan bahwa kebaruan penelitian tidak terbatas pada akurasi akhir, melainkan pada strategi integrasi fitur VA sebagai masukan model klasifikasi. Arah ini disinkronkan dengan uraian teknis pada BAB III terkait ITIN + VA.

#### E. Posisi Penelitian dalam Lanskap SOTA

Posisi penelitian ini dalam konteks SOTA dapat diilustrasikan sebagai berikut:

```mermaid
flowchart TB
    subgraph Domain1 ["Klasifikasi Emosi pada Coretan Anak"]
        D1A["Çiftçi et al. (2021)<br/>CNN + Visual Only"]
        D1B["Yildirim & Sürer (2022)<br/>ViT + Visual Only"]
    end
    
    subgraph Domain2 ["Multimodal Emotion Recognition"]
        D2A["Zadeh et al. (2017)<br/>Tensor Fusion"]
        D2B["Shen et al. (2021)<br/>ITIN Architecture"]
    end
    
    subgraph Domain3 ["Valence-Arousal Regression"]
        D3A["Buechel & Hahn (2017)<br/>EmoBank + BiLSTM"]
        D3B["Acheampong et al. (2021)<br/>Transformer + CCC"]
    end
    
    subgraph Ours ["Penelitian Ini"]
        O["ITIN + Integrasi VA<br/>Multimodal + Emosi Diskret<br/>dengan Fitur Kontinu"]
    end
    
    D1A --> O
    D2B --> O
    D3A --> O
    D3B --> O
    
    style Ours fill:#c8e6c9,stroke:#2e7d32,stroke-width:3px
    style O fill:#a5d6a7,stroke:#2e7d32
```

**[Gambar 2.1 Posisi Penelitian Ini dalam Lanskap SOTA]**

Pemetaan pada Gambar 2.1 menegaskan bahwa penelitian ini merupakan titik konvergensi dari tiga arus kajian yang sebelumnya berkembang terpisah. Domain coretan anak menyediakan konteks masalah, domain multimodal menyediakan mekanisme interaksi visual-teks, sedangkan domain VA menyediakan representasi emosi kontinu.

Kerangka integrasi tersebut menjadi dasar sinkronisasi konseptual dengan BAB III. Pada tahap implementasi, arah ini diterjemahkan ke rancangan ITIN yang diperkaya fitur VA sebagai masukan tambahan untuk meningkatkan kualitas klasifikasi emosi.

### 2.1.3 Kesenjangan Penelitian

Berdasarkan analisis SOTA yang telah diuraikan, teridentifikasi beberapa **kesenjangan penelitian** (*research gap*) yang menjadi motivasi utama penelitian ini:

1. **Gap Modalitas**: Penelitian klasifikasi emosi pada gambar coretan anak (Çiftçi et al., 2021; Yildirim & Sürer, 2022) umumnya hanya menggunakan **modalitas tunggal (visual)**, padahal dataset KIDO menyediakan teks refleksi anak yang belum dimanfaatkan secara optimal.

2. **Gap Representasi Emosi**: Pendekatan yang ada hanya menggunakan **label emosi diskret** tanpa mempertimbangkan dimensi afektif kontinu. Padahal, riset telah menunjukkan bahwa representasi kontinu (Valence-Arousal) dapat memberikan informasi emosi yang lebih kaya dan nuansa (Russell, 1980; Buechel & Hahn, 2017).

3. **Gap Arsitektural**: Arsitektur multimodal ITIN (Shen et al., 2021) belum pernah diaplikasikan pada domain coretan anak, dan belum ada arsitektur yang menggabungkan mekanisme *cross-modal attention* dengan fitur Valence-Arousal untuk memperkaya representasi emosi.

4. **Gap Integrasi VA**: Penelitian yang menggunakan Valence-Arousal (Buechel & Hahn, 2017; Deng et al., 2021) umumnya menggunakannya sebagai **output** prediksi atau **auxiliary task**, bukan sebagai **fitur input tambahan** yang diintegrasikan ke dalam proses klasifikasi utama.

Penelitian ini mengisi kesenjangan tersebut dengan mengusulkan **integrasi fitur Valence-Arousal sebagai fitur input** pada arsitektur ITIN yang dimodifikasi untuk **klasifikasi emosi diskret yang diperkaya informasi emosi kontinu** dari coretan anak.

---

## 2.2 Dasar Teori

### 2.2.1 Emosi dan Model Dimensional

#### A. Definisi Emosi

Emosi adalah respons kompleks yang melibatkan komponen fisiologis, kognitif, dan perilaku terhadap stimulus tertentu (Scherer, 2005). Dalam konteks *affective computing*, emosi dapat direpresentasikan dalam dua pendekatan utama:

1. **Model Kategoris (Discrete)**: Emosi dikelompokkan ke dalam kategori diskret seperti *happy*, *sad*, *angry*, *fear*, dll. (Ekman, 1992).
2. **Model Dimensional (Continuous)**: Emosi direpresentasikan dalam ruang kontinu dengan dimensi-dimensi tertentu (Russell, 1980).

#### B. Circumplex Model of Affect

**Russell (1980)** mengusulkan *Circumplex Model of Affect* yang merepresentasikan emosi dalam dua dimensi utama:

```mermaid
quadrantChart
    title Circumplex Model of Affect (Russell, 1980)
    x-axis Low Valence --> High Valence
    y-axis Low Arousal --> High Arousal
    quadrant-1 Excited, Happy, Elated
    quadrant-2 Tense, Angry, Frustrated
    quadrant-3 Sad, Depressed, Bored
    quadrant-4 Calm, Relaxed, Serene
```

**[Gambar 2.2 Circumplex Model of Affect]**

Representasi emosi ditempatkan dalam ruang dua dimensi sehingga perubahan emosi dapat dibaca sebagai pergeseran posisi, bukan sekadar perpindahan label kategori, sebagaimana ditunjukkan pada Gambar 2.2. Pendekatan ini penting untuk menangkap nuansa emosi yang sering tidak terwakili ketika emosi diperlakukan secara biner.

Dalam konteks penelitian ini, kerangka circumplex menjadi landasan teoritis untuk memasukkan komponen VA sebagai fitur afektif tambahan. Dengan demikian, model pada BAB III tetap melakukan klasifikasi diskret, tetapi didukung informasi kontinu yang memperkaya interpretasi kondisi emosional.

| Dimensi | Deskripsi | Rentang |
|---------|-----------|---------|
| **Valence** | Tingkat kesenangan atau ketidaksenangan | Negatif ↔ Positif |
| **Arousal** | Tingkat aktivasi atau energi | Tenang ↔ Aktif |

Tabel dimensi memperjelas bahwa valence dan arousal merepresentasikan aspek emosi yang saling melengkapi: valence menangkap polaritas perasaan, sedangkan arousal menangkap intensitas aktivasi. Kombinasi keduanya memungkinkan pemodelan emosi yang lebih kaya daripada pendekatan satu sumbu.

Model ini memungkinkan representasi emosi yang lebih nuansa dibandingkan kategori diskret, karena setiap emosi dapat ditempatkan pada titik tertentu dalam ruang dua dimensi. Implikasi praktisnya, hasil prediksi VA dapat digunakan sebagai sinyal tambahan untuk mendukung keputusan klasifikasi utama.

### 2.2.2 Gambar Coretan Anak (Children's Drawings)

#### A. Signifikansi Psikologis

Gambar coretan anak telah lama digunakan sebagai alat asesmen psikologis karena anak-anak seringkali mengekspresikan perasaan dan emosi mereka melalui gambar (Malchiodi, 1998). Beberapa karakteristik gambar coretan anak yang berkaitan dengan emosi:

| Elemen Visual | Asosiasi Emosi |
|---------------|----------------|
| Warna cerah | Emosi positif (happy) |
| Warna gelap | Emosi negatif (sad) |
| Garis tebal/tegas | Energi tinggi |
| Garis lemah/tipis | Energi rendah |
| Objek tersenyum | Kebahagiaan |
| Objek menangis | Kesedihan |

Pemetaan elemen visual pada tabel memberikan justifikasi psikologis awal bahwa informasi emosi dapat diekstrak dari karakteristik gambar. Walaupun asosiasi tersebut tidak selalu deterministik pada setiap individu, pola-pola ini menjadi dasar hipotesis bahwa fitur visual coretan memuat sinyal afektif yang dapat dipelajari model.

Dalam pelaksanaannya, tabel ini perlu dibaca bersama konteks multimodal karena makna visual sering dipengaruhi narasi anak pada teks refleksi. Prinsip tersebut konsisten dengan desain BAB III yang tidak hanya mengandalkan citra, tetapi juga memadukannya dengan informasi tekstual dan VA.

#### B. Tantangan dalam Analisis Otomatis

Analisis otomatis gambar coretan anak menghadapi beberapa tantangan:

1. **Variasi tinggi**: Gaya menggambar sangat bervariasi antar individu dan usia.
2. **Abstraksi**: Gambar anak seringkali abstrak dan tidak merepresentasikan objek nyata.
3. **Konteks**: Makna gambar seringkali bergantung pada konteks dan penjelasan anak.

### 2.2.3 Deep Learning untuk Visi Komputer

#### A. Convolutional Neural Network (CNN)

**CNN** adalah arsitektur *neural network* yang dirancang khusus untuk memproses data grid seperti gambar (LeCun et al., 1998). CNN terdiri dari beberapa komponen utama:

```mermaid
flowchart LR
    A["Input Image"] --> B["Convolutional Layer"]
    B --> C["Pooling Layer"]
    C --> D["Convolutional Layer"]
    D --> E["Pooling Layer"]
    E --> F["Fully Connected"]
    F --> G["Output"]
```

**[Gambar 2.3 Arsitektur Dasar CNN]**

Alur pembentukan representasi visual berlangsung bertahap mulai dari ekstraksi pola lokal hingga pemetaan ke ruang keputusan, sebagaimana terlihat pada Gambar 2.3. Struktur bertingkat ini menjelaskan mengapa CNN efektif untuk menangkap karakteristik tekstur, bentuk, dan struktur spasial pada citra.

Dalam domain coretan anak, pola visual cenderung tidak terstruktur seperti objek alamiah pada dataset umum. Oleh sebab itu, pemahaman terhadap alur CNN menjadi dasar untuk memilih strategi ekstraksi fitur yang sesuai pada implementasi di BAB III.

| Layer | Fungsi |
|-------|--------|
| **Convolutional** | Ekstraksi fitur lokal melalui operasi konvolusi |
| **Pooling** | Reduksi dimensi dan invariansi translasi |
| **Fully Connected** | Klasifikasi berdasarkan fitur yang diekstrak |

Tabel fungsi layer menegaskan bahwa setiap komponen CNN memiliki peran berbeda namun saling bergantung dalam membentuk prediksi akhir. Kegagalan pada tahap ekstraksi fitur awal akan berdampak langsung pada kualitas representasi di tahap klasifikasi.

Secara praktis, pemetaan fungsi ini menjadi landasan saat menentukan bagian jaringan yang dipakai sebagai feature extractor pada penelitian. Dengan demikian, desain model pada BAB III tetap memiliki justifikasi teoretis yang kuat dari sisi visi komputer.

#### B. ResNet (Residual Network)

**ResNet** (He et al., 2016) memperkenalkan konsep *residual learning* yang memungkinkan pelatihan jaringan sangat dalam. Konsep kunci adalah *skip connection*:

$$y = F(x) + x \tag{1}$$

Formula (1) menunjukkan bahwa keluaran blok residual merupakan penjumlahan antara transformasi terpelajar dan masukan awal.

Dimana $F(x)$ adalah transformasi yang dipelajari dan $x$ adalah input asli. Arsitektur ResNet yang digunakan dalam penelitian ini:

| Varian | Kedalaman | Output Dimension | Penggunaan |
|--------|-----------|------------------|------------|
| ResNet18 | 18 layers | 512 | Global image features |
| ResNet50 | 50 layers | 2048 | Region features |

Perbandingan pada tabel menunjukkan alasan pemilihan dua varian ResNet untuk kebutuhan fitur yang berbeda. ResNet50 digunakan ketika dibutuhkan representasi region yang kaya, sedangkan ResNet18 memadai untuk konteks global dengan biaya komputasi yang lebih ringan.

Pembagian fungsi tersebut konsisten dengan rancangan pada BAB III yang memisahkan jalur region feature dan global feature. Sinkronisasi ini penting agar pemilihan arsitektur tidak bersifat ad hoc, tetapi mengikuti kebutuhan representasi multimodal secara terukur.

### 2.2.4 Natural Language Processing (NLP)

#### A. BERT (Bidirectional Encoder Representations from Transformers)

**BERT** (Devlin et al., 2019) adalah model bahasa berbasis Transformer yang menggunakan *bidirectional context* untuk memahami teks. Karakteristik BERT:

- **Pre-training**: Dilatih pada korpus besar dengan tugas *Masked Language Model* (MLM) dan *Next Sentence Prediction* (NSP)
- **Fine-tuning**: Dapat di-*fine-tune* untuk berbagai tugas downstream
- **Bidirectional**: Mempertimbangkan konteks kiri dan kanan secara bersamaan

```mermaid
flowchart LR
    A["[CLS] Token"] --> B["BERT Encoder"]
    C["Token 1"] --> B
    D["Token 2"] --> B
    E["..."] --> B
    F["[SEP] Token"] --> B
    B --> G["Hidden States<br/>[B, T, 768]"]
```

**[Gambar 2.4 Arsitektur BERT]**

Representasi BERT menekankan pembentukan konteks token secara dua arah sebelum menghasilkan hidden states, yang divisualisasikan pada Gambar 2.4. Mekanisme ini penting untuk tugas emosi karena makna emosional suatu kata sering bergantung pada kata sebelum dan sesudahnya.

Keluaran hidden states dari BERT kemudian menjadi fondasi bagi tahap pemodelan urutan lanjutan, misalnya melalui BiGRU pada arsitektur penelitian. Dengan demikian, peran BERT tidak berdiri sendiri, tetapi menjadi bagian dari rantai ekstraksi fitur teks yang dijabarkan pada BAB III.

#### B. RoBERTa (Robustly Optimized BERT Approach)

**RoBERTa** (Liu et al., 2019) adalah varian BERT yang dioptimasi dengan:

1. Pelatihan lebih lama dengan batch size lebih besar
2. Penghapusan tugas NSP
3. *Dynamic masking* selama pre-training
4. Penggunaan korpus pelatihan yang lebih besar

RoBERTa digunakan dalam penelitian ini untuk model regresi Valence-Arousal karena performanya yang lebih baik pada tugas regresi.

Pemilihan RoBERTa juga selaras dengan kebutuhan penelitian yang menuntut representasi semantik stabil pada skala kontinu. Oleh karena itu, komponen VA Regressor pada BAB III mengadopsi pendekatan berbasis RoBERTa untuk menghasilkan sinyal VA yang lebih informatif.

#### C. Gated Recurrent Unit (GRU)

**GRU** (Cho et al., 2014) adalah varian RNN yang lebih efisien dibandingkan LSTM. GRU menggunakan dua gate:

$$z_t = \sigma(W_z \cdot [h_{t-1}, x_t]) \tag{2}$$

$$r_t = \sigma(W_r \cdot [h_{t-1}, x_t]) \tag{3}$$

$$\tilde{h}_t = \tanh(W \cdot [r_t \odot h_{t-1}, x_t]) \tag{4}$$

$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t \tag{5}$$

Rangkaian Formula (2) sampai Formula (5) menjelaskan alur pembaruan state pada GRU dari tahap penghitungan gate hingga pembentukan hidden state baru.

Dimana:
- $z_t$ = update gate
- $r_t$ = reset gate
- $h_t$ = hidden state

**BiGRU (Bidirectional GRU)** memproses sequence dari kedua arah untuk menangkap konteks lengkap.

### 2.2.5 Mekanisme Attention

#### A. Self-Attention

**Self-attention** (Vaswani et al., 2017) memungkinkan model untuk menghitung hubungan antar elemen dalam sequence:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V \tag{6}$$

Formula (6) menjadi dasar pembobotan kontribusi setiap elemen sequence berdasarkan kesesuaian query dan key.

Dimana:
- $Q$ = Query matrix
- $K$ = Key matrix
- $V$ = Value matrix
- $d_k$ = dimensi key

#### B. Cross-Modal Attention

**Cross-modal attention** digunakan untuk menyelaraskan informasi dari modalitas berbeda (e.g., gambar dan teks). Dalam konteks ini:

```mermaid
flowchart LR
    subgraph Image ["Image Modality"]
        I["Region Features"]
    end
    
    subgraph Text ["Text Modality"]
        T["Token Features"]
    end
    
    I --> A["Cross-Modal<br/>Attention"]
    T --> A
    A --> F["Aligned Features"]
```

**[Gambar 2.5 Cross-Modal Attention]**

Skema pada Gambar 2.5 menggambarkan proses penyelarasan antar representasi visual dan tekstual sehingga model dapat mempelajari pasangan informasi yang saling relevan. Mekanisme ini menjadi kunci untuk mengurangi kesenjangan semantik antara objek visual dan narasi teks.

Dalam implementasi penelitian, konsep ini diturunkan ke bentuk alignment lintas modal yang lebih rinci sebagaimana dijabarkan pada BAB III. Dengan kata lain, cross-modal attention tidak hanya berfungsi sebagai teori umum, tetapi menjadi komponen inti yang menentukan kualitas fusi multimodal.

### 2.2.6 Multimodal Learning

#### A. Definisi dan Konsep

**Multimodal learning** adalah paradigma pembelajaran yang mengintegrasikan informasi dari multiple modalitas (e.g., visual, tekstual, audio) untuk meningkatkan pemahaman dan prediksi (Baltrusaitis et al., 2019).

```mermaid
flowchart TB
    subgraph Modalities ["Input Modalities"]
        M1["Visual"]
        M2["Textual"]
        M3["Acoustic"]
    end
    
    subgraph Fusion ["Fusion Strategies"]
        F1["Early Fusion"]
        F2["Late Fusion"]
        F3["Hybrid Fusion"]
    end
    
    M1 --> Fusion
    M2 --> Fusion
    M3 --> Fusion
    
    Fusion --> O["Unified Representation"]
```

**[Gambar 2.6 Paradigma Multimodal Learning]**

Proses multimodal tidak berhenti pada penggabungan data, melainkan menuntut strategi fusi yang sesuai dengan karakter setiap modalitas seperti terlihat pada Gambar 2.6. Keputusan pemilihan strategi fusi akan memengaruhi seberapa efektif informasi komplementer dapat dimanfaatkan model.

Konteks ini penting untuk penelitian karena data utama memadukan citra coretan dan teks refleksi yang memiliki sifat representasi berbeda. Oleh sebab itu, rancangan pada BAB III menempatkan tahap fusi sebagai komponen sentral, bukan tahap tambahan.

#### B. Strategi Fusi

| Strategi | Deskripsi | Kelebihan | Kekurangan |
|----------|-----------|-----------|------------|
| **Early Fusion** | Gabung fitur di level awal | Interaksi antar modalitas | Feature dimension tinggi |
| **Late Fusion** | Gabung prediksi di level akhir | Modular, fleksibel | Interaksi terbatas |
| **Hybrid Fusion** | Kombinasi early dan late | Keseimbangan | Kompleksitas tinggi |

Tabel strategi fusi menegaskan trade-off utama antara kekayaan interaksi fitur dan kompleksitas komputasi. Early fusion cenderung kaya interaksi namun mahal secara dimensi, sedangkan late fusion lebih sederhana tetapi berpotensi kehilangan relasi lintas modal yang halus.

Dengan mempertimbangkan trade-off tersebut, penelitian ini mengambil arah hibrida melalui alignment dan fusion bertahap sebagaimana dirinci pada BAB III. Pendekatan itu dipilih untuk menjaga interaksi multimodal tetap kuat tanpa mengorbankan stabilitas pelatihan.

### 2.2.7 Image-Text Interaction Network (ITIN)

**ITIN** (Shen et al., 2021) adalah arsitektur multimodal yang dirancang untuk menangkap interaksi kompleks antara gambar dan teks. Komponen utama ITIN:

1. **Image Encoder**: Mengekstrak fitur dari region-region gambar
2. **Text Encoder**: Mengekstrak fitur dari token-token teks
3. **Cross-Modal Attention**: Menyelaraskan fitur antar modalitas
4. **Gated Fusion**: Menggabungkan fitur dengan adaptive gating

```mermaid
flowchart TB
    subgraph Encoders ["Feature Encoders"]
        IE["Image Encoder<br/>(CNN)"]
        TE["Text Encoder<br/>(BERT + GRU)"]
    end
    
    subgraph Interaction ["Cross-Modal Interaction"]
        CMA["Cross-Modal<br/>Attention"]
        GF["Gated Fusion"]
    end
    
    subgraph Classifier ["Classification"]
        FC["Fully Connected"]
        OUT["Prediction"]
    end
    
    IE --> CMA
    TE --> CMA
    CMA --> GF
    GF --> FC
    FC --> OUT
```

**[Gambar 2.7 Arsitektur ITIN]**

Arsitektur pada Gambar 2.7 menegaskan bahwa ITIN dirancang untuk memodelkan interaksi dua modalitas secara eksplisit, bukan sekadar menumpuk fitur pada akhir jaringan. Jalur encoder, modul interaksi, dan klasifier membentuk alur komputasi yang saling terkait dari ekstraksi hingga pengambilan keputusan.

Pada penelitian ini, kerangka ITIN dijadikan fondasi dan kemudian disinkronkan dengan kebutuhan domain coretan anak pada BAB III melalui penambahan fitur VA serta mekanisme klasifikasi dua cabang. Dengan demikian, teori ITIN di BAB II terhubung langsung ke implementasi model penelitian.

### 2.2.8 Valence-Arousal Regression

#### A. Pendekatan Regresi untuk Emosi Dimensional

Berbeda dengan klasifikasi diskret, **regresi VA** memprediksi nilai kontinu untuk dimensi Valence dan Arousal. Pendekatan ini memungkinkan representasi emosi yang lebih granular.

#### B. Loss Function untuk VA Regression

Dua loss function yang umum digunakan:

**Mean Squared Error (MSE)**:
$$\mathcal{L}_{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 \tag{7}$$

Formula (7) berfokus pada besarnya selisih kuadrat antara prediksi dan target.

**Concordance Correlation Coefficient (CCC)** (Lin, 1989):
$$\text{CCC} = \frac{2 \rho \sigma_y \sigma_{\hat{y}}}{\sigma_y^2 + \sigma_{\hat{y}}^2 + (\mu_y - \mu_{\hat{y}})^2} \tag{8}$$

Formula (8) menekankan keselarasan pola prediksi terhadap anotasi target.

CCC mengukur agreement antara prediksi dan ground truth, dengan mempertimbangkan korelasi dan bias.

Kedua loss tersebut memiliki fokus evaluasi yang berbeda namun saling melengkapi. MSE menekan selisih nilai prediksi terhadap target secara langsung, sedangkan CCC memastikan pola prediksi tetap selaras dengan distribusi anotasi.

Sinkron dengan BAB III, pendekatan pelatihan VA Regressor pada penelitian ini menggunakan kombinasi CCC dan MSE agar model tidak hanya akurat secara numerik, tetapi juga konsisten dalam menangkap kecenderungan emosi pada data teks.

---

## 2.3 Kerangka Pemikiran

Berdasarkan tinjauan pustaka dan dasar teori, kerangka pemikiran penelitian ini diilustrasikan sebagai berikut:

```mermaid
flowchart TB
    subgraph Input ["Input"]
        I1["Gambar Coretan Anak"]
        I2["Teks Refleksi"]
    end
    
    subgraph Theory ["Landasan Teori"]
        T1["Circumplex Model<br/>(Russell, 1980)"]
        T2["Deep Learning<br/>(CNN, BERT)"]
        T3["Multimodal Learning"]
        T4["Attention Mechanism"]
    end
    
    subgraph Method ["Metode"]
        M1["ITIN Architecture"]
        M2["VA Feature Integration"]
        M3["Cross-Modal Fusion"]
    end
    
    subgraph Output ["Output"]
        O1["Klasifikasi Emosi"]
        O2["Skor Keyakinan"]
    end
    
    Input --> Theory
    Theory --> Method
    Method --> Output
```

**[Gambar 2.8 Kerangka Pemikiran Penelitian]**

Kerangka pada Gambar 2.8 merangkum alur logis dari permasalahan hingga luaran penelitian dengan menempatkan landasan teori sebagai penghubung antara input data dan metode yang diusulkan. Susunan ini menunjukkan bahwa keputusan metodologis tidak berdiri sendiri, tetapi diturunkan dari tinjauan pustaka dan teori yang relevan.

Relasi antarkomponen dalam kerangka ini disusun agar konsisten dengan BAB III, khususnya pada integrasi ITIN, mekanisme fusi lintas modal, serta pemanfaatan fitur VA sebagai penguat keputusan klasifikasi. Oleh karena itu, kerangka pemikiran berfungsi sebagai jembatan konseptual menuju implementasi eksperimen.

---

## Daftar Pustaka

Acheampong, F. A., Nunoo-Mensah, H., & Chen, W. (2021). Transformer models for text-based emotion detection: A review of BERT-based approaches. *Artificial Intelligence Review*, *54*(8), 5789-5829. https://doi.org/10.1007/s10462-021-09958-2

Acosta, J. (2017). Emotion recognition in children's drawings using deep learning. *Proceedings of the International Conference on Pattern Recognition Applications and Methods*, 234-241.

Baltrusaitis, T., Ahuja, C., & Morency, L. P. (2019). Multimodal machine learning: A survey and taxonomy. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, *41*(2), 423-443. https://doi.org/10.1109/TPAMI.2018.2798607

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics*, 578-585. https://doi.org/10.18653/v1/E17-2092

Cho, K., Van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 1724-1734. https://doi.org/10.3115/v1/D14-1179

Çiftçi, S., Akyüz, S., Eser, H. Y., & Sürer, E. (2021). KIDO: Emotion recognition in children's drawings using neural networks. *Children's Drawings and Emotion Recognition Dataset*. https://github.com/serdarciftci/KIDO

Deng, D., Chen, Z., Shi, B. E. (2021). Multitask emotion recognition with incomplete labels. *Proceedings of the 9th International Conference on Affective Computing and Intelligent Interaction (ACII)*, 1-8. https://doi.org/10.1109/ACII52823.2021.9597465

Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics*, 4171-4186. https://doi.org/10.18653/v1/N19-1423

Ekman, P. (1992). An argument for basic emotions. *Cognition & Emotion*, *6*(3-4), 169-200. https://doi.org/10.1080/02699939208411068

Gandhi, A., Adhvaryu, K., Poria, S., Cambria, E., & Hussain, A. (2022). Multimodal sentiment analysis: A systematic review of history, datasets, multimodal fusion methods, applications, challenges and future directions. *Information Fusion*, *91*, 424-444. https://doi.org/10.1016/j.inffus.2022.09.025

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 770-778. https://doi.org/10.1109/CVPR.2016.90

Kiela, D., Bhooshan, S., Firooz, H., Perez, E., & Testuggine, D. (2019). Supervised multimodal bitransformers for classifying images and text. *arXiv preprint arXiv:1909.02950*. https://arxiv.org/abs/1909.02950

Koppitz, E. M. (1968). *Psychological evaluation of children's human figure drawings*. Grune & Stratton.

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, *86*(11), 2278-2324. https://doi.org/10.1109/5.726791

Lin, L. I. K. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics*, *45*(1), 255-268. https://doi.org/10.2307/2532051

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., ... & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv preprint arXiv:1907.11692*. https://arxiv.org/abs/1907.11692

Malchiodi, C. A. (1998). *Understanding children's drawings*. Guilford Press.

Ringeval, F., Schuller, B., Valstar, M., Cummins, N., Cowie, R., Tavabi, L., ... & Pantic, M. (2019). AVEC 2019 workshop and challenge: State-of-mind, detecting depression with AI, and cross-cultural affect recognition. *Proceedings of the 9th International on Audio/Visual Emotion Challenge and Workshop*, 3-12. https://doi.org/10.1145/3347320.3357688

Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, *39*(6), 1161-1178. https://doi.org/10.1037/h0077714

Sauter, L., Rossetto, L., & Schuldt, H. (2020). Multimodal emotion recognition in images. *Proceedings of the ACM International Conference on Multimedia*, 1348-1356. https://doi.org/10.1145/3394171.3413911

Savchenko, A. V. (2022). HSEmotion: High-speed emotion recognition library. *SoftwareX*, *18*, 101067. https://doi.org/10.1016/j.softx.2022.101067

Scherer, K. R. (2005). What are emotions? And how can they be measured? *Social Science Information*, *44*(4), 695-729. https://doi.org/10.1177/0539018405058216

Shen, X., Liu, W., Luo, Y., & Chen, Y. (2021). ITIN: Image-text interaction network for multimodal representation. *Proceedings of the 29th ACM International Conference on Multimedia*, 4321-4329. https://doi.org/10.1145/3474085.3475419

Tsai, Y. H. H., Bai, S., Liang, P. P., Kolter, J. Z., Morency, L. P., & Salakhutdinov, R. (2019). Multimodal transformer for unaligned multimodal language sequences. *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 6558-6569. https://doi.org/10.18653/v1/P19-1656

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, *30*, 5998-6008. https://papers.nips.cc/paper/7181-attention-is-all-you-need

Xu, L., Mao, W., & Chen, G. (2023). CLIP-based multimodal approach for emotion recognition. *Proceedings of the IEEE International Conference on Multimedia and Expo*, 1-6. https://doi.org/10.1109/ICME55011.2023.00267

Xu, R., Xia, C., & Liang, K. (2015). Recognizing emotions in artworks using deep learning. *Proceedings of the ACM International Conference on Multimedia*, 693-696. https://doi.org/10.1145/2733373.2806255

Yildirim, O., & Sürer, E. (2022). Emotion classification from children's drawings using vision transformer. *Proceedings of the International Conference on Pattern Recognition*, 1-6.

Zadeh, A., Chen, M., Poria, S., Cambria, E., & Morency, L. P. (2017). Tensor fusion network for multimodal sentiment analysis. *Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing*, 1103-1114. https://doi.org/10.18653/v1/D17-1115

---

**[Halaman selanjutnya: BAB 3 - Metodologi Penelitian]**

