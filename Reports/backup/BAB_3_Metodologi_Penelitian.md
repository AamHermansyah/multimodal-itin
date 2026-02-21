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

Prosedur penelitian disusun bertahap agar setiap keputusan metodologis memiliki landasan yang terukur sebelum memasuki eksperimen inti. Tahap persiapan difokuskan pada pemantapan aspek konseptual, penyiapan data, dan perumusan kebutuhan sistem. Setelah itu, pengembangan VA Regressor ditempatkan sebagai prasyarat untuk menghasilkan fitur afektif yang akan dipakai pada model multimodal utama.

Keterkaitan antar tahap bersifat hierarkis, karena keluaran dari satu tahap menjadi masukan langsung bagi tahap berikutnya. Dengan rancangan seperti ini, evaluasi akhir merepresentasikan performa sistem secara utuh, bukan performa komponen secara terpisah. Alur dependensi tersebut dapat dicermati pada Gambar 3.1.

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

Berdasarkan karakteristik pada tabel, KIDO menyediakan ukuran data yang memadai untuk eksperimen klasifikasi biner emosi pada domain gambar anak. Komposisi jumlah subjek, rentang usia, serta jumlah citra memungkinkan model mempelajari variasi pola gambar dan ekspresi emosi pada populasi anak secara lebih representatif.

Keberadaan teks refleksi sebagai data pendukung menjadikan dataset ini relevan untuk rancangan multimodal dalam penelitian. Dengan demikian, tabel tersebut menegaskan bahwa pemilihan KIDO tidak hanya didasarkan pada ketersediaan label kelas, tetapi juga pada ketersediaan konteks semantik yang dibutuhkan oleh arsitektur ITIN.

**[Gambar 3.2 Contoh Sampel Dataset KIDO]**

Dataset utama pada penelitian ini berbentuk pasangan modalitas, yaitu citra coretan dan teks refleksi yang menjelaskan konteks emosional di balik gambar. Karakter visual coretan cenderung non-objektif dan abstrak, sehingga makna semantik tidak selalu dapat diidentifikasi hanya dari pola piksel. Kondisi tersebut menuntut strategi ekstraksi fitur visual yang spesifik terhadap domain coretan anak.

Informasi tekstual berperan sebagai konteks pelengkap yang sering tidak termanifestasi secara eksplisit pada citra. Melalui kombinasi dua modalitas ini, representasi emosi menjadi lebih kaya dan lebih robust terhadap ambiguitas data visual. Konfigurasi sampel tersebut terlihat pada Gambar 3.2.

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

Untuk melatih model regresi Valence-Arousal, penelitian ini menggunakan dataset **EmoBank** yang dikembangkan oleh Buechel dan Hahn (2017). EmoBank merupakan korpus berbahasa Inggris yang dianotasi secara dimensional untuk analisis emosi. Dataset ini dipilih karena menyediakan anotasi Valence-Arousal dalam skala kontinu yang diperlukan untuk melatih VA Regressor.

Karakteristik dataset EmoBank:

| Parameter | Nilai |
|-----------|-------|
| Jumlah sampel | ~10.000 kalimat |
| Skala Valence | 1 – 5 (negatif → positif) |
| Skala Arousal | 1 – 5 (tenang → aktif) |
| Bahasa | Inggris |

Bila ditinjau dari tabel karakteristik, EmoBank sesuai untuk melatih model regresi afektif karena menyediakan anotasi valence-arousal pada skala kontinu. Skala ini selaras dengan kebutuhan penelitian yang memanfaatkan informasi dimensional sebagai fitur tambahan, bukan sekadar prediksi kelas diskret.

Jumlah sampel yang relatif besar juga membantu model mempelajari variasi ekspresi linguistik pada spektrum emosi yang luas. Dengan dasar tersebut, tabel karakteristik EmoBank menegaskan bahwa dataset ini layak digunakan sebagai fondasi pelatihan VA Regressor sebelum model diterapkan pada domain coretan anak.

Statistik distribusi nilai VA pada dataset EmoBank (Buechel & Hahn, 2017):

| Dimensi | Min | Max | Mean | Std |
|---------|-----|-----|------|-----|
| Valence | 1.24 | 4.42 | 3.02 | 0.58 |
| Arousal | 2.48 | 4.10 | 3.14 | 0.27 |

Statistik pada tabel distribusi menunjukkan bahwa nilai valence dan arousal tidak terpusat pada satu titik ekstrem, sehingga variasi afektif data tetap terjaga. Informasi ini penting untuk memastikan model regresi belajar pada rentang emosi yang cukup beragam sebelum diterapkan ke data utama.

Selain menggambarkan rentang nilai, statistik mean dan deviasi standar memberi indikasi tingkat sebaran data pada masing-masing dimensi afektif. Informasi ini dipakai sebagai acuan interpretasi hasil prediksi model, khususnya untuk menilai apakah keluaran VA pada data KIDO berada dalam rentang yang realistis.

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

Arsitektur sistem menerapkan prinsip pemrosesan per modalitas secara terpisah sebelum proses fusi lintas modal dilakukan. Jalur visual mengekstrak region feature dan global context, jalur teks menghasilkan token representation serta sentence context, sedangkan jalur VA menyuplai informasi afektif kontinu berbasis deskripsi. Desain ini dipilih agar karakteristik informasi dari tiap modalitas tetap terjaga sampai tahap integrasi.

Keputusan klasifikasi akhir dihitung melalui dual-branch classifier, sehingga kontribusi modalitas visual dan tekstual tetap dapat dipertahankan hingga level logits. Pendekatan tersebut meningkatkan ketahanan model terhadap kasus ketika satu modalitas lebih dominan daripada modalitas lainnya. Susunan komponen dari input hingga keluaran akhir diperlihatkan pada Gambar 3.3.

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

Ekstraksi fitur region diawali dengan rangkaian praproses untuk memisahkan area tinta dari latar belakang kertas. Tahap grayscale, binarisasi, dan operasi morfologi bertujuan meningkatkan konsistensi deteksi kontur pada pola coretan yang bersifat abstrak. Kualitas tahap awal ini sangat menentukan ketepatan pembentukan bounding box sebagai dasar representasi visual.

Region yang lolos seleksi kemudian dipotong dan diproyeksikan ke ruang fitur menggunakan backbone ResNet50 sehingga diperoleh vektor berdimensi tetap. Hasil akhirnya berupa kumpulan region features yang siap digunakan oleh modul fusi pada fase pelatihan maupun inferensi. Aliran proses teknis tersebut disajikan pada Gambar 3.4.

Parameter default untuk deteksi ink-based:

| Parameter | Nilai | Deskripsi |
|-----------|-------|-----------|
| `k` | 36 | Jumlah region per gambar |
| `backbone` | ResNet50 | Model backbone untuk ekstraksi fitur (He et al., 2016) |
| `dilate` | 7 | Ukuran kernel morfologi |
| `min_area` | 300 | Area minimum region (piksel) |
| `merge_iou` | 0.15 | Threshold IoU untuk penggabungan |

Parameter pada tabel ini dipilih untuk menjaga keseimbangan antara sensitivitas deteksi region dan stabilitas fitur. Nilai `min_area` dan `merge_iou` berperan penting dalam menekan noise region kecil yang tidak informatif, sementara `k=36` memastikan jumlah fitur region konsisten antarsampel.

Secara praktis, konfigurasi ini juga mempermudah integrasi dengan DataLoader karena setiap gambar menghasilkan struktur fitur dengan ukuran seragam. Konsistensi dimensi tersebut penting untuk menjaga efisiensi komputasi dan kestabilan proses pelatihan model multimodal.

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

Pengolahan teks dirancang pada dua level representasi, yaitu level token untuk interaksi detail dan level kalimat untuk konteks global. BERT digunakan sebagai pembentuk embedding awal yang mempertahankan konteks dua arah, kemudian BiGRU memodelkan dependensi urutan agar alur narasi tetap terwakili. Kombinasi tersebut meningkatkan kemampuan model dalam menangkap nuansa emosional yang muncul dalam deskripsi.

Representasi token dipakai pada modul alignment lintas modal, sedangkan sentence context dimanfaatkan pada cabang klasifikasi berbasis teks. Dengan demikian, sistem tidak hanya membaca token secara lokal, tetapi juga memahami kecenderungan makna kalimat secara menyeluruh. Rangkaian komputasi encoder teks tersebut ditampilkan pada Gambar 3.5.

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

VA Regressor berfungsi memetakan deskripsi teks ke dua dimensi afektif kontinu, yakni valence dan arousal. RoBERTa-base dipilih sebagai encoder karena mampu menangkap pola bahasa yang berkorelasi dengan polaritas emosi dan tingkat aktivasi emosi secara lebih stabil. Pendekatan regresi dipertahankan agar keluaran model tetap merepresentasikan spektrum emosi, bukan hanya kategori diskret.

Nilai VA tersebut kemudian diintegrasikan sebagai fitur tambahan pada arsitektur ITIN sehingga proses klasifikasi memperoleh sinyal afektif yang eksplisit. Strategi ini bermanfaat ketika informasi visual dan tekstual utama menunjukkan indikasi yang ambigu. Struktur ringkas modul VA Regressor dapat dilihat pada Gambar 3.6.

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

Mekanisme fusi dirancang melalui dua tahap alignment agar relasi region-word dapat dipertajam secara progresif. Tahap pertama membentuk keterkaitan awal antarmodalitas, sedangkan tahap kedua melakukan penyelarasan ulang untuk memperkuat pasangan informasi yang relevan. Dengan strategi bertingkat ini, representasi lintas modal menjadi lebih selektif sebelum memasuki tahap klasifikasi.

Sesudah alignment, modul gating mengatur besar kontribusi informasi lintas modal yang diteruskan. Mekanisme ini berfungsi menekan noise dari pasangan region-word yang tidak informatif sekaligus mempertahankan sinyal yang mendukung keputusan kelas. Alur lengkap proses alignment, gating, dan ringkasan fitur disajikan pada Gambar 3.7.

Formula *scaled dot-product attention* yang digunakan (Vaswani et al., 2017):

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V \tag{9}$$

Formula (9) digunakan untuk menghitung bobot atensi saat menyelaraskan representasi lintas modal pada modul fusi.

### 3.4.4 Dual-Branch Classifier

Klasifikasi akhir menggunakan arsitektur dual-branch yang menggabungkan informasi dari kedua modalitas:

| Branch | Input Features | Dimensi Total |
|--------|---------------|---------------|
| Image Branch | [fused_img, img_ctx, va_proj] | 1024 + 512 + 64 = 1600 |
| Text Branch | [fused_txt, txt_ctx, va_proj] | 1024 + 1024 + 64 = 2112 |

Tabel komposisi dimensi menunjukkan bahwa kedua cabang menerima konteks yang berbeda namun saling melengkapi. Image branch menekankan konteks visual global, sedangkan text branch menekankan konteks semantik kalimat. Perbedaan struktur dimensi ini dirancang untuk mempertahankan kekuatan masing-masing modalitas sebelum proses penggabungan logits.

Dari sudut pandang implementasi, pemisahan dimensi ini memudahkan pengaturan kapasitas tiap cabang agar tidak terjadi dominasi salah satu modalitas secara berlebihan. Dengan demikian, keputusan akhir hasil weighted fusion tetap mencerminkan kontribusi visual, tekstual, dan VA secara proporsional.

Output akhir dihitung dengan weighted fusion:

$$\text{logits} = w_{img} \cdot \text{logits}_A + w_{txt} \cdot \text{logits}_B \tag{10}$$

Dengan bobot default: $w_{img} = 0.7$ dan $w_{txt} = 0.3$.
Formula (10) menunjukkan bahwa prediksi akhir berasal dari kombinasi terkontrol antara keluaran cabang visual dan cabang tekstual.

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

Spesifikasi perangkat keras pada tabel menunjukkan bahwa eksperimen dilaksanakan pada lingkungan komputasi menengah dengan akselerasi GPU kelas konsumen. Konfigurasi ini memadai untuk pelatihan model multimodal berbasis PyTorch dengan waktu komputasi yang realistis dalam konteks penelitian tugas akhir.

Informasi ini sekaligus menunjukkan bahwa pendekatan yang diusulkan dapat direplikasi tanpa kebutuhan infrastruktur komputasi kelas server. Aspek reproduksibilitas tersebut penting agar hasil penelitian dapat diverifikasi dan dikembangkan lebih lanjut oleh peneliti lain.

#### B. Spesifikasi Perangkat Lunak

| Komponen | Spesifikasi |
|----------|-------------|
| **Sistem Operasi** | Windows 10/11 |
| **Bahasa Pemrograman** | Python 3.8+ |
| **Framework Deep Learning** | PyTorch (Paszke et al., 2019) |
| **Library NLP** | Hugging Face Transformers (Wolf et al., 2020) |
| **Computer Vision** | OpenCV, torchvision |
| **IDE** | Visual Studio Code |

Sementara itu, tabel perangkat lunak menegaskan bahwa seluruh alur kerja dibangun menggunakan ekosistem yang umum dipakai pada riset modern. Pemilihan pustaka dilakukan agar implementasi, reproduksibilitas eksperimen, serta pemeliharaan kode tetap terjaga dengan baik.

Kesesuaian antar komponen perangkat lunak juga mendukung proses integrasi lintas modul, mulai dari praproses data, pelatihan model, hingga evaluasi hasil. Dengan ekosistem yang standar, risiko ketidakcocokan dapat ditekan dan alur pengembangan menjadi lebih stabil.

### 3.5.2 Tahapan Implementasi

#### Tahap 1: Pelatihan VA Regressor

```mermaid
flowchart LR
    A["Load EmoBank Dataset"] --> B["Preprocessing"]
    B --> C["Train/Val Split"]
    C --> D["Training Loop"]
    D --> E["Evaluate CCC/MSE"]
    E --> F["Save Best Model"]
```

**[Gambar 3.8 Alur Pelatihan VA Regressor]**

Rangkaian pada Gambar 3.8 menegaskan bahwa proses pelatihan VA Regressor mencakup siklus validasi berkala, bukan sekadar proses fitting. Pemisahan data ke himpunan latih dan validasi dilakukan agar kemampuan generalisasi model dapat dipantau secara objektif selama optimasi. Pendekatan ini penting untuk mengurangi risiko overfitting pada model regresi afektif.

Penilaian performa menggunakan CCC dan MSE memberikan dua perspektif sekaligus, yaitu ketepatan numerik dan kesesuaian pola prediksi terhadap target. Checkpoint terbaik dari tahap ini kemudian digunakan pada proses ekstraksi fitur VA untuk dataset utama. Alur kerja tersebut dirangkum secara sistematis pada Gambar 3.8.

Hyperparameter pelatihan VA Regressor:

| Parameter | Nilai |
|-----------|-------|
| Base Model | RoBERTa-base (Liu et al., 2019) |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Epochs | 5 |
| Loss Function | CCC + MSE (Lin, 1989) |
| Max Sequence Length | 128 |

Konfigurasi pada tabel hyperparameter VA Regressor disusun untuk menjaga kestabilan pembelajaran pada tugas regresi teks. Kombinasi loss CCC+MSE digunakan agar model tidak hanya menekan error absolut, tetapi juga menjaga kesesuaian pola prediksi terhadap distribusi target.

Nilai learning rate, batch size, dan panjang sekuens dipilih dengan mempertimbangkan keterbatasan memori GPU sekaligus kebutuhan representasi konteks kalimat. Komposisi parameter tersebut bertujuan menghasilkan model VA yang cukup akurat namun tetap efisien untuk dipakai pada alur utama penelitian.

#### Tahap 2: Ekstraksi Fitur

Proses ekstraksi fitur dilakukan untuk setiap sampel dalam dataset:

1. **Ekstraksi Region Features**: Menggunakan ink-based detection + ResNet50 (He et al., 2016)
2. **Ekstraksi VA Features**: Menggunakan VA Regressor yang telah dilatih

Output disimpan dalam format NPZ untuk efisiensi loading.

#### Tahap 3: Pelatihan ITIN Classifier

```mermaid
flowchart LR
    A["Load Multimodal Dataset"] --> B["Initialize ITIN Model"]
    B --> C["Training Loop<br/>(CrossEntropy Loss)"]
    C --> D["Evaluate Accuracy"]
    D --> E["Save Best Checkpoint"]
    E --> F["Generate Evaluation Outputs"]
```

**[Gambar 3.9 Alur Pelatihan ITIN Classifier]**

Tahap 3 berfokus pada pelatihan model ITIN secara multimodal, dimulai dari inisialisasi arsitektur hingga optimasi parameter berbasis objektif klasifikasi. Pada fase ini, fitur visual, fitur teks, dan fitur VA diproses secara terpadu agar model mempelajari relasi komplementer antar modalitas. Proses tersebut merupakan inti eksperimen utama dalam penelitian ini.

Selain pemantauan akurasi validasi, eksperimen juga menghasilkan checkpoint terbaik dan artefak evaluasi yang digunakan untuk analisis pada bab hasil. Artefak tersebut memungkinkan penelusuran performa model dari sisi metrik maupun perilaku prediksi. Rangkaian kerja ini divisualisasikan pada Gambar 3.9.

Hyperparameter pelatihan ITIN:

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
| Scheduler | StepLR (gamma=0.1, step=10) |

Tabel hyperparameter ITIN menunjukkan bahwa rancangan pelatihan diarahkan pada keseimbangan antara kapasitas representasi dan stabilitas optimasi. Nilai `img_dim`, `embed_size`, dan `hidden_dim` memastikan ruang fitur cukup kaya untuk menangkap interaksi multimodal, sementara AdamW dan StepLR membantu menjaga konvergensi selama pelatihan.

Selain itu, kombinasi dropout dan weight decay diterapkan untuk mengurangi risiko overfitting pada jumlah data yang terbatas. Dengan pengaturan tersebut, model diharapkan mempertahankan performa yang konsisten ketika diuji pada data yang tidak terlihat selama pelatihan.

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
| F1-Score | $2 \cdot \frac{P \cdot R}{P + R}$ | Rata-rata harmonik precision dan recall |

Metrik klasifikasi pada tabel dipilih untuk memberikan evaluasi yang tidak hanya bertumpu pada akurasi total. Precision, recall, dan F1-score diperlukan untuk membaca keseimbangan performa model pada masing-masing kelas emosi, terutama ketika distribusi data tidak sepenuhnya seragam.

Interpretasi gabungan metrik-metrik tersebut membantu analisis kesalahan model secara lebih terarah, misalnya membedakan apakah model cenderung menghasilkan false positive atau false negative. Hasil analisis ini nantinya digunakan sebagai dasar evaluasi kualitas prediksi pada bab hasil dan pembahasan.

#### B. Metrik Regresi VA

| Metrik | Deskripsi |
|--------|-----------|
| MSE | Mean Squared Error |
| CCC | Concordance Correlation Coefficient (Lin, 1989) |

Untuk komponen regresi VA, tabel menunjukkan dua metrik yang saling melengkapi: MSE untuk mengukur besarnya galat numerik, serta CCC untuk menilai tingkat keselarasan pola prediksi terhadap anotasi target. Kombinasi keduanya memberi gambaran evaluasi yang lebih komprehensif.

Dengan pendekatan ini, evaluasi tidak hanya menilai kedekatan nilai rata-rata prediksi terhadap target, tetapi juga konsistensi pergerakan prediksi terhadap variasi emosi aktual. Informasi tersebut penting karena fitur VA akan digunakan sebagai masukan tambahan pada model klasifikasi multimodal.

Formula CCC:

$$\text{CCC} = \frac{2 \rho \sigma_y \sigma_{\hat{y}}}{\sigma_y^2 + \sigma_{\hat{y}}^2 + (\mu_y - \mu_{\hat{y}})^2} \tag{11}$$

Formula (11) dipakai untuk menilai keselarasan antara prediksi VA dan target anotasi.

#### C. Metrik Kalibrasi

**Expected Calibration Error (ECE)** digunakan untuk mengukur kualitas kalibrasi model (Guo et al., 2017):

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \cdot |\text{acc}(B_m) - \text{conf}(B_m)| \tag{12}$$

Formula (12) membantu mengukur seberapa dekat tingkat keyakinan model terhadap akurasi aktual pada tiap bin probabilitas.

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

Skenario pada tabel dirancang untuk menjawab pertanyaan inti penelitian secara langsung. Perbandingan baseline dan ITIN+VA digunakan untuk mengukur kontribusi fitur afektif, sedangkan ablation study dipakai untuk menguji sensitivitas model terhadap konfigurasi bobot cabang. Dengan demikian, evaluasi tidak hanya melaporkan angka performa, tetapi juga menjelaskan penyebab perubahan performa.

Struktur skenario seperti ini membuat proses validasi lebih sistematis karena setiap eksperimen memiliki tujuan analitis yang jelas. Hasil dari ketiga skenario kemudian dibandingkan secara konsisten untuk menilai apakah integrasi VA benar-benar memberikan peningkatan yang signifikan.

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

**[Gambar 3.10 Diagram Alur Data]**

Alur data sistem dibagi menjadi tiga fase, yaitu persiapan, pelatihan, dan inferensi, sehingga setiap transformasi dapat ditelusuri secara eksplisit. Pada fase persiapan, data mentah gambar dan teks diubah menjadi artefak terstruktur seperti fitur region (`.npz`) dan fitur VA (`.csv`). Skema ini meningkatkan efisiensi komputasi karena proses ekstraksi fitur yang mahal tidak perlu diulang pada setiap epoch.

Pada fase pelatihan, seluruh artefak dimuat melalui DataLoader untuk optimasi model multimodal. Fase inferensi mengikuti alur serupa tanpa pembaruan bobot, dengan keluaran berupa label emosi dan tingkat keyakinan prediksi. Keterhubungan antar fase tersebut diperlihatkan pada Gambar 3.10.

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

**[Gambar 3.11 Kerangka Kerja Penelitian]**

Kerangka kerja penelitian menyusun keterhubungan logis antara masalah penelitian, pendekatan solusi, dan target kontribusi. Masalah utama yang diangkat adalah keterbatasan pendekatan label-only dalam menangkap nuansa emosi pada coretan anak. Oleh karena itu, solusi diarahkan pada integrasi ITIN multimodal dengan fitur VA untuk memperkaya kualitas representasi emosi.

Kontribusi yang ditargetkan mencakup peningkatan akurasi klasifikasi serta penguatan representasi afektif untuk analisis emosi anak. Struktur ini menjaga konsistensi argumentasi antara latar belakang, metodologi, dan luaran penelitian. Relasi problem-solution-contribution tersebut ditampilkan pada Gambar 3.11.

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
