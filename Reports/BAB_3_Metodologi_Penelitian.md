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
    
    subgraph Tahap4 ["Tahap 4: Evaluasi dan Deployment"]
        D1[Pengujian Model] --> D2[Analisis Hasil]
        D2 --> D3[Penarikan Kesimpulan]
        D2 -.-> D4[Deployment Web API]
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

Dataset utama yang diutilisasi dalam penelitian ini adalah **KIDO** (*Children's Drawings Dataset*) yang dikembangkan oleh Çiftçi et al. (2021) dan dapat diakses publik melalui repositori GitHub (https://github.com/serdarciftci/KIDO). KIDO adalah korpus citra coretan multimodal teranotasi label afeksi biner (*happy/sad*), yang kuantifikasi karakteristik deskriptifnya dituangkan di Tabel 3.1:

**Tabel 3.1 Karakteristik Dataset KIDO**

| Parameter | Nilai |
|-----------|-------|
| **Nama Dataset** | KIDO (Children's Drawings Dataset) |
| **Jumlah Subjek** | 5.430 siswa |
| **Rentang Usia** | 6 – 14 tahun |
| **Jumlah Gambar** | 10.860 gambar |
| **Jumlah Kelas Emosi** | 2 kelas (Happy dan Sad) |
| **Data Pendukung** | Teks refleksi anak terkait alasan gambar merepresentasikan emosi tertentu |
| **Pembagian Data** | 85% data latih dan 15% data uji |

Berdasarkan metrik karakteristik pada Tabel 3.1, dataset KIDO menyuplai rentang instans yang memadai dan divalidasi representatif bagi tuntutan volume komputasi klasifikasi emosional. Konstruksi demografis parameter subjek (kuantitas anak peserta dan proporsi varian usia 6–14 tahun) menfasilitasi pemodelan pola-pola ekstraksi kognitif laten yang terdistribusi seragam untuk reduksi disparitas generalisasi antardemografi.

Keberadaan leksikon naratif sebagai pendukung meta-data menjadikan dataset ini fondasi mutlak perancangan hierarki hibrida (*multimodal hybrid*) dalam studi. Dengan kata lain, pengadopsian KIDO bukan sebatas landasan kategorisasi prediksi diskret melainkan manifestasi pemrosesan *latent contextual semantic* selaras dengan prasyarat arsitektur fusi ITIN.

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

Sebagai penunjang rekayasa regresi *Valence-Arousal* spasial, penelitian mengintegrasikan leksikon dataset korpus multidata, yaitu **EmoBank** usulan Buechel dan Hahn (2017). Selaku domain *benchmark* referensial bahasa Inggris, EmoBank mewarisi validasi anotasi kontinu pada spektrum interval yang niscaya demi konstruksi bobot pelatihan *VA Regressor*. Detail deskriptivitas kuantitatif korpus tersajikan di Tabel 3.2:

**Tabel 3.2 Karakteristik Dataset EmoBank**

| Parameter | Nilai |
|-----------|-------|
| Jumlah sampel | ~10.000 kalimat |
| Skala Valence | 1 – 5 (negatif → positif) |
| Skala Arousal | 1 – 5 (tenang → aktif) |
| Bahasa | Inggris |

Ditinjau secara operasional merujuk Tabel 3.2, pemanfaatan EmoBank terjustifikasi komprehensif bagi inisialisasi skenario kalibrasi pelatihan afektif melalui kapabilitas *floating continuous scaling* pada penugasan *regression head*. Konfigurasi arsitektur parametrik berskala ini sinkron mutlak pada prinsip inklusi nilai pemetaan eksternal selaku agregat prediksi.

Agregasi sampel (>10.000 instans) mereduksi dependensi probabilitas *overfitting* selagi memfasilitasi abstraksi dinamis tata leksem linguistik emosi. Argumentasi ini mensertifikasi bahwa EmoBank menduduki kapasitas empiris primer untuk pembobotan pemanasan terstruktur sebelum penyesuaian domain (domain-adaptation) pada leksikon coretan anak.

Sebaran statistika sentral dan deviasi standar untuk skalar prediktif VA dirangkum pada Tabel 3.3 (Buechel & Hahn, 2017):

**Tabel 3.3 Statistik Distribusi VA pada EmoBank**

| Dimensi | Min | Max | Mean | Std |
|---------|-----|-----|------|-----|
| Valence | 1.24 | 4.42 | 3.02 | 0.58 |
| Arousal | 2.48 | 4.10 | 3.14 | 0.27 |

Kalkulasi parameter empiris pada Tabel 3.3 mendemonstrasikan stabilitas ekuilibrium sentral (*mean stabilization*); posisi konvergensi kurva normal tidak terjepit pada deviasi asimtotik singular ekstrim, mereduksi kerugian regresi spasial. Mekanisme ini sentral untuk mewajibkan optimizer model regresi terkalibrasi guna merepresantasikan proyeksi polaritas transisi majemuk sebelum direplika pada model terminal.

Keterangan perihal simpangan kuartil deviasi turut memvalidasi toleransi sensitivitas keragaman subteks ekspresif yang menopang validasi hasil silang-data eksperimen KIDO untuk mengukur akseptabilitas luaran pada kerangka *confidence mapping* (skor validasi numerik terjamin realistis).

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

Ketetapan parameter hiper-arsitektural untuk mekanisme filterisasi fitur fungsional berbasis deteksi saturasi piksel tinta (*ink-based detection filter*) dijabarkan spesifik dalam Tabel 3.4:

**Tabel 3.4 Parameter Deteksi Ink-based**

| Parameter | Nilai | Deskripsi |
|-----------|-------|-----------|
| `k` | 36 | Jumlah region per gambar |
| `backbone` | ResNet50 | Model backbone untuk ekstraksi fitur (He et al., 2016) |
| `dilate` | 7 | Ukuran kernel morfologi |
| `min_area` | 300 | Area minimum region (piksel) |
| `merge_iou` | 0.15 | Threshold IoU untuk penggabungan |

Sintesis konfigurasi penetapan nilai konstan pada Tabel 3.4 diorkestrasikan merujuk tujuan akuisisi kompromi presisi deteksi dengan ketegaran isolasi entropi visual (stabilitas tangkapan sub-region bernilai semantik). Nilai limitasi spasial `min_area` dikawinkan dengan batasan persilangan IoU pada toleransi `15%`, secara langsung mengeksekusi dekontaminasi blok-blok residual artifisial, sementara normalisasi *k=36* memaksa konvergensi ortodoks atas luaran bentuk berdimensi kaku di fase proyektif vektor akhir.

Konsep regulasi uniformitas topologi data ini menjadi titik temu efisiensi saat integrasi pipa input tensor (Tensor DataLoader), menyederhanakan redundansi iterasi padding karena jaminan identitas skalar geometris antarsampel pra-pembelajaran hibrida komputasional.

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

Formula (6) *scaled dot-product attention* (Vaswani et al., 2017) juga digunakan untuk menghitung bobot atensi saat menyelaraskan representasi lintas modal pada modul fusi.

### 3.4.4 Dual-Branch Classifier

Klasifikasi akhir menggunakan arsitektur dual-branch yang menggabungkan informasi dari kedua modalitas:

**Tabel 3.5 Dimensi Input Dual-Branch Classifier**

| Branch | Input Features | Dimensi Total |
|--------|---------------|---------------|
| Image Branch | [fused_img, img_ctx, va_proj] | 1024 + 512 + 64 = 1600 |
| Text Branch | [fused_txt, txt_ctx, va_proj] | 1024 + 1024 + 64 = 2112 |

Tabel komposisi dimensi menunjukkan bahwa kedua cabang menerima konteks yang berbeda namun saling melengkapi. Image branch menekankan konteks visual global, sedangkan text branch menekankan konteks semantik kalimat. Perbedaan struktur dimensi ini dirancang untuk mempertahankan kekuatan masing-masing modalitas sebelum proses penggabungan logits.

Output akhir klasifikasi dihitung dengan mekanisme fusi berbobot (*weighted fusion*) seperti yang didefinisikan pada Formula (9) di BAB 2.
Dengan bobot default: $w_{img} = 0.7$ dan $w_{txt} = 0.3$, prediksi akhir berasal dari kombinasi terkontrol antara keluaran cabang visual dan cabang tekstual.

### 3.4.5 Arsitektur Antarmuka Web

Sebagai pelengkap dari pipeline prediksi untuk interaksi pengguna, **arsitektur Web API** dibangun sebagai jembatan antara model terkomputasi dan pengguna akhir. Backend mengandalkan fungsionalitas asinkron FastAPI untuk mengorkestrasi logika inferensi *multimodal image-text*, sedangkan sisi *frontend* dikonfigurasi menggunakan sintesis *template* Jinja2 untuk menghasilkan *HyperText Markup Language* (HTML) terkompilasi.

```mermaid
flowchart LR
    subgraph Client ["Client (Browser)"]
        UI["Antarmuka Web<br/>(HTML/JS)"]
    end
    
    subgraph Server ["FastAPI Server"]
        ROUTER["API Router"]
        PREDICT["Endpoint /predict<br/>(ITIN Inference)"]
        RENDER["Jinja2 Templates"]
    end
    
    UI -- "HTTP POST<br/>(Image + Text)" --> ROUTER
    ROUTER --> PREDICT
    PREDICT -- "JSON Response<br/>(Emosi, VA, Probabilitas)" --> RENDER
    RENDER -- "Rendered View" --> UI
```

**[Gambar 3.8 Arsitektur Sistem Antarmuka Web]**

Proses interaksi diawali dari sisi antarmuka klien (peramban) dengan mengunggah gambar coretan beserta narasi tekstual pendukung dalam protokol unggah *HTTP POST*. Layanan FastAPI melalui representasi *endpoint* `/predict` mendestrukturisasi paket objek multimodal tersebut, lantas mendelegasikannya ke antrean pipeline model ITIN, yang mencakup eksekusi *Feature Extraction* (kombinasi fitur visual dan luaran regresi teks afeksi VA), integrasi melalui *Cross-Modal Fusion*, hingga tahap diskriminasi label via *Classifier*. Hasil kalkulasi akhir (prediksi emosi diskret, proporsi probabilitas inferensi komprehensif, serta nilai afektif kuantitatif Valence-Arousal) yang terbungkus pada struktur JSON diproyeksikan dan di-*render* secara simultan dalam susunan dinamis templat antarmuka Jinja2. Hal tersebut bertujuan memposisikan presentasi akhir independen terhadap antarmuka luaran kustom modern (Shen dkk., 2021).

---

## 3.5 Implementasi

### 3.5.1 Lingkungan Pengembangan

Penelitian ini diimplementasikan menggunakan spesifikasi perangkat keras dan perangkat lunak sebagai berikut:

#### A. Spesifikasi Perangkat Keras

**Tabel 3.6 Spesifikasi Perangkat Keras**

| Komponen | Spesifikasi |
|----------|-------------|
| **Laptop** | ASUS TUF Gaming F15 FX506HC |
| **Processor** | Intel Core i5-11400H @ 2.70GHz (6 Core, 12 Thread) |
| **RAM** | 16 GB |
| **Storage** | Intel SSD NVMe 512 GB (SSDPEKNU512GZ) |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |

Kapasitas perangkat keras yang didefinisikan pada Tabel 3.6 menjustifikasi bahwa tahapan simulasi eksperimental berlangsung kondusif pada komputasi lokal *mid-tier* yang ditunjang koprocessing akselerator paralel (*consumer-grade desktop GPU*). Arsitektur peranti keras independen ini melegitimasi kalkulabilitas fungsi latih terdistribusi pada durasi deterministik yang toleran bagi skala proyek riset setara strata 1 tugas akhir (*undergraduate thesis limits*).

Informasi infrastruktur spasial meniscayakan portabilitas komputasi bahwa rancang bangun metode komposit eksponensial di proposal ini mengusung kemampuan reproduksi verifikabilitas mandiri. Paradigma transparan perangkat ini krusial demi perluasan skalabilitas adaptasi skema yang diuraikan oleh pengkaji substitusi fungsional berikutnya.

#### B. Spesifikasi Perangkat Lunak

**Tabel 3.7 Spesifikasi Perangkat Lunak**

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

**[Gambar 3.9 Alur Pelatihan VA Regressor]**

Rangkaian pada Gambar 3.9 menegaskan bahwa proses pelatihan VA Regressor mencakup siklus validasi berkala, bukan sekadar proses fitting. Pemisahan data ke himpunan latih dan validasi dilakukan agar kemampuan generalisasi model dapat dipantau secara objektif selama optimasi. Pendekatan ini penting untuk mengurangi risiko overfitting pada model regresi afektif.

Penilaian performa menggunakan CCC dan MSE memberikan dua perspektif sekaligus, yaitu ketepatan numerik dan kesesuaian pola prediksi terhadap target. Checkpoint terbaik dari tahap ini kemudian digunakan pada proses ekstraksi fitur VA untuk dataset utama. Alur kerja tersebut dirangkum secara sistematis pada Gambar 3.9.

Rumusan hiperparameter (*hyperparameters definition*) dalam perulangan latih model estimasi regresi komponen semantik prediktif terinci pada Tabel 3.8:

**Tabel 3.8 Hyperparameter VA Regressor**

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

**[Gambar 3.10 Alur Pelatihan ITIN Classifier]**

Tahap 3 berfokus pada pelatihan model ITIN secara multimodal, dimulai dari inisialisasi arsitektur hingga optimasi parameter berbasis objektif klasifikasi. Pada fase ini, fitur visual, fitur teks, dan fitur VA diproses secara terpadu agar model mempelajari relasi komplementer antar modalitas. Proses tersebut merupakan inti eksperimen utama dalam penelitian ini.

Selain pemantauan akurasi validasi, eksperimen juga menghasilkan checkpoint terbaik dan artefak evaluasi yang digunakan untuk analisis pada bab hasil. Artefak tersebut memungkinkan penelusuran performa model dari sisi metrik maupun perilaku prediksi. Rangkaian kerja ini divisualisasikan pada Gambar 3.10.

Ketetapan nilai hiper-arsitektural algoritme hibrida ITIN berstandar eksekusi adaptasi terdistribusi diformulasikan bersesuaian dengan Tabel 3.9:

**Tabel 3.9 Hyperparameter ITIN**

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

#### Tahap 4: Deployment dan Integrasi Web

```mermaid
flowchart LR
    A["Load Checkpoints<br/>(ITIN & VA)"] --> B["Inisialisasi Server<br/>(FastAPI)"]
    B --> C["Menunggu Request<br/>(CORS Enabled)"]
    C --> D["Eksekusi Prediksi Multimodal"]
    D --> E["Render Output HTML"]
```

**[Gambar 3.11 Alur Deployment FastAPI]**

Tahap komputasional operasional sistem difokuskan pada pengemasan fungsionalitas logika ke dalam rekayasa *web API* (*Application Programming Interface*) reponsif. Dua model bobot terpelajar pre-trained (*ITIN Best Checkpoint* dan *VA Regressor*) dimuat (di-*load*) dan diamankan sementara di memori grafis atau CPU utama sesaat sesudah penginisialisasian *server* ASGI *Uvicorn* (pada *event lifespan startup*). Pendekatan *caching* pra-operasional ini menghilangkan latensi instansiasi model repetitif untuk setiap kedatangan serbuan inferensi (*HTTP POST request*), sehingga fungsionalitas interaktivitas antarmuka dari peramban menjamin kepastian kinerja responsivitas secara konstan.

---

## 3.6 Evaluasi

### 3.6.1 Metrik Evaluasi

Evaluasi performa model secara kuantitatif memanfaatkan rangkaian metrik pengujian yang telah dibahas mendalam pada landasan teori di BAB 2. Pengukuran kinerja fungsional komponen regresi afektif akan bersandar pada *Mean Squared Error* (MSE) dan koefisien keselarasan distribusional *Concordance Correlation Coefficient* (CCC), sedangkan unjuk kerja utama dari algoritme klasifikasi dikuantifikasi melalui Akurasi, Presisi, *Recall*, serta F1-Score. Terakhir, tingkat keandalan dan keyakinan dari probabilitas prediksi sentimen diverifikasi akurasi ekuilibriumnya menggunakan parameter *Expected Calibration Error* (ECE).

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

**Tabel 3.10 Skenario Pengujian**

| Skenario | Deskripsi | Tujuan |
|----------|-----------|--------|
| **Baseline** | Konstruk tunggal interaksi ITIN klasik minus pelibatan referensi skor regresi afektif fungsional (tanpa VA) | Menghasilkan korpus patokan deviasi (*benchmarking standard*) |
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

**[Gambar 3.12 Diagram Alur Data]**

Alur data sistem dibagi menjadi tiga fase, yaitu persiapan, pelatihan, dan inferensi, sehingga setiap transformasi dapat ditelusuri secara eksplisit. Pada fase persiapan, data mentah gambar dan teks diubah menjadi artefak terstruktur seperti fitur region (`.npz`) dan fitur VA (`.csv`). Skema ini meningkatkan efisiensi komputasi karena proses ekstraksi fitur yang mahal tidak perlu diulang pada setiap epoch.

Pada fase pelatihan, seluruh artefak dimuat melalui DataLoader untuk optimasi model multimodal. Fase inferensi mengikuti alur serupa tanpa pembaruan bobot, dengan keluaran berupa label emosi dan tingkat keyakinan prediksi yang juga diintegrasikan secara sinkron untuk divisualisasikan bersama *Web API/UI*. Keterhubungan antar fase tersebut diperlihatkan pada Gambar 3.12.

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

**[Gambar 3.13 Kerangka Kerja Penelitian]**

Kerangka kerja penelitian menyusun keterhubungan logis antara masalah penelitian, pendekatan solusi, dan target kontribusi. Masalah utama yang diangkat adalah keterbatasan pendekatan label-only dalam menangkap nuansa emosi pada coretan anak. Oleh karena itu, solusi diarahkan pada integrasi ITIN multimodal dengan fitur VA untuk memperkaya kualitas representasi emosi.

Kontribusi yang ditargetkan mencakup peningkatan akurasi klasifikasi serta penguatan representasi afektif untuk analisis emosi anak. Struktur ini menjaga konsistensi argumentasi antara latar belakang, metodologi, dan luaran penelitian. Relasi problem-solution-contribution tersebut ditampilkan pada Gambar 3.13.

---

## 3.9 Ringkasan

Bab ini telah menguraikan metodologi penelitian yang digunakan dalam pengembangan sistem klasifikasi emosi berbasis gambar coretan anak dengan integrasi fitur Valence-Arousal. Metodologi ini mencakup:

1. **Pengumpulan dan persiapan dataset** - Dataset KIDO (Çiftçi et al., 2021) dan EmoBank (Buechel & Hahn, 2017)
2. **Pengembangan model VA Regressor** - Berbasis RoBERTa (Liu et al., 2019) untuk ekstraksi fitur afektif
3. **Pengembangan arsitektur ITIN modifikasi** - Dengan integrasi VA ke dalam dual-branch classifier (Shen et al., 2021)
4. **Evaluasi komprehensif** - Menggunakan metrik klasifikasi, regresi, dan kalibrasi
5. **Deployment Web API** - Merancang *endpoint* aksesibilitas inferensi *real-time* berbasis FastAPI dan representasi visual HTML melalui *template engine* Jinja2.

Kebaruan utama penelitian ini terletak pada **integrasi fitur Valence-Arousal** ke dalam arsitektur multimodal, yang melengkapi pendekatan label-only dengan dimensi afektif kontinu (Russell, 1980), serta penyajian teknologinya yang diformulasikan ke dalam wujud web API reaktif bertaraf siap-pakai.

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
