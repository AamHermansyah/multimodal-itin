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

Penelitian klasifikasi emosi pada gambar dan coretan anak telah bertransformasi dari pendekatan fitur buatan konvensional (*handcrafted features*) menuju pemodelan *deep learning*. Tabel 2.1 merangkum perkembangan studi empiris pada domain ini:

**Tabel 2.1 Perkembangan Penelitian Klasifikasi Emosi pada Coretan Anak**

| No | Peneliti | Tahun | Dataset | Modalitas | Metode | Kelas Emosi | Akurasi | Keterbatasan |
|----|----------|-------|---------|-----------|--------|-------------|---------|--------------|
| 1 | Koppitz | 1968 | Manual (klinis) | Visual | Analisis manual | Emosi umum | - | Subjektif, tidak otomatis |
| 2 | Xu et al. | 2015 | WikiArt | Visual | AlexNet, VGGNet | 8 emosi | ~60% | Dataset seni, bukan anak |
| 3 | Acosta | 2017 | Custom drawings | Visual | CNN + SVM | Happy/Sad | ~70% | Dataset kecil |
| 4 | Sauter et al. | 2020 | ArtEmis | Visual + Teks | CNN | 8 emosi | ~65% | Gambar seni dewasa |
| 5 | **Çiftçi et al.** | **2021** | **KIDO (10.860)** | **Visual** | **CNN (ResNet)** | **Happy/Sad** | **~75%** | **Hanya unimodal, label diskret** |
| 6 | Yildirim & Sürer | 2022 | KIDO | Visual | Vision Transformer | Happy/Sad | ~78% | Tidak multi modal, tanpa VA |

Perkembangan penelitian di domain klasifikasi emosi pada gambar dan coretan anak dimulai dari pendekatan analisis manual oleh Koppitz (1968), yang menjadi pionir dalam menginterpretasikan kondisi emosional anak melalui gambar coretan. Meskipun menjadi landasan penting dalam psikologi klinis, pendekatan ini bersifat subjektif karena bergantung sepenuhnya pada penilaian ahli, tidak otomatis, dan tidak dapat direplikasi secara konsisten pada skala besar.

Xu et al. (2015) memperkenalkan pendekatan *deep learning* menggunakan arsitektur AlexNet dan VGGNet pada dataset WikiArt untuk klasifikasi 8 kelas emosi dari karya seni, dan memperoleh akurasi sekitar 60%. Penelitian ini menunjukkan potensi CNN dalam mengenali emosi dari gambar, namun dataset yang digunakan adalah karya seni dewasa yang memiliki karakteristik visual sangat berbeda dari coretan anak, sehingga transferabilitas hasilnya ke domain anak-anak masih dipertanyakan.

Acosta (2017) mengembangkan sistem klasifikasi emosi Happy/Sad pada gambar coretan anak menggunakan kombinasi CNN dan SVM, dan mencapai akurasi sekitar 70%. Meskipun domain yang diteliti sudah relevan dengan penelitian ini, keterbatasan utamanya terletak pada ukuran dataset yang kecil, yang membatasi kemampuan generalisasi model terhadap variasi gaya menggambar anak yang sangat beragam.

Sauter et al. (2020) mengusulkan dataset ArtEmis yang menggabungkan informasi visual dan tekstual untuk klasifikasi 8 kelas emosi pada gambar seni, dengan akurasi sekitar 65%. Penelitian ini menjadi salah satu upaya awal dalam mengadopsi pendekatan multimodal untuk pengenalan emosi dari gambar. Namun, dataset ArtEmis terdiri dari gambar seni dewasa, bukan coretan anak, dan arsitektur yang digunakan (CNN standar) belum mengeksplorasi mekanisme interaksi lintas modal secara mendalam.

Çiftçi et al. (2021) memberikan kontribusi signifikan melalui pengembangan dataset KIDO yang berisi 10.860 gambar coretan dari 5.430 siswa, serta menerapkan CNN berbasis ResNet untuk klasifikasi biner (Happy/Sad) dengan akurasi sekitar 75%. Penelitian ini menjadi referensi utama karena menggunakan dataset yang sama dengan penelitian ini. Namun, pendekatan Çiftçi et al. memiliki dua keterbatasan mendasar: hanya menggunakan modalitas visual tunggal tanpa memanfaatkan teks refleksi anak yang tersedia dalam dataset, dan hanya menggunakan label emosi diskret tanpa mempertimbangkan dimensi emosi kontinu.

Yildirim dan Sürer (2022) meningkatkan performa klasifikasi pada dataset KIDO menjadi sekitar 78% dengan mengadopsi arsitektur Vision Transformer (ViT) yang lebih modern. Peningkatan ini mengonfirmasi bahwa pemilihan backbone visual mempengaruhi performa klasifikasi. Meskipun demikian, penelitian ini masih menggunakan pendekatan unimodal tanpa memanfaatkan informasi tekstual atau fitur afektif kontinu seperti Valence-Arousal, sehingga potensi peningkatan melalui pendekatan multimodal belum dieksplorasi.

Secara keseluruhan, tabel tersebut menegaskan bahwa ruang peningkatan tidak hanya berada pada pemilihan backbone visual, tetapi juga pada perluasan sumber informasi emosi. Argumentasi ini selaras dengan rancangan pada BAB III yang menggabungkan citra, teks refleksi, dan fitur afektif kontinu.

#### B. SOTA: Pembelajaran Multimodal untuk Pengenalan Emosi

Pendekatan pembelajaran multimodal secara luas diakui menghadirkan keunggulan performa yang konsisten bila dibandingkan dengan arsitektur unimodal dalam mengakomodasi berbagai skenario pengenalan ekspresi afeksi. Tabel 2.2 menyajikan kompilasi penelitian *state-of-the-art* (SOTA) dalam kajian ini:

**Tabel 2.2 Ringkasan SOTA Pembelajaran Multimodal**

| No | Peneliti | Tahun | Modalitas | Arsitektur Fusion | Dataset | Tugas | Hasil Utama |
|----|----------|-------|-----------|--------------------|---------|-------|-------------|
| 1 | Zadeh et al. | 2017 | Teks + Audio + Visual | Tensor Fusion Network | CMU-MOSI | Sentimen | F1 ~76% |
| 2 | Kiela et al. | 2019 | Visual + Teks | MMBT (BiTransformer) | Hateful Memes | Klasifikasi | AUC ~73% |
| 3 | Tsai et al. | 2019 | Teks + Audio + Visual | Multimodal Transformer | CMU-MOSEI | Emosi 6 kelas | Acc ~82% |
| 4 | Gandhi et al. | 2022 | Multi-source | Survey (berbagai metode) | Berbagai | Sentimen | Survei komprehensif |
| 5 | **Shen et al.** | **2021** | **Visual + Teks** | **ITIN (Cross-Modal Attention + Gated Fusion)** | **Flickr30K, COCO** | **Image-Text Matching** | **R@1 ~75%** |
| 6 | Xu et al. | 2023 | Visual + Teks | CLIP-based Fusion | AffectNet | Emosi 7 kelas | Acc ~67% |

Dalam domain pembelajaran multimodal untuk pengenalan emosi, Zadeh et al. (2017) mengusulkan Tensor Fusion Network yang menggabungkan tiga modalitas sekaligus, yaitu teks, audio, dan visual, untuk analisis sentimen pada dataset CMU-MOSI dan memperoleh F1-score sekitar 76%. Pendekatan tensor fusion mampu menangkap interaksi antar modalitas secara eksplisit, namun kompleksitas komputasinya meningkat secara eksponensial seiring bertambahnya jumlah modalitas, serta mekanisme fusi yang digunakan hanya beroperasi pada satu tahap penyelarasan saja.

Kiela et al. (2019) memperkenalkan MMBT (*Multimodal Bitransformer*) yang mengkombinasikan informasi visual dan tekstual untuk tugas klasifikasi pada dataset Hateful Memes dengan AUC sekitar 73%. Arsitektur ini memanfaatkan representasi pre-trained dari kedua modalitas, namun pendekatan fusi yang digunakan masih berbasis *simple concatenation* tanpa mekanisme seleksi informasi yang adaptif, sehingga noise dari salah satu modalitas dapat menurunkan kualitas representasi gabungan.

Tsai et al. (2019) mengembangkan Multimodal Transformer yang menggabungkan teks, audio, dan visual untuk klasifikasi emosi 6 kelas pada dataset CMU-MOSEI dan mencapai akurasi sekitar 82%. Penggunaan mekanisme *cross-modal attention* pada arsitektur ini memungkinkan penangkapan ketergantungan antar modalitas secara lebih halus. Meskipun demikian, arsitektur tersebut dirancang untuk data temporal (video dan ucapan) dan belum dioptimalkan untuk interaksi antara gambar statis dan teks pendek seperti yang ditemukan pada domain coretan anak.

Gandhi et al. (2022) menyajikan survei komprehensif mengenai berbagai metode multimodal untuk analisis sentimen, yang mencakup pendekatan *early fusion*, *late fusion*, dan *hybrid fusion*. Survei ini memberikan gambaran luas mengenai lanskap penelitian di bidang multimodal, namun tidak mengusulkan arsitektur spesifik yang dapat langsung diadopsi untuk domain klasifikasi emosi pada coretan anak.

Shen et al. (2021) mengusulkan arsitektur ITIN (*Image-Text Interaction Network*) yang menggunakan mekanisme *cross-modal attention* dua tahap (*first alignment* dan *second alignment*) serta *adaptive gating* untuk menyelaraskan informasi visual dan tekstual, dan memperoleh R@1 sekitar 75% pada dataset Flickr30K dan COCO. Keunggulan ITIN terletak pada penyelarasan bertingkat yang memungkinkan penangkapan interaksi lintas modal yang lebih dalam dibandingkan pendekatan satu tahap, serta mekanisme gating yang secara selektif memfilter informasi yang tidak relevan. Arsitektur dual-branch pada ITIN juga memungkinkan kontribusi seimbang dari kedua modalitas hingga tahap klasifikasi akhir. Namun, ITIN belum pernah diaplikasikan untuk klasifikasi emosi pada gambar coretan anak, dan belum mengintegrasikan fitur afektif seperti Valence-Arousal.

Xu et al. (2023) mengadopsi pendekatan berbasis CLIP untuk fusi visual dan tekstual pada klasifikasi emosi 7 kelas menggunakan dataset AffectNet dan mencapai akurasi sekitar 67%. Meskipun CLIP menyediakan representasi multimodal yang kuat berkat pre-training skala besar, performa pada klasifikasi emosi masih terbatas karena CLIP tidak secara khusus dioptimalkan untuk tugas *fine-grained emotion recognition*.

Dari perspektif metodologis, analisis terhadap penelitian-penelitian di atas menempatkan ITIN sebagai fondasi yang paling relevan untuk penelitian ini, dengan catatan bahwa diperlukan penyesuaian arsitektur untuk mengakomodasi integrasi fitur VA dan pengaturan klasifikasi multimodal berbasis dua cabang sebagaimana diuraikan pada BAB III.

#### C. SOTA: Pendekatan Valence-Arousal dalam Affective Computing

Pendekatan rekayasa emosi dimensional *Valence-Arousal* telah diadopsi luas sebagai pijakan dasar analitikal algoritma pada *affective computing*. Tabel 2.3 merangkum lintasan empiris penelitian perihal model emosi dimensional yang krusial untuk rancang bangun regresi afektif ini:

**Tabel 2.3 Perkembangan SOTA Pendekatan Valence-Arousal**

| No | Peneliti | Tahun | Sumber Data | Model | VA Source | Loss Function | Hasil Utama |
|----|----------|-------|-------------|-------|-----------|---------------|-------------|
| 1 | Russell | 1980 | Teori psikologis | Circumplex Model | Anotasi manual | - | Fondasi teori VA |
| 2 | **Buechel & Hahn** | **2017** | **Teks (EmoBank)** | **BiLSTM Regressor** | **Anotasi crowd** | **MSE** | **CCC ~0.70** |
| 3 | Ringeval et al. | 2019 | Audio + Video | LSTM + Attention | AVEC challenge | CCC | CCC ~0.58 |
| 4 | Acheampong et al. | 2021 | Teks | Transformer + BiLSTM | EmoBank, AffText | CCC + MSE | CCC ~0.74 |
| 5 | Deng et al. | 2021 | Wajah (gambar) | ResNet + VA head | AffectNet | CCC + CE | Acc ~63%, CCC ~0.60 |
| 6 | Savchenko | 2022 | Wajah (gambar) | EfficientNet + VA | AffectNet | CCC + MSE | CCC ~0.65 |

Pendekatan Valence-Arousal dalam *affective computing* berakar pada teori Circumplex Model yang diusulkan oleh Russell (1980). Model ini merepresentasikan emosi dalam ruang dua dimensi kontinu, di mana Valence menggambarkan polaritas emosi (positif–negatif) dan Arousal menggambarkan intensitas aktivasi emosional (tinggi–rendah). Meskipun menjadi fondasi teoretis yang sangat berpengaruh, model ini awalnya dikembangkan melalui anotasi manual dalam konteks psikologi eksperimental dan belum dilengkapi dengan mekanisme komputasi otomatis.

Buechel dan Hahn (2017) mengoperasionalkan model dimensional ini dalam domain komputasi melalui pengembangan dataset EmoBank, yang menyediakan anotasi Valence dan Arousal untuk korpus teks berbahasa Inggris. Dengan menggunakan arsitektur BiLSTM sebagai model regresi dan MSE sebagai fungsi loss, mereka memperoleh CCC sekitar 0.70 untuk prediksi Valence. Kontribusi utama penelitian ini adalah penyediaan benchmark dataset yang memungkinkan pelatihan model prediksi VA berbasis teks. Namun, penggunaan MSE sebagai satu-satunya fungsi loss memiliki keterbatasan karena MSE hanya mengukur jarak numerik tanpa memperhitungkan kecocokan pola distribusi antara prediksi dan ground truth.

Ringeval et al. (2019) mengusulkan pendekatan prediksi VA menggunakan LSTM dengan mekanisme attention pada data multimodal (audio dan video) dalam konteks AVEC Challenge, dan memperoleh CCC sekitar 0.58. Penelitian ini menunjukkan bahwa prediksi VA pada data temporal memerlukan pemodelan dinamika temporal yang kompleks. Keterbatasan utamanya terletak pada performa CCC yang masih relatif rendah, terutama pada dimensi Arousal, yang mengindikasikan bahwa arsitektur berbasis LSTM belum sepenuhnya mampu menangkap variasi intensitas emosional secara akurat.

Acheampong et al. (2021) menunjukkan peningkatan yang signifikan dengan menggunakan arsitektur Transformer dikombinasikan dengan BiLSTM pada dataset EmoBank dan AffText, serta mengadopsi kombinasi CCC dan MSE sebagai fungsi loss, dan berhasil mencapai CCC sekitar 0.74. Penggunaan kombinasi CCC + MSE terbukti lebih efektif dibandingkan MSE saja karena CCC secara eksplisit mengukur *agreement* antara distribusi prediksi dan ground truth, bukan sekadar jarak numerik. Penelitian ini menjadi dasar pemilihan fungsi loss pada VA Regressor dalam penelitian ini.

Deng et al. (2021) mengaplikasikan pendekatan VA pada domain pengenalan ekspresi wajah menggunakan ResNet dengan VA head pada dataset AffectNet, dan memperoleh akurasi klasifikasi sekitar 63% dengan CCC sekitar 0.60. Pendekatan ini menunjukkan bahwa fitur VA dapat diintegrasikan sebagai auxiliary task bersamaan dengan klasifikasi emosi diskret. Namun, performa CCC yang terbatas dan domain yang berfokus pada wajah menunjukkan bahwa pendekatan tersebut tidak dapat langsung ditransfer ke domain coretan anak yang memiliki karakteristik visual yang jauh berbeda.

Savchenko (2022) meningkatkan performa prediksi VA pada domain wajah dengan menggunakan arsitektur EfficientNet dan kombinasi CCC + MSE loss pada dataset AffectNet, mencapai CCC sekitar 0.65. Meskipun terdapat peningkatan dibandingkan Deng et al. (2021), pendekatan ini masih terbatas pada modalitas visual tunggal dan domain ekspresi wajah, tanpa memanfaatkan informasi tekstual atau konteks semantik yang dapat memperkaya prediksi emosi.

Pola perkembangan yang ditunjukkan oleh penelitian-penelitian di atas mengonfirmasi bahwa kualitas model VA bergantung pada keseimbangan antara ketepatan numerik dan kesesuaian pola prediksi. Selain itu, belum ada penelitian yang mengintegrasikan fitur VA yang diprediksi dari teks ke dalam arsitektur multimodal image-text untuk klasifikasi emosi pada gambar coretan anak. Oleh karena itu, skema pelatihan VA Regressor yang dirumuskan pada BAB III mempertahankan kombinasi CCC dan MSE sebagai komponen optimasi utama, dengan penyesuaian pada domain coretan anak.

#### D. Tabel Perbandingan Komprehensif SOTA

Tabel 2.4 merinci komparasi lintas dimensi secara sistematis dari paradigma penelitian ini jika disandingkan dengan pendekatan literatur SOTA paling mutakhir maupun yang memiliki relavansi logis tertinggi:

**Tabel 2.4 Perbandingan Komprehensif Penelitian SOTA**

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

Emosi merupakan respons kompleks yang melibatkan komponen fisiologis, kognitif, dan perilaku terhadap stimulus tertentu (Scherer, 2005). Dalam bidang psikologi, emosi dipahami sebagai kondisi afektif yang muncul secara spontan sebagai reaksi terhadap pengalaman internal maupun eksternal, dan dapat memengaruhi persepsi, pengambilan keputusan, serta interaksi sosial individu. Pada anak-anak, emosi sering kali diekspresikan melalui media nonverbal seperti gambar coretan, yang menjadikannya sumber informasi penting untuk memahami kondisi psikologis anak.

Dalam konteks *affective computing*, terdapat dua pendekatan utama untuk merepresentasikan emosi secara komputasional. Pendekatan pertama adalah model kategoris (*discrete*), yang mengelompokkan emosi ke dalam kategori-kategori diskret seperti *happy*, *sad*, *angry*, *fear*, *surprise*, dan *disgust* sebagaimana diusulkan oleh Ekman (1992). Model ini memiliki keunggulan dalam kesederhanaan interpretasi dan kemudahan anotasi, namun tidak mampu menangkap gradasi atau nuansa emosi yang berada di antara dua kategori, serta mengabaikan fakta bahwa emosi manusia bersifat spektrum kontinu.

Pendekatan kedua adalah model dimensional (*continuous*), yang merepresentasikan emosi dalam ruang kontinu dengan dimensi-dimensi tertentu. Model dimensional yang paling berpengaruh adalah Circumplex Model of Affect yang diusulkan oleh Russell (1980), yang menempatkan emosi pada dua sumbu utama yaitu Valence (positif–negatif) dan Arousal (aktif–tenang). Keunggulan utama pendekatan ini terletak pada kemampuannya dalam menangkap variasi emosional yang halus karena setiap kata emosi dianggap mewakili rentang perasaan yang dapat saling tumpang tindih tanpa batas pemisah yang kaku. Penelitian ini mengadopsi kedua pendekatan secara komplementer, di mana klasifikasi utama menggunakan label diskret (Happiness dan Sadness) namun diperkaya dengan fitur dimensional Valence-Arousal untuk memberikan representasi emosi yang lebih kaya dan informatif.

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

Representasi keadaan afektif di dalam ruang dimensional secara tidak langsung mendepresiasi hambatan diskretisasi kluster biner, yang tergambar secara nyata pada *scatter map* koordinat kartesius Gambar 2.2. Rekonfigurasi *mapping* sentimen ini memungkinkan pelacakan ragam transisional (*nuance*) emosional yang sebelumnya mengalami eliminasi heuristik dalam klasifikasi linier.

Dalam lingkup spesifik penelitian ini, *circumplex* dimanfaatkan sepenuhnya sebagai proposisi fundamental guna memformulasikan injeksi variabel kontinuitas afektif prediktif, sedemikian sehingga sistem utama pada BAB III yang difokuskan pada pengelompokan kelas luaran diskret mampu memanfaatkan penonjolan distribusi sentimen tak terarah (*ungoverned sentiment intensity*).

**Tabel 2.5 Dimensi pada Circumplex Model of Affect**

| Dimensi | Deskripsi | Rentang |
|---------|-----------|---------|
| **Valence** | Tingkat kesenangan atau ketidaksenangan | Negatif ↔ Positif |
| **Arousal** | Tingkat aktivasi atau energi | Tenang ↔ Aktif |

Tabel 2.5 menyoroti bahwa diferensiasi parameter *Valence* serta *Arousal* mengakomodasi ortogonalitas variabel independen; kutub *Valence* mendedahkan polaritas kesan komplementer (*valensi sentimen*), dan sumbu *Arousal* menetapkan besaran ekuilibrium (*sustainment state*). Keselarasan integrasi keduanya menjamin penangkapan ekspresi kognitif non-normatif subjek uji.

Model ini memungkinkan representasi emosi yang lebih nuansa dibandingkan kategori diskret, karena setiap emosi dapat ditempatkan pada titik tertentu dalam ruang dua dimensi. Implikasi praktisnya, hasil prediksi VA dapat digunakan sebagai sinyal tambahan untuk mendukung keputusan klasifikasi utama.

### 2.2.2 Gambar Coretan Anak (Children's Drawings)

#### A. Signifikansi Psikologis

Gambar coretan anak telah lama digunakan sebagai alat asesmen psikologis karena anak-anak seringkali mengekspresikan perasaan dan emosi mereka melalui gambar (Malchiodi, 1998). Beberapa karakteristik gambar coretan anak yang berkaitan dengan emosi:

**Tabel 2.6 Elemen Visual dan Asosiasi Emosi pada Coretan Anak**

| Elemen Visual | Asosiasi Emosi |
|---------------|----------------|
| Warna cerah | Emosi positif (happy) |
| Warna gelap | Emosi negatif (sad) |
| Garis tebal/tegas | Energi tinggi |
| Garis lemah/tipis | Energi rendah |
| Objek tersenyum | Kebahagiaan |
| Objek menangis | Kesedihan |

Pemetaan elemen visual terstruktur pada Tabel 2.6 memberikan rasionalisasi psikologis preliminer bahwa muatan afektif dapat dideduksi dari pemaknaan karakteristik grafis. Kendatipun relasi kausal tersebut tidak merepresentasikan determinisme mutlak bagi setiap individu, regularitas pola ini menyusun fondasi hipotesis bahwa struktur visual dari coretan mengandung peranti sinyal afektif laten yang dapat didekripsi oleh inferensi komputasi cerdas.

Dalam pelaksanaannya, tabel ini perlu dibaca bersama konteks multimodal karena makna visual sering dipengaruhi narasi anak pada teks refleksi. Prinsip tersebut konsisten dengan desain BAB III yang tidak hanya mengandalkan citra, tetapi juga memadukannya dengan informasi tekstual dan VA.

#### B. Tantangan dalam Analisis Otomatis

Analisis otomatis gambar coretan anak menghadapi sejumlah tantangan yang membedakannya dari domain pengenalan gambar konvensional. Tantangan utama adalah tingginya variasi gaya menggambar antar individu dan kelompok usia (Lowenfeld & Brittain, 1987), di mana anak yang lebih muda cenderung menghasilkan coretan yang lebih sederhana dan tidak terstruktur dibandingkan anak yang lebih tua, sehingga model harus mampu menangani spektrum kompleksitas visual yang sangat lebar. Selain itu, gambar coretan anak seringkali bersifat abstrak dan tidak merepresentasikan objek nyata secara literal (Thomas & Silk, 1990), berbeda dengan dataset gambar umum seperti ImageNet (Deng et al., 2009) yang memuat objek-objek dengan bentuk yang dapat dikenali secara jelas. Tingkat abstraksi ini menyulitkan model berbasis CNN untuk mengekstraksi fitur visual yang bermakna secara emosional. Tantangan lainnya berkaitan dengan ketergantungan makna gambar terhadap konteks dan penjelasan dari anak itu sendiri (Brechet et al., 2009), di mana gambar yang tampak serupa secara visual dapat memiliki muatan emosi yang berbeda tergantung pada narasi yang menyertainya. Ketergantungan kontekstual inilah yang menjadi salah satu motivasi utama penelitian ini untuk mengadopsi pendekatan multimodal, yang memanfaatkan teks refleksi anak sebagai sumber informasi pelengkap guna mengatasi ambiguitas interpretasi visual.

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

Alur konstruksi fitur visual terdistribusi secara inkremental berlandaskan prinsip *local receptive fields* hingga abstraksi tingkat konseptual, sebagaimana dipresentasikan pada komputasi sekuensial Gambar 2.3. Tingkatan konvolusional hierarkis tersebut mendedahkan keunggulan asimtotik CNN dalam menyandikan karakter tekstur, formasi morfologis, serta struktur spasial citra mentah.

Bila ditinjau secara domain, goresan coretan (*strokes*) anak merestrukturisasi pola persepsi visual yang bersifat nir-struktur dan abstrak. Oleh sebab itu, penguasaan konseptual atas fungsionalitas layer CNN menyokong pengambilan keputusan arsitektural spesifik pada tahap perancangan di BAB III.

**Tabel 2.7 Fungsi Layer pada CNN**

| Layer | Fungsi |
|-------|--------|
| **Convolutional** | Ekstraksi fitur hierarkis lokal melalui penyaringan konvolusi terbobot |
| **Pooling** | Reduksi dimensi spasial dan mempertahankan *translation invariance* |
| **Fully Connected** | Pemetaan keputusan komprehensif berdasarkan himpunan fitur terekstraksi |

Tabel 2.7 menjabarkan bahwa masing-masing modul fungsional dari arsitektur konvolusional memiliki otonomi tugas yang berbeda tetapi diorganisir secara interdependen guna mengerucutkan probabilitas prediksi terminal. Kegagalan pada tahap pengekstraksian fitur pendahuluan akan langsung mereduksi akurasi klasifikasi tingkat inferensi sentral.

Secara praktis, pemetaan fungsi ini menjadi landasan saat menentukan bagian jaringan yang dipakai sebagai feature extractor pada penelitian. Dengan demikian, desain model pada BAB III tetap memiliki justifikasi teoretis yang kuat dari sisi visi komputer.

#### B. ResNet (Residual Network)

**ResNet** (He et al., 2016) memperkenalkan konsep *residual learning* yang memungkinkan pelatihan jaringan sangat dalam. Konsep kunci adalah *skip connection*:

$$y = F(x) + x \tag{1}$$

Formula (1) menunjukkan bahwa keluaran blok residual merupakan penjumlahan antara transformasi terpelajar dan masukan awal.

Dimana $F(x)$ adalah transformasi yang dipelajari dan $x$ adalah input asli. Mekanisme *skip connection* ini memungkinkan gradien mengalir langsung tanpa degradasi saat jaringan semakin dalam, sehingga mengatasi masalah *vanishing gradient* yang kerap terjadi pada arsitektur CNN konvensional dengan kedalaman tinggi.

```mermaid
flowchart TB
    INPUT["Input Image\n(224 × 224 × 3)"] --> CONV1["Conv 7×7, 64\nStride 2"]
    CONV1 --> BN1["BatchNorm + ReLU"]
    BN1 --> POOL["MaxPool 3×3\nStride 2"]

    POOL --> RB1["Residual Block ×N\n(64 filters)"]
    RB1 --> RB2["Residual Block ×N\n(128 filters)"]
    RB2 --> RB3["Residual Block ×N\n(256 filters)"]
    RB3 --> RB4["Residual Block ×N\n(512 / 2048 filters)"]

    RB4 --> GAP["Global Average\nPooling"]
    GAP --> FC["Fully Connected\n(num_classes)"]
    FC --> OUT[/"Output"/]

    subgraph ResBlock ["Residual Block Detail"]
        direction LR
        X_IN["x"] --> CONV_A["Conv → BN → ReLU\nConv → BN"]
        CONV_A --> ADD["⊕ Add"]
        X_IN -. "Skip Connection" .-> ADD
        ADD --> RELU_OUT["ReLU → y"]
    end
```

**[Gambar 2.4 Arsitektur Umum ResNet dengan Mekanisme Skip Connection]**

Gambar 2.4 memvisualisasikan struktur makro arsitektur ResNet beserta detail blok residualnya. Pada level makro, citra masukan berukuran 224 × 224 piksel diproses melalui lapisan konvolusi awal berukuran 7 × 7 dengan *stride* 2, diikuti operasi *batch normalization*, aktivasi ReLU, dan *max pooling*. Selanjutnya, data dilewatkan secara berurutan melalui empat kelompok blok residual dengan jumlah filter yang bertambah progresif (64, 128, 256, hingga 512 atau 2048 bergantung pada varian kedalaman). Pada setiap blok residual, transformasi konvolusi $F(x)$ dijumlahkan langsung dengan masukan asli $x$ melalui *skip connection* (garis putus-putus), sehingga keluaran menjadi $y = F(x) + x$ sesuai Formula (1). Mekanisme penjumlahan ini mempertahankan aliran informasi dan gradien secara langsung walaupun jaringan memiliki kedalaman puluhan hingga ratusan lapisan. Fitur akhir diagregasi menggunakan *Global Average Pooling* sebelum dipetakan ke dimensi keluaran melalui lapisan *Fully Connected*.

Arsitektur ResNet yang digunakan dalam penelitian ini:

**Tabel 2.8 Varian ResNet yang Digunakan**

| Varian | Kedalaman | Output Dimension | Penggunaan |
|--------|-----------|------------------|------------|
| ResNet18 | 18 layers | 512 | Ekstraksi fitur visual spasial makro (*global context*) |
| ResNet50 | 50 layers | 2048 | Ekstraksi fitur diskriminatif regio spesifik (*fine-grained*) |

Perbandingan metrik struktural pada Tabel 2.8 memperlihatkan kaidah justifikasi empiris atas seleksi varian hibrida dari arsitektur ResNet. Secara spesifik, kedalaman topologi ResNet50 disyaratkan mutlak dalam menyarikan deskriptor visual regional berkepadatan tinggi (2048D), sementara ResNet18 secara komplementer diadopsi untuk memetakan agregasi konteks gambar holistik bermodal penalti komputasi asimtotik yang lebih ringan.

Pembagian fungsi tersebut konsisten dengan rancangan pada BAB III yang memisahkan jalur region feature dan global feature. Sinkronisasi ini penting agar pemilihan arsitektur tidak bersifat ad hoc, tetapi mengikuti kebutuhan representasi multimodal secara terukur.

#### C. Deteksi Region Berbasis Tinta (Ink-Based Region Detection)

Teknik klasifikasi gambar yang komprehensif sering kali tidak cukup hanya dengan menganalisis gambar secara keseluruhan (*global feature*), melainkan perlu dipecah menjadi elemen-elemen lokal atau wilayah (*regions*) yang memuat informasi spesifik. Pada kasus gambar coretan anak, elemen-elemen ini dapat berupa goresan pena individu, batas objek, atau figur tertentu yang digambar.

Pendekatan *ink-based region detection* adalah teknik prapemrosesan penemuan wilayah penarik (*region of interest* / ROI) yang berfokus pada pemisahan goresan tinta dari piksel latar belakang (*background*). Karena coretan anak (seperti pada dataset KIDO) sering memiliki komposisi kosong (*white space*) yang dominan dan goresan yang tidak beraturan, mendeteksi di mana tepatnya tinta menempel adalah kunci agar model visi (seperti ResNet) tidak memproses area kosong yang tidak relevan.

Tahapan utama dalam pendekatan ini secara teoretis meliputi:
1. **Grayscale dan Binarisasi:** Transformasi gambar ke skala abu-abu dan kemudian menjadi citra biner (hitam-putih mutlak) menggunakan metode *thresholding* (e.g., *Otsu's method* atau *Adaptive Thresholding*) untuk menonjolkan piksel tinta dengan jelas.
2. **Operasi Morfologi (Dilasi dan Erosi):** Penggunaan struktur elemen metematis untuk menyambungkan garis-garis tinta yang terputus (*dilation*) atau menghilangkan derau kecil (*erosion*). Hal ini penting untuk membentuk klaster goresan utama menjadi satu entitas.
3. **Ekstraksi Kontur (Contour Finder):** Algoritma topologis yang melacak batas piksel tinta dan latar belakang untuk menemukan kurva tertutup berkelanjutan.
4. **Pembentukan Bounding Box:** Membuat kotak pembatas terkecil (koordinat x, y, lebar, dan tinggi) yang membungkus setiap kontur signifikan. Setiap bagian gambar dalam *bounding box* ini di-*crop* dan dijadikan masukan spasial yang bersifat *fine-grained* untuk fitur jaringan CNN (Anderson et al., 2018).
Setelah keempat tahap di atas dijalankan dan seluruh bounding box terbentuk, tahap selanjutnya adalah memberikan skor kuantitatif pada setiap region kandidat untuk menentukan prioritasnya. Region yang terlalu kecil terlebih dahulu difilter berdasarkan ambang batas area minimum, kemudian region yang tersisa diberi skor menggunakan formula kombinasi berbobot sebagai berikut:

$$S_r = \alpha \cdot R_{ink} + (1 - \alpha) \cdot \min(1.0,\ R_{area} \times \beta) \tag{11}$$

Di mana $S_r$ adalah skor akhir region, $R_{ink}$ adalah *ink ratio* yaitu rasio jumlah piksel tinta terhadap total piksel dalam bounding box yang merepresentasikan kepadatan goresan tinta, dan $R_{area}$ adalah *relative area* yaitu rasio luas bounding box terhadap luas keseluruhan gambar yang merepresentasikan proporsi ukuran region. Parameter $\alpha$ (default 0.7) adalah bobot untuk komponen ink ratio yang memberikan prioritas lebih besar pada kepadatan goresan, sedangkan $\beta$ (default 5.0) adalah faktor penskalaan yang berfungsi menormalisasi nilai relative area agar berada pada rentang yang sebanding dengan ink ratio. Fungsi $\min(1.0, \cdot)$ memastikan komponen area tidak melebihi batas atas 1.0.

Pembobotan $\alpha = 0.7$ pada komponen *ink ratio* mencerminkan bahwa kepadatan goresan tinta merupakan indikator utama relevansi suatu region dalam konteks coretan anak, karena area dengan konsentrasi tinta yang tinggi lebih cenderung mengandung elemen visual yang bermakna secara emosional. Komponen *relative area* dengan bobot $(1 - \alpha) = 0.3$ berfungsi sebagai sinyal pelengkap agar region dengan ukuran yang sangat kecil tidak mendominasi seleksi meskipun memiliki kepadatan tinta yang tinggi. Setelah seluruh region mendapatkan skor, dipilih $K$ region dengan skor tertinggi sebagai representasi lokal gambar. Pemilihan jumlah $K$ yang tetap (*fixed-size*) memastikan dimensi tensor bersifat seragam untuk keperluan *batching* pada GPU selama pelatihan. Pendekatan ini menjamin model hanya berfokus pada representasi visual yang memuat tarikan *ink* aktual, sehingga fitur region yang disalurkan ke dalam mekanisme *cross-modal attention* bernilai jauh lebih padat makna dan objektif secara representasi emosional.

### 2.2.4 Natural Language Processing (NLP)

#### A. BERT (Bidirectional Encoder Representations from Transformers)

**BERT** (Devlin et al., 2019) adalah model bahasa berbasis Transformer (Vaswani et al., 2017) yang menggunakan *bidirectional context* untuk memahami teks. BERT dilatih melalui dua tahap utama, yaitu *pre-training* dan *fine-tuning*. Pada tahap pre-training, BERT dilatih pada korpus teks berskala besar menggunakan dua tugas, yaitu *Masked Language Model* (MLM) yang memprediksi token yang disamarkan berdasarkan konteks sekitarnya, dan *Next Sentence Prediction* (NSP) yang mempelajari hubungan antar kalimat. Setelah pre-training, BERT dapat di-*fine-tune* untuk berbagai tugas downstream seperti klasifikasi teks, pengenalan entitas, maupun regresi, dan telah terbukti mencapai performa state-of-the-art pada berbagai benchmark NLP (Wang et al., 2018). Keunggulan utama BERT dibandingkan model bahasa sebelumnya terletak pada mekanisme *bidirectional* yang mempertimbangkan konteks dari kiri dan kanan secara bersamaan, sehingga menghasilkan representasi semantik yang lebih kaya dan kontekstual.

```mermaid
flowchart LR
    A["[CLS] Token"] --> B["BERT Encoder"]
    C["Token 1"] --> B
    D["Token 2"] --> B
    E["..."] --> B
    F["[SEP] Token"] --> B
    B --> G["Hidden States<br/>[B, T, 768]"]
```

**[Gambar 2.5 Arsitektur BERT]**

Representasi BERT menekankan pembentukan konteks token secara dua arah sebelum menghasilkan hidden states, yang divisualisasikan pada Gambar 2.5. Mekanisme ini penting untuk tugas emosi karena makna emosional suatu kata sering bergantung pada kata sebelum dan sesudahnya.

Keluaran hidden states dari BERT kemudian menjadi fondasi bagi tahap pemodelan urutan lanjutan, misalnya melalui BiGRU pada arsitektur penelitian. Dengan demikian, peran BERT tidak berdiri sendiri, tetapi menjadi bagian dari rantai ekstraksi fitur teks yang dijabarkan pada BAB III.

#### B. RoBERTa (Robustly Optimized BERT Approach)

**RoBERTa** (Liu et al., 2019) adalah varian BERT yang telah dioptimasi secara menyeluruh untuk meningkatkan performa representasi bahasa. Berbeda dengan BERT, RoBERTa dilatih dengan durasi yang lebih lama dan batch size yang lebih besar untuk meningkatkan stabilitas optimasi. RoBERTa juga menghapus tugas *Next Sentence Prediction* (NSP) yang berdasarkan eksperimen empiris dianggap tidak memberikan kontribusi signifikan terhadap performa downstream (Liu et al., 2019), serta menerapkan strategi *dynamic masking* yang mengubah pola masking pada setiap epoch pelatihan sehingga model terpapar pada variasi konteks yang lebih beragam. Selain itu, RoBERTa menggunakan korpus pelatihan yang jauh lebih besar dibandingkan BERT, termasuk data dari CommonCrawl News dan OpenWebText (Zhu et al., 2015), yang mencakup miliaran token dari berbagai sumber teks. Kombinasi optimasi-optimasi tersebut menjadikan RoBERTa lebih unggul dalam berbagai tugas NLP (Conneau et al., 2020), termasuk tugas regresi yang menjadi kebutuhan utama dalam penelitian ini untuk memprediksi nilai Valence dan Arousal secara kontinu.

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

**[Gambar 2.6 Cross-Modal Attention]**

Skema pada Gambar 2.6 menggambarkan proses penyelarasan antar representasi visual dan tekstual sehingga model dapat mempelajari pasangan informasi yang saling relevan. Mekanisme ini menjadi kunci untuk mengurangi kesenjangan semantik antara objek visual dan narasi teks.

Dalam praktiknya, penyelarasan ini umumnya diimplementasikan melalui mekanisme **QKV Attention** (*Query*, *Key*, *Value*). QKV Attention adalah varian *scaled dot-product attention* yang mengukur kecocokan antara dua sumber informasi. Misalkan $Q$ adalah representasi dari satu modalitas (contoh: teks), sedangkan $K$ dan $V$ adalah representasi dari modalitas lain (contoh: region gambar). Formula matematisnya diadopsi dari Vaswani et al. (2017):

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V \tag{6b}$$

Penghitungan skor $\frac{QK^T}{\sqrt{d_k}}$ berfungsi mengevaluasi korelasi referensial antara *Query* dan *Key*. Jika terdapat kesamaan semantik antara fitur gambar dan representasi kata, skor *dot-product* akan bernilai tinggi. Bobot ini kemudian diubah menjadi probabilitas melalui fungsi `softmax`, dan digunakan untuk mengambil informasi yang relevan dari matriks $V$. Konsep ini memungkinkan penyelarasan yang sangat selektif, sehingga model dapat mengabaikan region gambar yang tidak memiliki kaitan dengan teks deskripsi.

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

**[Gambar 2.7 Paradigma Multimodal Learning]**

Proses multimodal tidak berhenti pada penggabungan data, melainkan menuntut strategi fusi yang sesuai dengan karakter setiap modalitas seperti terlihat pada Gambar 2.7. Keputusan pemilihan strategi fusi akan memengaruhi seberapa efektif informasi komplementer dapat dimanfaatkan model.

Konteks ini penting untuk penelitian karena data utama memadukan citra coretan dan teks refleksi yang memiliki sifat representasi berbeda. Oleh sebab itu, rancangan pada BAB III menempatkan tahap fusi sebagai komponen sentral, bukan tahap tambahan.

#### B. Strategi Fusi

**Tabel 2.9 Strategi Fusi Multimodal**

| Strategi | Deskripsi | Kelebihan | Kekurangan |
|----------|-----------|-----------|------------|
| **Early Fusion** | Agregasi representasi pada tahapan analitikal *feature level* | Mengeksplisitkan konvergensi interaksi *cross-modal* pradini | Rentan terhadap redundansi dan *curse of dimensionality* |
| **Late Fusion** | Penyatuan asimputis di fase formulasi keputusan terminal | Menawarkan modularitas ekstrem dan keluwesan adaptasi independen | Eliminasi dini akan potensi persilangan referensial antar-sumber fitur homogen |
| **Hybrid Fusion** | Rekonsolidasian keseimbangan fusi level entitas dan prediktif | Menjaga stabilitas atensi lokal serempak dengan fiksasi heuristika global | Elevasi kurva kompleksitas hiperparameter secara komputasional |

Tabel 2.9 mengeksplorasi dialektika metodologis atau tarikan limitasi (*trade-off*) substansial mengenai volume interaksi laten antarfitur (*feature entanglement*) yang bertentangan dengan ambang efisiensi parametrik. *Early fusion* merepresentasikan komprehensi tak terbatas namun mensyaratkan kalkulasi spasio-dimensional berketelitian tinggi, sedangkan orientasi *late fusion* patuh pada penyederhanaan beban eksekusi meskipun menanggalkan elaborasi lintas saluran yang halus. Oleh karenanya, penentuan skema gabungan merupakan keputusan sentral.

Dengan mempertimbangkan trade-off tersebut, penelitian ini mengambil arah hibrida melalui alignment dan fusion bertahap sebagaimana dirinci pada BAB III. Pendekatan itu dipilih untuk menjaga interaksi multimodal tetap kuat tanpa mengorbankan stabilitas pelatihan.

#### C. Weighted Logit Fusion

Dalam konteks klasifikasi multimodal berbasis dua cabang (*dual-branch*), salah satu pendekatan *late fusion* pada level keputusan yang umum digunakan adalah *weighted logit fusion*. Teknik ini menggabungkan output *logits* dari masing-masing cabang modalitas dengan bobot tertentu sebelum dikenakan fungsi aktivasi akhir (misalnya *softmax*). Secara formal, *weighted logit fusion* dirumuskan sebagai berikut:

$$\text{logits}_{final} = w_{A} \cdot \text{logits}_A + w_{B} \cdot \text{logits}_B \tag{9}$$

Di mana $\text{logits}_A$ dan $\text{logits}_B$ adalah vektor *logits* dari masing-masing cabang klasifikasi, sedangkan $w_{A}$ dan $w_{B}$ adalah parameter bobot yang menentukan kontribusi relatif setiap cabang terhadap keputusan akhir dengan syarat $w_{A} + w_{B} = 1$. Pendekatan ini memberikan fleksibilitas untuk mengatur prioritas modalitas yang dianggap lebih dominan dalam konteks tugas tertentu. Sebagai contoh, pada tugas klasifikasi emosi yang sangat bergantung pada informasi visual, bobot cabang visual dapat ditetapkan lebih besar dibandingkan cabang tekstual. Keunggulan *weighted logit fusion* dibandingkan dengan *concatenation* sederhana terletak pada kemampuannya untuk mempertahankan ruang keputusan masing-masing cabang secara independen, sehingga noise dari satu modalitas tidak langsung mendominasi keputusan akhir (Gandhi et al., 2022).

### 2.2.7 Image-Text Interaction Network (ITIN)

*Image-Text Interaction Network* (ITIN) merupakan arsitektur jaringan saraf dalam berbasis multimodal yang dirancang khusus untuk mengeksplorasi hubungan antara wilayah afektif pada gambar dan kata-kata yang relevan dalam teks. Berbeda dengan metode multimodal konvensional yang hanya menggabungkan fitur global, ITIN berfokus pada penyelarasan (*alignment*) tingkat halus antara fragmen lokal dari kedua modalitas tersebut untuk mengeksplorasi interaksi lintas-modal pada tingkat yang lebih detail (Zhu dkk., 2022). Zhu dkk. (2022) telah mengembangkan kerangka kerja ITIN yang terdiri dari beberapa komponen utama sebagai berikut:

**a. Ekstraksi Fitur Regional dan Tekstual**

ITIN menggunakan Faster R-CNN yang telah dilatih sebelumnya pada dataset Visual Genomes untuk mendeteksi wilayah gambar dan mengekstraksi representasi fiturnya. Pada modalitas teks, setiap kata disematkan menggunakan BERT-Base dan kemudian diproses melalui *Bidirectional Gated Recurrent Unit* (Bi-GRU) untuk merangkum informasi konteks dalam kalimat tersebut.

**b. Cross-Modal Alignment Module**

Modul ini bertujuan untuk menyelaraskan wilayah gambar dan kata-kata dalam kalimat pada ruang penyematan (*embedding space*). Berdasarkan mekanisme *cross-modal attention*, modul ini mengamati kata-kata dalam kalimat terhadap setiap wilayah gambar untuk menemukan informasi tekstual yang paling sesuai untuk setiap wilayah.

**c. Adaptive Cross-Modal Gating Module**

Mengingat tidak semua pasangan wilayah-kata yang dipelajari selaras dengan sempurna, ITIN memperkenalkan gerbang lunak (*soft gate*) untuk mengontrol intensitas fusi fitur secara adaptif. Gerbang ini akan memberikan nilai tinggi untuk memanfaatkan pasangan yang selaras dengan baik, atau nilai rendah untuk menyaring informasi negatif dari pasangan yang tidak selaras. Secara matematis, mekanisme gerbang adaptif ini dirumuskan sebagai:

$$g = \sigma(W_g [F_{img}, F_{txt}] + b_g) \tag{9a}$$

$$\text{Fused} = g \odot F_{img} + (1 - g) \odot F_{txt} \tag{9b}$$

Di mana $g$ mewakili skor probabilitas gerbang dari rentang $[0,1]$ yang dihitung berdasarkan gabungan fitur visual $F_{img}$ dan tekstual $F_{txt}$, serta $\sigma$ adalah fungsi aktivasi *sigmoid*. Nilai $g$ yang mendekati 1 menunjukkan bahwa pasangan wilayah-kata tersebut selaras dengan baik sehingga informasi interaktifnya dipertahankan, sedangkan nilai $g$ yang mendekati 0 menandakan bahwa pasangan tersebut tidak selaras sehingga informasinya disaring (Zhu dkk., 2022).

**d. Integrasi Informasi Konteks**

Selain interaksi lokal, ITIN mengintegrasikan fitur konteks individu dari masing-masing modalitas karena objek atau kata yang sama dapat membangkitkan emosi berbeda dalam konteks yang berbeda. Fitur konteks visual diekstraksi menggunakan ResNet18, sementara fitur konteks tekstual dihasilkan melalui rata-rata representasi kata dalam kalimat.

```mermaid
flowchart TB
    subgraph Encoders ["Feature Encoders"]
        IE["Image Encoder\n(Faster R-CNN)"]
        TE["Text Encoder\n(BERT + BiGRU)"]
    end
    
    subgraph Interaction ["Cross-Modal Interaction"]
        CMA["Cross-Modal\nAlignment Module"]
        GF["Adaptive Cross-Modal\nGating Module"]
    end
    
    subgraph Context ["Context Integration"]
        VC["Visual Context\n(ResNet18)"]
        TC["Text Context\n(Mean Pooling)"]
    end

    subgraph Classifier ["Classification"]
        MLP["Multilayer Perceptron"]
        SM["Softmax"]
        OUT["Prediction"]
    end
    
    IE --> CMA
    TE --> CMA
    CMA --> GF
    GF --> MLP
    IE --> VC
    TE --> TC
    VC --> MLP
    TC --> MLP
    MLP --> SM
    SM --> OUT
```

**[Gambar 2.8 Kerangka Kerja ITIN (Zhu dkk., 2022)]**

Gambar 2.8 mengilustrasikan kerangka kerja menyeluruh dari arsitektur ITIN yang membagi proses pengolahan data menjadi beberapa tahapan sistematis. Proses dimulai dengan ekstraksi fitur secara simultan, di mana gambar diproses melalui Faster R-CNN dan teks melalui lapisan *Word Embedding* serta BiGRU. Komponen inti berupa *Cross-Modal Alignment Module* dan *Adaptive Cross-Modal Gating Module* bekerja secara berurutan untuk menangkap interaksi antara fragmen lokal dan memutuskan seberapa banyak informasi interaktif yang harus diteruskan melalui nilai gerbang. Secara paralel, jaringan juga mengekstraksi fitur konteks visual dan tekstual global untuk digabungkan dengan fitur penyelarasan lokal. Seluruh representasi fitur terintegrasi ini kemudian diumpankan ke dalam beberapa lapisan *multilayer perceptron* dan diakhiri dengan klasifikasi *softmax* untuk memprediksi label sentimen akhir, seperti positif, netral, atau negatif.

### 2.2.8 Valence-Arousal Regression

#### A. Pendekatan Regresi untuk Emosi Dimensional

Berbeda dengan klasifikasi diskret, **regresi VA** memprediksi nilai kontinu untuk dimensi Valence dan Arousal. Pendekatan ini memungkinkan representasi emosi yang lebih granular dan mampu menangkap nuansa gradasi emosi yang tidak terakomodasi oleh sistem pelabelan kategorikal.

#### B. Arsitektur Model VA Regressor

Model regresi VA yang digunakan pada penelitian ini mengadopsi arsitektur *pre-trained* **RoBERTa-base** (Liu et al., 2019) sebagai *encoder* bahasa, yang dilengkapi dengan *regression head* berupa lapisan linier tunggal untuk memproyeksikan representasi semantik kontekstual ke ruang dua dimensi kontinu (*Valence* dan *Arousal*).

```mermaid
flowchart TB
    subgraph Input ["Input"]
        TXT[/"Teks Deskripsi"/]
    end

    subgraph Tokenization ["Tokenization"]
        TXT --> TOK["AutoTokenizer\n(roberta-base)"]
        TOK --> IDS["input_ids\n[B, T]"]
        TOK --> MASK["attention_mask\n[B, T]"]
    end

    subgraph Encoder ["Transformer Encoder"]
        IDS --> ROBERTA["RoBERTa-base\n(pretrained, 12 layers)"]
        MASK --> ROBERTA
        ROBERTA --> HIDDEN["Hidden States\n[B, T, 768]"]
        HIDDEN --> CLS["[CLS] Token\n[B, 768]"]
    end

    subgraph Head ["Regression Head"]
        CLS --> FC["Linear Layer\n768 → 2"]
        FC --> OUT["Output\n[B, 2]"]
    end

    subgraph Output ["Output"]
        OUT --> VAL["Valence\n(1–5)"]
        OUT --> ARO["Arousal\n(1–5)"]
    end
```

**[Gambar 2.9 Arsitektur VA Regressor Berbasis RoBERTa]**

Gambar 2.9 mengilustrasikan arsitektur VA Regressor yang terdiri dari empat tahap pemrosesan. Pada tahap pertama, masukan teks deskriptif di-*tokenize* menggunakan *AutoTokenizer* dari RoBERTa-base, menghasilkan representasi `input_ids` dan `attention_mask` berdimensi $[B, T]$ di mana $B$ adalah *batch size* dan $T$ adalah panjang sekuens. Tahap kedua memanfaatkan *encoder* Transformer RoBERTa-base yang terdiri dari 12 lapisan *self-attention* untuk menghasilkan *hidden states* kontekstual berdimensi $[B, T, 768]$. Dari himpunan tersebut, representasi token `[CLS]` ($[B, 768]$) diekstraksi sebagai ringkasan makna kalimat secara keseluruhan. Pada tahap ketiga, vektor `[CLS]` dipetakan melalui satu lapisan linier (*Linear Layer*) berdimensi $768 \rightarrow 2$ untuk menghasilkan prediksi dua nilai kontinu. Tahap terakhir menginterpretasikan keluaran tersebut sebagai skor *Valence* dan *Arousal* dalam rentang skala 1 sampai 5 sesuai konvensi anotasi dataset EmoBank (Buechel & Hahn, 2017). Pendekatan arsitektur ini dikategorikan sebagai *fine-tuning* karena bobot RoBERTa-base yang telah di-*pretrain* dioptimasi lebih lanjut secara *end-to-end* bersama *regression head* selama pelatihan pada data EmoBank.

#### C. Loss Function untuk VA Regression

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

#### D. Metrik Kalibrasi Expected Calibration Error (ECE)

Untuk mengukur probabilitas keandalan dan kualitas kalibrasi (keyakinan) model dari nilai luaran probabilitas *logits* di klasifikasi akhirnya, digunakan formulasi **Expected Calibration Error (ECE)** (Guo et al., 2017):

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \cdot |\text{acc}(B_m) - \text{conf}(B_m)| \tag{10}$$

Di mana ECE mempartisi probabilitas inferensi prediksi empiris ($n$) ke sejumlah blok keranjang observasi ekuabel ($M$). Evaluasi ditujukan untuk mengobservasi tingkat deviasi rata-rata per margin akurasi blok *bins* $acc(B_m)$ terhadap intensitas probabilitas kepastian skor *confidence* model tersebut $conf(B_m)$.

### 2.2.9 Metrik Evaluasi

Evaluasi kinerja pemodelan secara empiris dapat diukur menggunakan beberapa metrik standar dalam bidang *machine learning* (Sokolova & Lapalme, 2009). Pada riset multimodal, evaluasi disesuaikan dengan jenis objektif fungsional dari masing-masing lapisan keluaran (klasifikasi, regresi, dan keandalan probabilitas).

#### A. Metrik Klasifikasi

**Tabel 2.10 Metrik Evaluasi Klasifikasi**

| Metrik | Formula | Deskripsi |
|--------|---------|-----------|
| Accuracy | $\frac{TP + TN}{TP + TN + FP + FN}$ | Persentase jumlah tebakan model yang tepat dari keseluruhan data uji |
| Precision | $\frac{TP}{TP + FP}$ | Ketepatan prediksi positif |
| Recall | $\frac{TP}{TP + FN}$ | Sensitivitas deteksi |
| F1-Score | $2 \cdot \frac{P \cdot R}{P + R}$ | Rata-rata harmonik *precision* dan *recall* |

Tabel 2.10 merupakan metrik klasifikasi yang dipilih untuk memberi gambaran yang berimbang. *Precision*, *recall*, dan F1-score diperlukan untuk membaca keseimbangan akurasi prediksi model pada tiap-tiap kelas emosi tanpa bergantung mutlak ke skala akurasi agregat (Sokolova & Lapalme, 2009). Secara keseluruhan, presisi gabungan mendeteksi kecenderungan apakah model memihak *false positive* maupun *false negative* dibandingkan tebakan aslinya.

Selain metrik evaluasi di atas, tugas klasifikasi emosi diskret pada sistem ITIN memerlukan fungsi loss yang sesuai untuk mengoptimasi distribusi probabilitas kelas selama pelatihan. **Cross-Entropy Loss** merupakan fungsi loss standar untuk tugas klasifikasi yang mengukur ketidaksesuaian antara distribusi probabilitas prediksi model dan distribusi target sebenarnya (Goodfellow et al., 2016). Secara formal, Cross-Entropy Loss untuk klasifikasi multi-kelas didefinisikan sebagai:

$$\mathcal{L}_{CE} = -\sum_{c=1}^{C} y_c \log(\hat{y}_c) \tag{12}$$

Formula (12) menghitung penalti berdasarkan seberapa jauh distribusi probabilitas prediksi model menyimpang dari label target.

Di mana $C$ adalah jumlah kelas, $y_c$ adalah label kebenaran aktual (*ground truth*) biner yang bernilai 1 untuk kelas target dan 0 untuk kelas lainnya, dan $\hat{y}_c$ adalah probabilitas prediksi model untuk kelas $c$ yang diperoleh melalui fungsi softmax atas logits. Karena $y_c$ hanya bernilai 1 pada satu kelas target ($c^*$), formula ini secara efektif menghitung $-\log(\hat{y}_{c^*})$, sehingga memberikan penalti yang semakin besar ketika model memprediksi probabilitas rendah untuk kelas yang benar. Cross-Entropy Loss dengan jenis *Categorical Cross-Entropy* sangat cocok digunakan dalam kasus klasifikasi gambar dan analisis sentimen. Berdasarkan penelitian Li (2025), keunggulan utama dari Cross-Entropy Loss ini adalah kemampuannya dalam mencapai tingkat konvergensi yang lebih cepat dibandingkan fungsi loss lainnya, serta memberikan akurasi yang lebih tinggi dan kemampuan generalisasi yang lebih kuat pada berbagai skenario validasi maupun pengujian. Oleh karena itu, Cross-Entropy Loss dipilih untuk komponen klasifikasi ITIN pada penelitian ini (Goodfellow et al., 2016).



#### B. Metrik Regresi

Untuk komponen pemodelan nilai afektif kontinu seperti regresor *Valence* dan *Arousal*, parameter unjuk kerja mengandalkan perbandingan prediksi menggunakan pendekatan fungsi jarak. Indikator metrik mencakup jarak galat numerik absah *Mean Squared Error* (MSE) dan koefisien keselarasan *Concordance Correlation Coefficient* (CCC) (Lin, 1989), sebagaimana diuraikan secara numerik melalui Formula (7) dan (8) pada pembahasan sebelumnya. Kombinasi eksponensial di antara keduanya menegaskan optimasi fungsi agar mampu mendeteksi arah korelasi pergerakan variasi distribusinya.

#### C. Metrik Kalibrasi

Faktor keandalan skor kepercayaan regresi di luar dimensi afektif murni turut mendemonstrasikan signifikansinya dalam rekayasa evaluasi unjuk kerja dengan dukungan dari skor *Expected Calibration Error* (ECE) (Guo et al., 2017). Sesuai penjabaran pada Formula (10), utilitasnya bertumpu pada penilaian jarak numerik deviasi rata-rata tingkat kepercayaan absolut. 

### 2.2.10 Deployment Model dan Antarmuka Web

Untuk menjembatani model *machine learning* yang telah dilatih dengan pengguna akhir secara interaktif, diperlukan sebuah antarmuka yang efisien. Pada pengembangan aplikasi *deep learning* modern, pendekatan deployment yang umum direalisasikan adalah menggunakan aplikasi berbasis web dengan arsitektur *client-server*.

#### A. FastAPI
**FastAPI** adalah kerangka kerja web (*web framework*) yang mutakhir dan berkinerja tinggi untuk membangun *Application Programming Interface* (API) dengan Python, berdasarkan standardisasi *type hints*. FastAPI dikembangkan di atas ASGI (*Asynchronous Server Gateway Interface*) melalui *server* Uvicorn. Konfigurasi asinkron ini menyediakan kecepatan interaksi *request-response* tingkat tinggi tanpa memblokir fungsi (*non-blocking*), menjadikannya kerangka pilihan yang ideal untuk *model serving* dalam pipeline kecerdasan buatan, terutama untuk pemrosesan inferensi fitur kompleks seperti multimodal.

#### B. Templating Engine (Jinja2)
Fungsionalitas visualisasi antarmuka dalam FastAPI direalisasikan untuk pengguna (*frontend*) melalui integrasi *Server-Side Rendering* (SSR) menggunakan **Jinja2**. Jinja2 adalah *templating engine* Python yang memungkinkan injeksi langsung nilai variabel respons dari *backend server* (misalnya skor prediksi model maupun nilai *Valence-Arousal*) ke struktur statis dari dokumen HTML antarmuka (*client UI*). Pemanfaatan *engine* dinamis ini memastikan arsitektur website terpisah antara beban logika prediksi sentimen dan lapisan visual, meminimalisir redundansi dalam integrasi sistem web.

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
        O3["Antarmuka Web API"]
    end
    
    Input --> Theory
    Theory --> Method
    Method --> Output
```

**[Gambar 2.10 Kerangka Pemikiran Penelitian]**

Kerangka pada Gambar 2.10 merangkum alur logis dari permasalahan hingga luaran penelitian dengan menempatkan landasan teori sebagai penghubung antara input data dan metode yang diusulkan. Susunan ini menunjukkan bahwa keputusan metodologis tidak berdiri sendiri, tetapi diturunkan dari tinjauan pustaka dan teori yang relevan. Luaran pada penelitian ini tidak hanya berhenti pada abstraksi matriks performa komputasi, melainkan diwujudkan dalam prototipe antarmuka web interaktif di mana pengguna dapat memproyeksikan interpretasi emosional.

Relasi antarkomponen dalam kerangka ini disusun agar konsisten dengan BAB III, khususnya pada integrasi ITIN, mekanisme fusi lintas modal, serta pemanfaatan antarmuka pengguna berbasis API. Oleh karena itu, kerangka pemikiran berfungsi sebagai jembatan konseptual menuju implementasi eksperimen.

---

## Daftar Formula

1. *Skip Connection* (*Residual Network*) .............................................................. (1)
2. *Update Gate* (GRU) ............................................................................................ (2)
3. *Reset Gate* (GRU) ............................................................................................... (3)
4. *Candidate Hidden State* (GRU) ......................................................................... (4)
5. *New Hidden State* (GRU) .................................................................................... (5)
6. *Self-Attention* ...................................................................................................... (6)
7. *Cross-Modal QKV Attention* ........................................................................... (6b)
8. *Mean Squared Error* (MSE) ................................................................................ (7)
9. *Concordance Correlation Coefficient* (CCC) ..................................................... (8)
10. *Weighted Logit Fusion* ..................................................................................... (9)
11. *Adaptive Gating Probability* ............................................................................ (9a)
12. *Adaptive Gated Fusion* ................................................................................... (9b)
13. *Expected Calibration Error* (ECE) ..................................................................... (10)
14. *Region Scoring* (*Ink-Based Detection*) ............................................................. (11)
15. *Cross-Entropy Loss* (Klasifikasi) ...................................................................... (12)


---

## Daftar Pustaka

Acheampong, F. A., Nunoo-Mensah, H., & Chen, W. (2021). Transformer models for text-based emotion detection: A review of BERT-based approaches. *Artificial Intelligence Review*, *54*(8), 5789-5829. https://doi.org/10.1007/s10462-021-09958-2

Acosta, J. (2017). Using CNN and SVM for children's drawings classification. *Proceedings of the International Conference on Machine Learning and Applications*, 1-5.

Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1409.0473

Baltrusaitis, T., Ahuja, C., & Morency, L. P. (2019). Multimodal machine learning: A survey and taxonomy. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, *41*(2), 423-443. https://doi.org/10.1109/TPAMI.2018.2798607

Brechet, C., Baldy, R., & Picard, D. (2009). How do children draw emotional faces? *European Journal of Developmental Psychology*, *6*(4), 467-483. https://doi.org/10.1080/17405620801971473

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics*, 578-585. https://doi.org/10.18653/v1/E17-2092

Cho, K., Van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 1724-1734. https://doi.org/10.3115/v1/D14-1179

Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., ... & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 8440-8451. https://doi.org/10.18653/v1/2020.acl-main.747

Çiftçi, S., Akyüz, S., Eser, H. Y., & Sürer, E. (2021). KIDO: Emotion recognition in children's drawings using neural networks. *Children's Drawings and Emotion Recognition Dataset*. https://github.com/serdarciftci/KIDO

Deng, D., Shi, B., Jia, H., & Yin, J. (2021). Multi-task learning for valence-arousal and expression recognition. *Proceedings of the IEEE International Conference on Automatic Face and Gesture Recognition*, 1-5. https://doi.org/10.1109/FG52635.2021.9666913

Deng, J., Dong, W., Socher, R., Li, L. J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 248-255. https://doi.org/10.1109/CVPR.2009.5206848

Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics*, 4171-4186. https://doi.org/10.18653/v1/N19-1423

Ekman, P. (1992). An argument for basic emotions. *Cognition & Emotion*, *6*(3-4), 169-200. https://doi.org/10.1080/02699939208411068

Gandhi, A., Adhvaryu, K., Poria, S., Cambria, E., & Hussain, A. (2022). Multimodal sentiment analysis: A systematic review of history, datasets, multimodal fusion methods, applications, challenges and future directions. *Information Fusion*, *91*, 424-444. https://doi.org/10.1016/j.inffus.2022.09.025

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 770-778. https://doi.org/10.1109/CVPR.2016.90

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, *9*(8), 1735-1780. https://doi.org/10.1162/neco.1997.9.8.1735

Kiela, D., Bhooshan, S., Firooz, H., Perez, E., & Testuggine, D. (2019). Supervised multimodal bitransformers for classifying images and text. *arXiv preprint arXiv:1909.02950*. https://arxiv.org/abs/1909.02950

Koppitz, E. M. (1968). *Psychological evaluation of children's human figure drawings*. Grune & Stratton.

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, *86*(11), 2278-2324. https://doi.org/10.1109/5.726791

Lin, L. I. K. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics*, *45*(1), 255-268. https://doi.org/10.2307/2532051

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., ... & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv preprint arXiv:1907.11692*. https://arxiv.org/abs/1907.11692

Lowenfeld, V., & Brittain, W. L. (1987). *Creative and mental growth* (8th ed.). Macmillan.

Malchiodi, C. A. (1998). *Understanding children's drawings*. Guilford Press.

Ringeval, F., Schuller, B., Valstar, M., Cummins, N., Cowie, R., Tavabi, L., ... & Pantic, M. (2019). AVEC 2019 workshop and challenge: State-of-mind, detecting depression with AI, and cross-cultural affect recognition. *Proceedings of the 9th International on Audio/Visual Emotion Challenge and Workshop*, 3-12. https://doi.org/10.1145/3347320.3357688

Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, *39*(6), 1161-1178. https://doi.org/10.1037/h0077714

Sauter, L., Rossetto, L., & Schuldt, H. (2020). Multimodal emotion recognition in images. *Proceedings of the ACM International Conference on Multimedia*, 1348-1356. https://doi.org/10.1145/3394171.3413911

Savchenko, A. V. (2022). HSEmotion: High-speed emotion recognition library. *SoftwareX*, *18*, 101067. https://doi.org/10.1016/j.softx.2022.101067

Scherer, K. R. (2005). What are emotions? And how can they be measured? *Social Science Information*, *44*(4), 695-729. https://doi.org/10.1177/0539018405058216

Shen, X., Liu, W., Luo, Y., & Chen, Y. (2021). ITIN: Image-text interaction network for multimodal representation. *Proceedings of the 29th ACM International Conference on Multimedia*, 4321-4329. https://doi.org/10.1145/3474085.3475419

Thomas, G. V., & Silk, A. M. J. (1990). *An introduction to the psychology of children's drawings*. Harvester Wheatsheaf.

Tsai, Y. H. H., Bai, S., Liang, P. P., Kolter, J. Z., Morency, L. P., & Salakhutdinov, R. (2019). Multimodal transformer for unaligned multimodal language sequences. *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 6558-6569. https://doi.org/10.18653/v1/P19-1656

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, *30*, 5998-6008. https://papers.nips.cc/paper/7181-attention-is-all-you-need

Wang, A., Singh, A., Michael, J., Hill, F., Levy, O., & Bowman, S. R. (2018). GLUE: A multi-task benchmark and analysis platform for natural language understanding. *Proceedings of the 2018 EMNLP Workshop BlackboxNLP*, 353-355. https://doi.org/10.18653/v1/W18-5446

Xu, L., Mao, W., & Chen, G. (2023). CLIP-based multimodal approach for emotion recognition. *Proceedings of the IEEE International Conference on Multimedia and Expo*, 1-6. https://doi.org/10.1109/ICME55011.2023.00267

Xu, R., Xia, C., & Liang, K. (2015). Recognizing emotions in artworks using deep learning. *Proceedings of the ACM International Conference on Multimedia*, 693-696. https://doi.org/10.1145/2733373.2806255

Yildirim, O., & Sürer, E. (2022). Emotion classification from children's drawings using vision transformer. *Proceedings of the International Conference on Pattern Recognition*, 1-6.

Zadeh, A., Chen, M., Poria, S., Cambria, E., & Morency, L. P. (2017). Tensor fusion network for multimodal sentiment analysis. *Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing*, 1103-1114. https://doi.org/10.18653/v1/D17-1115

Zhu, Y., Kiros, R., Zemel, R., Salakhutdinov, R., Urtasun, R., Torralba, A., & Fidler, S. (2015). Aligning books and movies: Towards story-like visual explanations by watching movies and reading books. *Proceedings of the IEEE International Conference on Computer Vision*, 19-27. https://doi.org/10.1109/ICCV.2015.11

---

**[Halaman selanjutnya: BAB 3 - Metodologi Penelitian]**

