# BAB 3
# METODOLOGI PENELITIAN

---

## 3.1 Metode Penelitian

Penelitian ini menggunakan metode eksperimental dengan pendekatan *deep learning* untuk mengembangkan sistem klasifikasi emosi berbasis gambar coretan anak secara multimodal. Metode eksperimental merupakan metode penelitian yang bertujuan untuk mencari pengaruh perlakuan tertentu terhadap yang lain dalam kondisi yang terkendalikan (Sugiyono, 2019). Metode eksperimental dipilih karena penelitian ini bertujuan untuk menguji hipotesis bahwa integrasi fitur *Valence-Arousal* (VA) dapat meningkatkan akurasi klasifikasi emosi dibandingkan dengan pendekatan konvensional yang hanya mengandalkan label diskret.

Selain itu, penelitian ini mengadopsi arsitektur ITIN (Image-Text Interaction Network) dari penelitian Zhu dkk. (2022) yang dimodifikasi dengan penambahan komponen *Valence-Arousal* sebagai kontribusi utama, sehingga pendekatan multimodal ini menggabungkan tiga sumber informasi yaitu fitur visual dari gambar coretan, fitur tekstual dari deskripsi gambar, dan fitur afektif dari nilai *Valence-Arousal*. Alur penelitian turut diadaptasi dari kerangka eksperimental Zhu dkk. (2022) yang mencakup tahap persiapan data, pengembangan model, dan evaluasi, dengan dua modifikasi utama: pertama, ditambahkan tahap khusus pengembangan VA Regressor sebagai prasyarat sebelum memasuki tahap pengembangan arsitektur utama karena fitur *Valence-Arousal* tidak terdapat dalam kerangka ITIN asli; dan kedua, tahap evaluasi diperluas dengan subproses *deployment* antarmuka web sebagai keluaran sistem yang dapat digunakan secara interaktif oleh praktisi.

---

## 3.2 Alur Penelitian

Secara keseluruhan, penelitian ini dilaksanakan melalui empat tahapan utama yang sistematis dan hierarkis. Keluaran dari setiap tahap menjadi masukan langsung bagi tahap berikutnya sehingga semua alur membentuk satu kerangka kerja penelitian yang terstruktur. Tahapan tersebut diilustrasikan pada Gambar 3.1.

Tahap pertama berupa persiapan yang difokuskan pada persiapan aspek konseptual, menyiapkan data, dan merumuskan kebutuhan sistem. Tahap kedua yaitu menempatkan pengembangan VA Regressor sebagai prasyarat sebelum memasuki tahap pengembangan model utama, karena fitur VA yang dihasilkan akan digunakan sebagai masukan pada tahap ketiga. Tahap ketiga merupakan inti penelitian yang mengembangkan arsitektur ITIN dengan mengintegrasikan seluruh modalitas. Terakhir, tahap keempat meliputi evaluasi menyeluruh dan deployment sistem dalam bentuk antarmuka web yang dapat digunakan secara interaktif.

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

**Gambar 3.1 Diagram Alur Penelitian**

---

## 3.3 Persiapan

### Studi Literatur

Tahapan pertama yang dilakukan adalah studi literatur yang bertujuan untuk menggali landasan teoritis, mengidentifikasi kesenjangan penelitian, serta menetapkan arah pengembangan sistem yang akan dibangun. Studi literatur pada penelitian ini diarahkan pada tiga kelompok utama yaitu analisis emosi anak melalui coretan gambar dan ekspresi non-verbal, pendekatan multimodal untuk klasifikasi emosi berbasis gambar dan teks, serta representasi emosi dimensional melalui dimensi *Valence-Arousal*.

Pada kelompok pertama studi literatur menelusuri penelitian yang membahas gambar coretan anak sebagai media ekspresi afektif non-verbal, termasuk karakteristik visual yang berkorelasi dengan kondisi emosional subjek seperti penggunaan warna, ukuran, dan elemen grafis. Penelurusan juga mencakup penggunaan dataset KIDO yang dikembangkan oleh Çiftçi dkk. (2025) sebagai referensi utama domain data penelitian ini karena dataset tersebut merupakan satu-satunya korpus publik yang secara spesifik menyediakan pasangan gambar coretan anak dan teks refleksi dengan anotasi emosi biner.

Pada kelompok kedua studi literatur mengkaji arsitektur multimodal yang menggabungkan modalitas gambar dan teks, dengan fokus utama pada Image-Text Interaction Network (ITIN) yang dikembangkan oleh Zhu dkk. (2022). Model ITIN dipilih sebagai arsitektur referensi karena mekanisme *cross-modal alignment* dan *adaptive gating* yang dimilikinya terbukti efektif dalam menangkap keterkaitan antara region visual dan kata-kata dalam teks pada tugas analisis sentimen multimodal.

Kemudian kelompok terakhir atau ketiga, studi literatur menelusuri konsep *Valence-Arousal* sebagai representasi emosi dimensional yang diperkenalkan oleh Boateng dkk. (2022) melalui *Russell's Circumplex Model of Affect*. Kajian ini mencakup metode estimasi nilai VA dari modalitas teks menggunakan model berbasis transformer termasuk dataset EmoBank (Buechel & Hahn, 2017) sebagai korpus anotasi VA standar dan pendekatan regresi menggunakan RoBERTa untuk memperoleh nilai VA secara otomatis (Mendes & Martins, 2023).

Keberhasilan tahap ini ditandai dengan pemahaman yang mendalam mengenai perkembangan terbaru di ketiga kelompok penelitian tersebut. Luaran dari tahapan ini disampaikan pada Bab 1 dalam bentuk latar belakang dan rumusan masalah, serta pada Bab 2 dalam bentuk dasar teori dan tinjauan pustaka yang memetakan posisi penelitian ini terhadap studi-studi sebelumnya.

### Pengumpulan Dataset

Tahapan pengumpulan dataset dilakukan untuk menyiapkan seluruh data yang dibutuhkan oleh sistem, baik untuk pelatihan komponen VA Regressor maupun untuk pelatihan model ITIN utama. Terdapat dua dataset yang digunakan dalam penelitian ini, yaitu dataset utama KIDO dan dataset sekunder EmoBank.

#### KIDO

Dataset utama yang digunakan dalam penelitian ini adalah KIDO (*Children's Drawings Dataset*) yang dikembangkan oleh Çiftçi dkk. (2025) dan dapat diakses melalui repositori GitHub (https://github.com/serdarciftci/KIDO). Dataset tersebut dikumpulkan secara sistematis lebih dari enam bulan dari lingkungan pendidikan di kota Şanlıurfa negara Turki yang melibatkan 5.430 siswa sekolah dasar dan menengah berusia 6 hingga 14 tahun dari 27 sekolah perkotaan. Proses pengumpulan data dilakukan menggunakan media kertas fisik untuk menangkap karakteristik alami goresan tangan anak dan telah mematuhi protokol serta persetujuan etis dari Kementerian Pendidikan Nasional Republik Turki dan dewan etik Universitas Harran. Sebagai korpus multimodal, KIDO menyediakan label afeksi biner yaitu antara *Happy* dan *Sad* yang ditentukan langsung oleh para siswa melalui teks refleksi subjektif supaya menjamin bahwa label emosi tersebut benar-benar menggambarkan niat asli pembuatnya. Berikut merupakan rincian karakteristik datasetnya yang disajikan pada Tabel 3.1.

**Tabel 3.1 Karakteristik Dataset KIDO**

| Parameter | Nilai |
|---|---|
| Nama Dataset | KIDO (Children's Drawings Dataset) |
| Jumlah Subjek | 5.430 siswa |
| Rentang Usia | 6 – 14 tahun |
| Jumlah Gambar | 10.860 gambar |
| Jumlah Kelas Emosi | 2 kelas (Happy dan Sad) |
| Data Pendukung | Teks refleksi anak terkait alasan gambar merepresentasikan emosi tertentu |
| Pembagian Data | 85% data latih dan 15% data uji |

Dataset utama pada penelitian ini berbentuk pasangan modalitas, yaitu citra coretan dan teks refleksi yang menjelaskan konteks emosional di balik gambar. Karakter visual coretan cenderung bersifat non-objektif dan abstrak, sehingga makna semantik tidak selalu dapat diidentifikasi hanya dari pola piksel saja. Kondisi tersebut menuntut strategi ekstraksi fitur visual yang spesifik terhadap domain coretan anak dimana informasi tekstual berperan sebagai konteks pelengkap yang sering tidak tergambarkan secara langsung pada citra sehingga kombinasi dua modalitas ini menghasilkan representasi emosi yang lebih kaya dan lebih robust terhadap ambiguitas data visual.

#### EmoBank

Sebagai penunjang pelatihan komponen VA Regressor, penelitian juga menggunakan dataset EmoBank yang dikembangkan oleh Buechel dan Hahn (2017). EmoBank merupakan korpus bahasa Inggris yang berisi anotasi kontinu dari *Valence*, *Arousal*, dan *Dominance* yang digunakan sebagai tolak ukur standar untuk tugas regresi emosi dimensional. Karakteristik EmoBank disajikan pada Tabel 3.2 sebagai berikut:

**Tabel 3.2 Karakteristik Dataset EmoBank**

| Parameter | Nilai |
|---|---|
| Jumlah sampel | 10.000 kalimat |
| Skala *Valence* | 1 – 5 (negatif ke positif) |
| Skala *Arousal* | 1 – 5 (tenang ke aktif) |
| Skala *Dominance* | 1 – 5 (submisif ke dominan) |
| Bahasa | Inggris |

Pada Tabel 3.2 EmoBank menyediakan sekitar 10.000 kalimat berbahasa Inggris yang telah dianotasi secara lanjutan pada tiga dimensi emosi yaitu *Valence* yang merepresentasikan polaritas emosi dari negatif ke positif, *Arousal* yang merepresentasikan tingkat aktivasi emosional dari tenang ke aktif, dan Dominance yang merepresentasikan tingkat kendali emosional dari submisif ke dominan. Namun, dalam penelitian ini hanya dimensi Valence dan Arousal yang digunakan sebagai fitur input sedangkan dimensi *Dominance* tidak dimanfaatkan karena konsep *Russell's Circumplex Model of Affect* yang menjadi landasan teori penelitian ini hanya mendefinisikan dua sumbu utama saja.

### Analisis Kebutuhan Sistem

Tahapan ketiga dari persiapan yaitu analisis kebutuhan sistem dimana setelah studi literatur dilakukan secara menyeluruh dan dataset berhasil dikumpulkan, terdapat beberapa tantangan teknis utama yang teridentifikasi dan perlu diatasi dalam perancangan sistem.

Tantangan pertama adalah ketidakcocokan detektor region berbasis *object detection* konvensional terhadap karakteristik domain coretan anak yang bersifat abstrak. Faster RCNN yang digunakan oleh Zhu dkk. (2022) pada ITIN dilatih menggunakan dataset COCO berisi *natural images* memiliki kekurangan yaitu kemampuan deteksinya tidak optimal untuk mengenali goresan tinta abstrak pada coretan anak. Untuk mengatasi hal ini, direncanakan penggantian Faster RCNN dengan pendekatan *ink-based bounding box detection* berbasis OpenCV yang secara langsung mengidentifikasi area konten visual melalui binarisasi dan operasi morfologi tanpa bergantung pada model deteksi objek yang berat.

Selanjutnya, pada tantangan kedua belum ada representasi emosi afektif kontinu dalam arsitektur multimodal yang ada. ITIN yang dikembangkan oleh Zhu dkk. (2022) hanya mengandalkan label emosi diskret saja sehingga kehilangan informasi intensitas dan nuansa afektif yang dapat membedakan kondisi emosional secara lebih presisi. Untuk mengatasi hal ini, direncanakan integrasi komponen baru berupa VA Regressor berbasis RoBERTa yang dilatih pada dataset EmoBank supaya dapat menghasilkan nilai *Valence* dan *Arousal* dari teks refleksi anak secara otomatis.

Terakhir, tantangan ketiga adalah keterbatasan arsitektur ITIN dari Zhu dkk. (2022) dalam menyediakan alignment lintas modal atau *cross-modal fusion* yang cukup mendalam untuk domain data non-standar. *Single-stage alignment* pada ITIN tersebut hanya memberikan satu kesempatan penyelarasan antar modalitas yang belum tentu optimal. Untuk mengatasi hal ini, direncanakan penggantian dengan mekanisme *two-stage cross-attention* yang dilengkapi *residual connection* dan *summary attention*, sehingga model dapat melakukan *alignment* awal pada tahap pertama dan penyempurnaan (*refinement*) pada tahap kedua.

Selain kebutuhan fungsional model, analisis ini juga mengidentifikasi kebutuhan non-fungsional berupa kemampuan inferensi melalui antarmuka web yang memungkinkan penggunaan sistem secara interaktif oleh praktisi pendidikan dan kesehatan mental anak. Oleh karena itu, direncanakan pengembangan antarmuka berbasis FastAPI dengan visualisasi hasil prediksi emosi beserta nilai *Valence-Arousal* secara *real-time*.

Indikator keberhasilan tahapan ini adalah terpetakannya seluruh kebutuhan teknis dan non-fungsional sistem secara terperinci. Luaran dari tahapan ini berupa spesifikasi arsitektur sistem dan daftar komponen yang akan dikembangkan pada Tahap 2 dan Tahap 3.

---

## 3.4 Pengembangan Model VA

Tahap kedua adalah pengembangan model untuk menentukan nilai *Valence-Arousal* secara otomatis yang disebut dengan model VA Regressor. Model ini merupakan komponen yang bertugas memprediksi nilai *Valence* dan *Arousal* secara lanjutan dari teks refleksi anak. Tahap ini didahulukan sebelum pengembangan arsitektur ITIN utama karena fitur VA yang dihasilkan akan menjadi salah satu masukan pada Tahap 3.

### *Preprocessing* Data EmoBank

Sebelum digunakan untuk melatih VA Regressor, data teks dari EmoBank akan melewati tahapan pra-pemrosesan untuk menyesuaikan format input dengan arsitektur RoBERTa. Proses ini mencakup pembersihan teks dari karakter tidak relevan, normalisasi ke huruf kecil, tokenisasi menggunakan RoBERTa tokenizer dengan max_length sebesar 128, serta konversi ke tensor berupa input_ids dan attention_mask. Panjang maksimum 128 token dipilih berdasarkan distribusi panjang kalimat pada EmoBank yang sebagian besar tidak melampaui batas tersebut.

Setelah pra-pemrosesan, data dibagi menjadi tiga himpunan sesuai dengan pembagian bawaan dari EmoBank yaitu train, development atau validasi, dan test. Pembagian ini bersifat tetap mengikuti split resmi yang disediakan oleh dataset sehingga hasil eksperimen dapat dibandingkan secara langsung dengan penelitian lain yang menggunakan EmoBank (Buechel & Hahn, 2017). Normalisasi nilai target VA bersifat opsional dan dapat diaktifkan menggunakan argumen --normalize_labels apabila diperlukan penyeragaman skala sebelum pelatihan.

### Pengembangan Model

Model VA Regressor dikembangkan menggunakan arsitektur RoBERTa (Liu dkk., 2019) sebagai encoder teks dengan penambahan *regression head* di atasnya. RoBERTa dipilih karena optimasi pelatihannya yang lebih robust dibandingkan BERT standar terutama pada tugas regresi teks afektif. Arsitektur VA Regressor diilustrasikan pada Gambar 3.2 sebagai berikut:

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

**Gambar 3.2 Arsitektur VA Regressor**

Pada Gambar 3.2 diatas, arsitektur VA Regressor terdiri dari tiga blok utama yaitu tokenisasi, encoder transformer, dan regression head. Proses dimulai dari Teks Input yang merupakan kalimat teks refleksi anak dalam bahasa Inggris misalnya *"I drew this because I feel very happy today"*. Teks mentah ini belum dapat langsung diproses oleh model transformer dan perlu diubah ke dalam format numerik terlebih dahulu.

Tahap selanjutnya adalah AutoTokenizer RoBERTa-base, yaitu proses pemecahan teks menjadi unit-unit token menggunakan algoritma *Byte-Pair Encoding* (BPE). *Tokenizer* secara otomatis menambahkan token khusus [CLS] di awal dan [SEP] di akhir sekuens. Keluaran *tokenizer* berupa dua tensor, yaitu input_ids yang merepresentasikan indeks numerik setiap token dan attention_mask yang membedakan token nyata dari token padding. Panjang maksimum sekuens dibatasi 128 token sesuai konfigurasi pada Tabel 3.3.

Kedua tensor tersebut kemudian dilemparkan ke RoBERTa-base, sebuah model transformer berbasis *encoder-only* dengan 12 lapisan *self-attention* dan dimensi hidden sebesar 768. RoBERTa-base merupakan versi yang dioptimalkan dari BERT dengan strategi pelatihan yang lebih ketat termasuk penghapusan tugas *Next Sentence Prediction* dan pelatihan pada korpus yang lebih besar. Setiap token diproses secara paralel menghasilkan *Hidden States* berdimensi [B, T, 768]. Dari seluruh hidden states tersebut hanya representasi token [CLS] berdimensi [B, 768] yang diambil karena posisinya di awal sekuens memungkinkan *attention* model mengakumulasi informasi dari seluruh token lainnya.

Representasi [CLS] kemudian diproyeksikan melalui *Linear Layer* dengan dimensi input 768 dan dimensi output 2 pada *Regression Head* tanpa fungsi aktivasi, menghasilkan dua nilai skalar kontinu yaitu *Valence* dan *Arousal* dalam tensor [B, 2] dengan rentang skala 1 hingga 5. VA Regressor hanya menghasilkan nilai mentah [B, 2] ini sebagai outputnya.

### Pelatihan Model

Pelatihan VA Regressor dilakukan menggunakan data EmoBank yang telah diproses pada tahap sebelumnya. Pada Gambar 3.3 alur pelatihan VA *Regressor* terdiri dari tiga fase utama yaitu persiapan data, training loop, dan evaluasi. Pada fase *Data Preparation*, tahap pertama adalah pembacaan dataset EmoBank dan pembagiannya menjadi tiga himpunan yaitu train, dev (validasi), dan test. Himpunan dev digunakan untuk memantau performa selama pelatihan sedangkan himpunan test digunakan untuk evaluasi akhir setelah pelatihan selesai. Selanjutnya, setiap kalimat kemudian ditokenisasi menggunakan AutoTokenizer RoBERTa-base dengan panjang maksimum 128 token. Tahap terakhir pada fase ini adalah normalisasi label yang bersifat opsional dan dapat diaktifkan menggunakan argumen --normalize_labels. Apabila diaktifkan, nilai target VA yang semula berada pada skala 1–5 akan dinormalisasi ke rentang yang lebih seragam sebelum digunakan sebagai target pelatihan.

```mermaid
flowchart LR
    subgraph DataPrep ["Data Preparation"]
        D1["Load EmoBank\n(train/dev/test)"] --> D2["Tokenize\n(RoBERTa)"]
        D2 --> D3["Normalize Labels\n(optional)"]
    end
    
    subgraph Train ["Training Loop"]
        T1["Forward Pass"] --> T2["CCC + MSE Loss"]
        T2 --> T3["Backward Pass\n(AdamW)"]
        T3 --> T4["LR Scheduler\n(Linear Warmup)"]
    end
    
    subgraph Eval ["Evaluation"]
        E1["Validate on Dev Set"] --> E2["Compute Metrics\n(MSE, RMSE, Pearson,\nSpearman, CCC)"]
        E2 --> E3["Save Best Checkpoint\n(based on CCC)"]
    end
    
    DataPrep --> Train
    Train --> Eval
    Eval -->|"Next Epoch"| Train
```

**Gambar 3.3 Alur Pelatihan VA Regressor**

Pada fase *Training Loop*, data latih diumpankan melalui DataLoader dalam batch berukuran 16. Setiap iterasi terdiri dari *forward pass* yang menghasilkan prediksi VA dan penghitungan loss gabungan dibuat menggunakan Persamaan (13) dan Persamaan (14) yang dikombinasikan dengan cara:

$$Loss = \alpha \cdot \rho_c + (1 - \alpha) \cdot MSE \tag{17}$$

Selain *forward pass* ada juga *backward pass* yang berfungsi untuk menghitung gradien dan pembaruan bobot menggunakan optimizer AdamW. Setelah pembaruan bobot, LR Scheduler dengan *linear warmup* menyesuaikan *learning rate* secara bertahap dimulai dari nilai kecil pada awal pelatihan lalu meningkat secara linear hingga mencapai nilai target kemudian menurun kembali. Strategi ini membantu model melakukan adaptasi awal yang lebih stabil sebelum memasuki fase pembelajaran penuh.

Pada fase *Evaluation*, model dievaluasi pada himpunan dev di akhir setiap epoch menggunakan lima metrik secara bersamaan yaitu MSE, RMSE, *Pearson r* untuk mengukur korelasi linear, *Spearman ρ* untuk mengukur korelasi peringkat, dan CCC untuk mengukur kesesuaian distribusi secara keseluruhan. Keputusan penyimpanan checkpoint didasarkan pada nilai CCC validasi terbaik. Strategi *best-checkpoint saving* ini memastikan bahwa model yang tersimpan adalah versi dengan kemampuan generalisasi terbaik bukan sekadar model dari epoch terakhir yang berpotensi mengalami *overfitting*. Checkpoint terbaik inilah yang kemudian digunakan pada tahap 3.4.5 untuk mengekstraksi fitur VA dari seluruh data KIDO.

**Tabel 3.3 *Hyperparameter* Pelatihan VA Regressor**

| Parameter | Nilai |
|---|---|
| *Base Model* | RoBERTa-base |
| *Learning Rate* | 1e-5 |
| *Batch Size* | 16 |
| *Epochs* | 10 |
| *Loss Function* | Persamaan (17) |
| *CCC Weight* | 0.5 |
| *Max Sequence Length* | 128 |
| *Optimizer* | AdamW |
| *Weight Decay* | 0.01 |
| *LR Scheduler* | *Linear warmup* |
| *Normalize Labels* | False |
| *Seed* | 42 |

Pada Tabel 3.3, *Base Model* yang digunakan adalah RoBERTa-base karena kemampuannya yang lebih robust dibandingkan BERT standar pada tugas regresi teks afektif. *Learning Rate* ditetapkan pada nilai 1e-5 yang lebih konservatif dibandingkan nilai umum fine-tuning transformer agar bobot pretrained RoBERTa tidak mengalami perubahan terlalu drastis dan proses konvergensi berlangsung lebih stabil. *Batch Size* sebesar 16 dipilih dengan mempertimbangkan keterbatasan memori GPU RTX 3050 sekaligus memberikan estimasi gradien yang cukup stabil per iterasi. Jumlah *Epochs* sebesar 10 dipilih berdasarkan hasil eksperimen yang menunjukkan bahwa dengan learning rate sekecil 1e-5, model membutuhkan lebih banyak iterasi untuk mencapai konvergensi optimal dibandingkan learning rate yang lebih besar. *Loss Function* menggunakan Persamaan (17) dengan nilai $\alpha$ sebagai *CCC Weight* sebesar 0.5, artinya kontribusi CCC dan MSE dalam total loss dibobotkan secara seimbang. Strategi ini memastikan model mengoptimalkan ketepatan nilai absolut (MSE) sekaligus kesesuaian distribusi prediksi terhadap target (CCC) secara proporsional. *Max Sequence Length* sebesar 128 token sangat cukup dalam merepresentasikan hampir seluruh kalimat pada EmoBank tanpa membuang terlalu banyak konteks. *Optimizer* AdamW digunakan dengan *Weight Decay* sebesar 0.01 yang terintegrasi langsung membantu mencegah overfitting secara lebih efektif dibandingkan Adam standar. *LR Scheduler* menggunakan strategi *linear warmup* yang menaikkan learning rate secara bertahap dari nilai kecil di awal pelatihan hingga nilai target kemudian secara linear menurunkannya kembali sehingga model memiliki fase adaptasi yang stabil sebelum memasuki pembelajaran penuh. Opsi mematikan Normalize Labels dipertahankan untuk mengunci representasi emosi pada rentang Circumplex aslinya sehingga sinyal prediksi tidak terkompresi terlalu kecil ketika disalurkan sebagai fitur masukan pada ITIN. Terakhir, *Seed* ditetapkan pada nilai 42 untuk memastikan reproducibility eksperimen sehingga hasil pelatihan dapat direplikasi secara konsisten.

### Evaluasi Model

Setelah pelatihan selesai, performa VA Regressor dievaluasi menggunakan himpunan dev dan test dari EmoBank. Lima metrik digunakan secara bersamaan untuk memberikan gambaran performa yang lebih lengkap. *MSE* dan *RMSE* mengukur besarnya error prediksi secara absolut di mana nilai yang lebih rendah menunjukkan prediksi yang lebih akurat. *Pearson r* mengukur kekuatan korelasi linear antara nilai prediksi dan nilai target, sedangkan *Spearman ρ* mengukur korelasi berbasis peringkat yang lebih robust terhadap outlier. *CCC* mengukur kesesuaian distribusi secara menyeluruh dengan mempertimbangkan korelasi, perbedaan rata-rata, dan perbedaan variansi secara bersamaan. Checkpoint dengan nilai CCC validasi tertinggi disimpan sebagai model terbaik untuk digunakan pada tahap selanjutnya.

### Ekstraksi Fitur

Setelah model VA *Regressor* terbaik diperoleh, tahap berikutnya adalah menggunakannya untuk mengekstraksi nilai VA dari seluruh teks refleksi pada dataset KIDO. Proses ini dijalankan sekali untuk setiap split data (latih dan uji) dan hasilnya disimpan dalam format .csv untuk efisiensi *loading* pada Tahap 3. Dengan demikian, komputasi inferensi VA Regressor tidak perlu diulang pada setiap *epoch* pelatihan ITIN.
## 3.5 Pengembangan Arsitektur ITIN

Tahap ketiga merupakan inti penelitian, yaitu pengembangan arsitektur ITIN yang mengintegrasikan fitur visual, fitur tekstual, dan fitur VA menjadi satu sistem klasifikasi emosi yang terpadu. Tahap ini dibagi menjadi preprocessing data KIDO, perancangan arsitektur sistem, dan pelatihan model.

### *Preprocessing* Dataset KIDO

Sebelum data KIDO dimasukkan ke dalam pipeline model, seluruh sampel melewati tahapan pra-pemrosesan yang disesuaikan untuk masing-masing modalitas. Pra-pemrosesan dibagi menjadi dua jalur, yaitu jalur gambar dan jalur teks, yang berjalan secara paralel dan independen.

**A. Preprocessing Gambar**

Gambar coretan anak memiliki karakteristik yang berbeda dari dataset citra konvensional, yaitu latar belakang putih dengan goresan tinta gelap yang bersifat abstrak. Kondisi ini menuntut pendekatan pra-pemrosesan yang *domain-specific*, bukan sekadar augmentasi generik. Tahapan pra-pemrosesan gambar secara lengkap disajikan pada Tabel 3.4.

**Tabel 3.4 Tahapan Pra-Pemrosesan Gambar**

| Tahap | Operasi | Keterangan |
|-------|---------|------------|
| 1 | Load Gambar (BGR) | Gambar dibaca menggunakan `cv2.imread()` dalam format BGR |
| 2 | Konversi Grayscale | Menyederhanakan representasi piksel dari 3 kanal menjadi 1 kanal |
| 3 | Auto Invert (mean > 127) | Jika rata-rata piksel > 127 (latar terang), gambar diinvert agar tinta menjadi putih di atas latar gelap, memudahkan binarisasi |
| 4 | Binarisasi (Otsu/Adaptive) | Menghasilkan binary mask di mana piksel tinta bernilai 255 |
| 5 | Operasi Morfologi (Close + Open) | *Closing* menutup celah kecil pada goresan; *Opening* menghilangkan noise piksel yang terisolasi |
| 6 | Deteksi Kontur (`RETR_EXTERNAL`) | Mengidentifikasi batas luar area tinta membentuk kandidat bounding box. Jika ada objek di dalam objek lain (seperti donat, di mana ada lingkaran luar dan lubang di dalam), fitur RETR_EXTERNAL dalam cv2 hanya akan mendeteksi lingkaran luarnya saja dan mengabaikan lubang di dalamnya. |
| 7 | Filter `min_area` + Penggabungan BBox (IoU ≥ 0.15) | Menyaring region terlalu kecil, lalu menggabungkan bounding box yang tumpang tindih |
| 8 | Perhitungan Skor Region | Setiap region diberi skor: `0.7 × ink_ratio + 0.3 × min(1.0, relative_area × 5.0)` |
| 9 | Seleksi Top-K Region | Memilih K=36 region dengan skor tertinggi |
| 10 | Crop + Resize 224×224 + Normalisasi ImageNet | Region dipotong dari gambar asli, di-resize, lalu dinormalisasi untuk input ResNet50 |

Pada Tabel 3.4, tahap pertama adalah **Load Gambar (BGR)** yang membaca gambar coretan menggunakan fungsi `cv2.imread()` dalam format BGR (*Blue-Green-Red*), yaitu format standar representasi warna pada OpenCV. Tahap kedua adalah **Konversi Grayscale** yang menyederhanakan representasi piksel dari 3 kanal warna menjadi 1 kanal intensitas, sehingga proses binarisasi pada tahap selanjutnya dapat berjalan secara langsung tanpa perlu menangani informasi warna yang tidak relevan untuk deteksi kontur goresan tinta.

Tahap ketiga adalah **Auto Invert** yang secara otomatis memeriksa rata-rata nilai piksel seluruh gambar. Jika nilai rata-rata melebihi 127, sistem mengidentifikasi bahwa gambar memiliki latar belakang terang dengan goresan tinta gelap, lalu melakukan inversi agar tinta menjadi piksel terang di atas latar gelap. Inversi ini diperlukan karena tahap binarisasi berikutnya mengasumsikan objek target (tinta) bernilai piksel tinggi. Tahap keempat adalah **Binarisasi** yang mengonversi gambar grayscale menjadi citra biner menggunakan metode Otsu atau Adaptive thresholding, menghasilkan *binary mask* di mana piksel tinta bernilai 255 (putih) dan latar belakang bernilai 0 (hitam). Metode Otsu secara otomatis menentukan threshold optimal berdasarkan distribusi histogram, sementara metode Adaptive digunakan sebagai alternatif apabila kondisi pencahayaan gambar tidak seragam.

Tahap kelima adalah **Operasi Morfologi** yang menerapkan dua jenis operasi secara berurutan: *Closing* untuk menutup celah kecil pada goresan yang mungkin terputus-putus akibat tekanan pena yang tidak konsisten, dan *Opening* untuk menghilangkan noise berupa piksel-piksel kecil terisolasi yang bukan merupakan bagian dari goresan. Tahap keenam adalah **Deteksi Kontur** menggunakan `cv2.findContours` dengan mode `RETR_EXTERNAL` yang hanya mengidentifikasi batas luar (*external contour*) dari setiap area tinta, mengabaikan kontur internal seperti lubang di dalam objek. Pendekatan ini memastikan setiap kelompok goresan yang saling terhubung diperlakukan sebagai satu entitas region tunggal.

Tahap ketujuh adalah **Filter dan Penggabungan** yang menyaring kandidat bounding box berdasarkan `min_area` (default 300 piksel) untuk menghilangkan region yang terlalu kecil, kemudian menggabungkan bounding box yang saling tumpang tindih dengan threshold IoU ≥ 0.15 agar tidak terjadi duplikasi region pada area yang sama. Tahap kedelapan adalah **Perhitungan Skor Region** yang menggunakan formula `0.7 × ink_ratio + 0.3 × min(1.0, relative_area × 5.0)`, di mana `ink_ratio` merepresentasikan kepadatan goresan tinta dalam bounding box (bobot 70%) dan `relative_area` merepresentasikan proporsi luas region terhadap total gambar (bobot 30%). Pembobotan yang lebih besar pada `ink_ratio` memastikan region dengan konten goresan yang padat diprioritaskan.

Tahap kesembilan adalah **Seleksi Top-K Region** yang memilih K=36 region dengan skor tertinggi sebagai masukan model, memastikan dimensi tensor bersifat seragam (*fixed-size*) untuk keperluan batching. Tahap kesepuluh adalah **Crop, Resize, dan Normalisasi** yang memotong setiap region dari gambar asli (bukan dari gambar biner), menskalakannya ke ukuran 224×224 piksel, lalu menerapkan normalisasi menggunakan mean dan standar deviasi ImageNet agar distribusi piksel sesuai dengan ekspektasi backbone ResNet50 yang telah dilatih pada ImageNet.

Untuk keperluan *global context extraction* menggunakan ResNet18, gambar di-resize menjadi 224×224 piksel dan dinormalisasi menggunakan mean dan standar deviasi ImageNet. Setiap crop region yang dihasilkan pada tahap 6 juga melalui proses resize dan normalisasi yang sama sebelum diproses oleh ResNet50 per region. Hasil ekstraksi region features kemudian disimpan dalam format `.npz` agar tidak perlu diulang pada setiap epoch pelatihan.

**B. Preprocessing Teks**

Teks refleksi anak pada dataset KIDO merupakan kalimat narasi dalam bahasa Inggris dengan gaya penulisan spontan. Pra-pemrosesan teks dirancang untuk mempertahankan konteks emosional asli narasi anak sambil menyesuaikan format input dengan kebutuhan model BERT. Tahapan pra-pemrosesan teks disajikan pada Tabel 3.5.

**Tabel 3.5 Tahapan Pra-Pemrosesan Teks**

| Tahap | Operasi | Keterangan |
|-------|---------|------------|
| 1 | Pembersihan Teks | Penghapusan karakter khusus, URL, dan simbol tidak relevan |
| 2 | Normalisasi Huruf | Konversi ke huruf kecil (*lowercase*) untuk konsistensi token |
| 3 | Tokenisasi BERT | Menggunakan `BertTokenizer` dengan `max_length=128` |
| 4 | Padding/Truncation | Penyeragaman panjang sekuens dengan token `[PAD]` |
| 5 | Konversi ke Tensor | Menghasilkan `input_ids`, `attention_mask`, dan `token_type_ids` |

Pada Tabel 3.5, tahap pertama adalah **Pembersihan Teks** yang menghapus karakter khusus, URL, dan simbol-simbol tidak relevan yang dapat mengganggu proses tokenisasi. Teks refleksi anak yang bersifat spontan terkadang mengandung artefak karakter yang tidak membawa makna emosional, sehingga pembersihan ini memastikan hanya konten linguistik bermakna yang dipertahankan. Tahap kedua adalah **Normalisasi Huruf** yang mengonversi seluruh teks ke huruf kecil (*lowercase*) untuk memastikan konsistensi representasi token; tanpa normalisasi ini, kata yang sama dengan variasi kapitalisasi akan dipetakan ke token yang berbeda oleh tokenizer.

Tahap ketiga adalah **Tokenisasi BERT** yang memecah teks menjadi unit-unit subword menggunakan `BertTokenizer` dengan batas panjang maksimum `max_length=128`. Nilai 128 token dipilih karena teks refleksi anak pada KIDO umumnya berupa kalimat pendek hingga sedang yang tidak melampaui batas tersebut, sehingga informasi kontekstual tidak terpotong. Tokenizer secara otomatis menambahkan token khusus `[CLS]` di awal dan `[SEP]` di akhir sekuens sebagai penanda batas kalimat. Tahap keempat adalah **Padding/Truncation** yang menyeragamkan panjang seluruh sekuens dalam satu batch; kalimat yang lebih pendek dari `max_length` ditambahkan token `[PAD]` di bagian akhir, sedangkan kalimat yang melebihi batas dipotong. Penyeragaman panjang ini diperlukan agar tensor input memiliki dimensi yang seragam untuk pemrosesan paralel pada GPU. Tahap kelima adalah **Konversi ke Tensor** yang mengubah hasil tokenisasi menjadi tiga tensor PyTorch: `input_ids` berisi indeks numerik setiap token dalam kosakata BERT, `attention_mask` berisi nilai biner (1 untuk token nyata, 0 untuk padding) agar model mengabaikan posisi padding saat komputasi attention, dan `token_type_ids` berisi penanda segmen kalimat yang diperlukan oleh arsitektur BERT.

### Pengembangan Arsitektur

**A. Arsitektur Keseluruhan**

Sistem yang dikembangkan terdiri dari beberapa komponen utama yang terintegrasi dalam arsitektur ITIN yang dimodifikasi (Zhu et al., 2022). Diagram arsitektur keseluruhan ditunjukkan pada Gambar 3.4.

```mermaid
flowchart TB
    subgraph Input ["Input Layer"]
        IMG[/"Gambar Coretan"/]
        TXT[/"Deskripsi Teks"/]
    end
    
    subgraph FeatureExtraction ["Feature Extraction"]
        IMG --> REGION["Region Feature Extractor\n(ResNet50 + Ink-based Detection)"]
        IMG --> GLOBAL["Global Feature Extractor\n(ResNet18)"]
        TXT --> BERT["BERT + BiGRU Encoder"]
        TXT --> VA_REG["VA Regressor\n(RoBERTa, pretrained)"]
        
        REGION --> FEAT_R["Region Features [K × 2048]"]
        GLOBAL --> FEAT_G["Global Features [512]"]
        BERT --> FEAT_T["Text Tokens [T × 1024]"]
        BERT --> FEAT_TC["Text Context [B × 1024]\n(Mean Pooling)"]
        VA_REG --> FEAT_VA["VA Features [64]"]
    end
    
    subgraph Fusion ["Cross-Modal Fusion (Two-Stage)"]
        FEAT_R --> GATED["GatedFusionNew\n(Two-Stage QKV Attention)"]
        FEAT_T --> GATED
        GATED --> OUT_I["Fused Image [B, 1024]"]
        GATED --> OUT_T["Fused Text [B, 1024]"]
    end
    
    subgraph Classification ["Dual-Branch Classifier"]
        OUT_I --> BA["Branch A: [fused_img, img_ctx, va]\n1024+512+64 = 1600"]
        FEAT_G --> BA
        FEAT_VA --> BA
        
        OUT_T --> BB["Branch B: [fused_txt, txt_ctx, va]\n1024+1024+64 = 2112"]
        FEAT_TC --> BB
        FEAT_VA --> BB
        
        BA --> WF["0.7 × Logits_A + 0.3 × Logits_B"]
        BB --> WF
        WF --> OUTPUT[/"Prediksi Emosi\n(Happy / Sad)"/]
    end
    
    Input --> FeatureExtraction
    FeatureExtraction --> Fusion
    Fusion --> Classification
```

**[Gambar 3.4 Arsitektur Sistem ITIN dengan Integrasi VA]**

Pada Gambar 3.4, arsitektur sistem terdiri dari empat layer utama yang bekerja secara hierarkis: Input Layer, Feature Extraction, Cross-Modal Fusion, dan Dual-Branch Classifier. Pada **Input Layer**, sistem menerima dua masukan berupa pasangan gambar coretan anak dan deskripsi teks refleksi yang menyertai gambar tersebut. Kedua modalitas ini menjadi sumber informasi komplementer — gambar menyediakan informasi visual mengenai pola goresan, sedangkan teks menyediakan konteks naratif mengenai alasan di balik emosi yang digambarkan.

Pada layer **Feature Extraction**, setiap modalitas diproses melalui jalur-jalur independen yang berjalan secara paralel. Gambar coretan diarahkan ke dua jalur ekstraksi visual: (1) **Region Feature Extractor** yang menggabungkan Ink-based Detection untuk mendeteksi area goresan bermakna dan ResNet50 sebagai backbone untuk menghasilkan vektor fitur per region berdimensi `[K × 2048]`, di mana K=36 adalah jumlah region yang dipilih; dan (2) **Global Feature Extractor** berbasis ResNet18 yang menghasilkan representasi konteks visual keseluruhan gambar berdimensi `[512]` tanpa melalui segmentasi region. Di sisi tekstual, deskripsi teks diarahkan ke dua jalur: (1) **BERT + BiGRU Encoder** yang menghasilkan representasi token berdimensi `[T × 1024]` untuk alignment detail lintas modal pada level kata-region; dan (2) **VA Regressor** berbasis RoBERTa yang telah dilatih pada EmoBank (Tahap 2) untuk menghasilkan fitur Valence-Arousal berdimensi `[64]` sebagai sinyal afektif kontinu. Keempat representasi fitur ini — region features, global features, text features, dan VA features — secara kolektif menyediakan informasi visual lokal, visual global, semantik tekstual, dan afektif emosional yang saling melengkapi.

Pada layer **Cross-Modal Fusion**, region features dan text features diumpankan ke modul **GatedFusionNew** yang mengimplementasikan two-stage QKV attention. Mekanisme ini menjalankan dua tahap alignment bidireksional: tahap pertama melakukan alignment awal antara region visual dan token teks, sedangkan tahap kedua melakukan *refinement* untuk memperbaiki keselarasan yang dihasilkan tahap pertama. Output modul ini berupa dua vektor terpisah, yaitu **Fused Image** `[B, 1024]` dan **Fused Text** `[B, 1024]`, yang masing-masing merepresentasikan modalitas visual dan tekstual yang telah diperkaya dengan informasi lintas modal. Pemisahan output menjadi dua vektor (bukan satu vektor gabungan) memungkinkan setiap modalitas mempertahankan identitasnya hingga tahap klasifikasi akhir.

Pada layer **Dual-Branch Classifier**, klasifikasi dilakukan melalui dua cabang terpisah yang masing-masing menerima fitur fusi modalitasnya, konteks modalitas tunggal, dan fitur VA. **Branch A** (Image Branch) menggabungkan fused image (`1024`), visual context dari ResNet18 (`512`), dan VA features (`64`) menghasilkan total dimensi `1600`. **Branch B** (Text Branch) menggabungkan fused text (`1024`), text context dari mean pooling BiGRU (`1024`), dan VA features (`64`) menghasilkan total dimensi `2112`. Fitur VA disuplai ke kedua branch secara bersamaan sehingga informasi afektif kontinu memengaruhi keputusan klasifikasi dari sisi visual maupun tekstual. Output akhir dihitung melalui weighted logit fusion dengan formula `0.7 × Logits_A + 0.3 × Logits_B`, di mana bobot yang lebih besar pada branch visual mencerminkan prioritas pada modalitas gambar sebagai media utama ekspresi emosi anak. Hasil akhir berupa prediksi kelas emosi (Happy atau Sad) beserta skor probabilitasnya. Selain itu, nilai Valence dan Arousal yang dihasilkan oleh VA Regressor juga diterjemahkan menjadi label emosi deskriptif agar lebih mudah diinterpretasikan oleh pengguna. Pemetaan nilai VA ke label emosi disajikan pada Tabel 3.6.

**Tabel 3.6 Pemetaan Nilai Valence-Arousal ke Label Emosi Deskriptif**

| Valence | Arousal | Label Emosi |
|---------|---------|-------------|
| High | High | Excited |
| High | Mid | Happy |
| High | Low | Relaxed |
| Mid | High | Angry |
| Mid | Low | Calm |
| Low | High | Tense |
| Low | Mid | Sad |
| Low | Low | Depressed |

Pada Tabel 3.6, nilai Valence dan Arousal masing-masing dikategorikan ke dalam tiga level (*High*, *Mid*, dan *Low*). Transisi pemetaan nilai dari skala regresi kontinu (1–5) ke dalam ketiga kategori diskret tersebut tidak menggunakan ambang batas statis, melainkan dicapai melalui perhitungan statistik adaptif menggunakan transformasi *Z-Score*. Mula-mula, setiap nilai prediksi ($x$) dikalibrasi terhadap nilai rata-rata ($\mu$) dan standar deviasi ($\sigma$) dari keseluruhan himpunan data sebagaimana dinyatakan pada Persamaan (18) berikut (Wongoutong, 2024):

$$ Z = \frac{x - \mu}{\sigma} $$

Transformasi ini memastikan bahwa penentuan tinggi-rendahnya skor didasarkan pada sebaran nyata populasi anak secara spesifik. Selanjutnya, nilai hasil transformasi ($Z$) didiskritisasi di mana nilai $Z \ge 0.5$ (lebih dari 0.5 standar deviasi di atas rata-rata) ditetapkan sebagai *High*, nilai $Z \le -0.5$ (lebih dari 0.5 standar deviasi di bawah rata-rata) sebagai *Low*, dan sisa rentang di antaranya $(-0.5 < Z < 0.5)$ sebagai *Mid*. Apabila parameter statistik tidak mencukupi untuk penghitungan *Z-Score*, sistem dirancang untuk secara otomatis beralih menggunakan metode pembagian kuartil distribusi pada persentil ke-33 dan ke-66 sebagai cadangan (*fallback*).

Kombinasi dari level kedua sumbu tersebut kemudian disilangkan untuk secara otomatis menghasilkan delapan label emosi deskriptif yang merujuk pada prinsip *Circumplex Model of Affect* (Russell, 1980). Sebagai ilustrasi, irisan kuadran *High Valence – High Arousal* dipetakan ke label **Excited** yang mengindikasikan kondisi emosi sangat positif dengan energi/aktivasi tinggi, sementara *Low Valence – Low Arousal* dipetakan ke label **Depressed** yang menandakan kondisi emosional negatif dengan ketiadaan energi fisik. Pendekatan kuantifikasi statistik dinamis dan pemetaan terstruktur ini memungkinkan pengguna akhir (seperti praktisi pendidikan maupun psikolog perkembangan anak) memperoleh potret emosional yang jauh lebih granular, stabil, dan adaptif terhadap karakteristik dataset unik mana pun ketimbang hanya murni mengandalkan output probabilitas label biner *Happy/Sad* dari klasifikasi utama.

**B. Justifikasi Modifikasi terhadap ITIN Referensi**

Arsitektur yang diimplementasikan merupakan adaptasi dari ITIN referensi (Zhu et al., 2022) dengan sejumlah modifikasi yang disesuaikan terhadap karakteristik domain coretan anak dan tujuan penelitian ini. Ringkasan perbedaan antara ITIN referensi dan implementasi penelitian ini disajikan pada Tabel 3.7.

**Tabel 3.7 Perbandingan Arsitektur ITIN Referensi dan Implementasi**

| Aspek | ITIN Referensi | Implementasi Penelitian | Alasan Modifikasi |
|-------|---------------|------------------------|-------------------|
| **Region Detection** | Faster RCNN (ResNet101, pretrained COCO) | Ink-based Detection (OpenCV) | Faster RCNN kurang cocok untuk goresan abstrak anak; ink-based lebih domain-spesifik |
| **Region Backbone** | ResNet101 via Faster RCNN | ResNet50 standalone (2048-d) | Lebih efisien secara komputasi dengan representasi yang tetap memadai |
| **Cross-Modal Fusion** | Single-stage attention | **Two-stage** QKV attention | Tahap refinement kedua meningkatkan presisi alignment lintas modal |
| **Fused Output** | Satu vektor `C` | Dua vektor: `out_img` dan `out_txt` | Representasi terpisah mempertahankan kontribusi per-modalitas hingga level logits |
| **Final Fusion** | Feature-level: `λ·F1 + (1-λ)·F2` | **Logit-level**: `0.7·A + 0.3·B` | Late fusion lebih fleksibel dan robust terhadap dominansi salah satu modalitas |
| **Valence-Arousal** | ❌ Tidak ada | ✅ VA features dari RoBERTa (64-d) | **Novelty utama** — sinyal afektif kontinu yang tidak tertangkap fitur lain |
| **Sequence Reduction** | Average pooling | **SummaryAttn** (learned pooling) | Attention pooling adaptif mempelajari bobot kepentingan tiap token |
| **Residual Connection** | Tidak digunakan | ✅ Residual pada fusion MLP | Menjaga aliran gradien dan stabilitas training |

Modifikasi terpenting yang sekaligus menjadi **novelty utama** penelitian ini adalah integrasi fitur Valence-Arousal. Dengan menambahkan nilai VA dari RoBERTa regressor ke dalam kedua branch classifier, sistem memperoleh sinyal emosional eksplisit yang melengkapi representasi multimodal secara menyeluruh.

**C. Modul Ekstraksi Fitur Visual**

Ekstraksi fitur visual menggunakan dua jalur yang berjalan paralel sebagaimana diilustrasikan pada Gambar 3.5. Jalur pertama adalah **Global Feature Extractor** berbasis ResNet18 untuk representasi konteks keseluruhan gambar, dan jalur kedua adalah **Region Feature Extractor** yang menggabungkan pendekatan *ink-based detection* dengan backbone ResNet50 untuk representasi lokal per area goresan.

```mermaid
flowchart TB
    subgraph Detection ["Ink-Based Detection"]
        A["Gambar Input\n(JPG/PNG)"] --> BGR["Load BGR\ncv2.imread()"]
        BGR --> GRAY["Grayscale\nConversion"]
        GRAY --> INVERT{"Auto Invert?\nmean > 127"}
        INVERT -->|Ya| INV["Invert Image\n(putihkan bg)"]
        INVERT -->|Tidak| KEEP["Keep Original"]
        INV --> BIN["Binarization\n(Otsu/Adaptive)"]
        KEEP --> BIN
        BIN --> MORPH["Morphology\nClose + Open"]
        MORPH --> CONTOUR["Find Contours\nRERT_EXTERNAL"]
        CONTOUR --> BBOX["Extract BBox\n+ Filter min_area"]
        BBOX --> MERGE["Merge Overlapping\n(IoU ≥ 0.15)"]
        MERGE --> SCORE["Calculate Score\n0.7×ink_ratio +\n0.3×relative_area"]
        SCORE --> TOPK["Keep Top-K\nRegions (K=36)"]
    end

    subgraph Extraction ["Feature Extraction per Region"]
        TOPK --> CROP["Crop Region\nfrom Original"]
        CROP --> RESIZE["Resize 224×224"]
        RESIZE --> NORM["Normalize\nImageNet μ, σ"]
        NORM --> RESNET["ResNet50\n(pretrained)"]
        RESNET --> POOL["Global Avg Pooling"]
        POOL --> FEAT["Feature Vector\n[K, 2048]"]
        FEAT --> NPZ["Simpan .npz\nfeatures, boxes,\nscores, h, w"]
    end

    A --> I["ResNet18\n(224×224)"]
    I --> J["Visual Context\n[B, 512]"]
```

**[Gambar 3.5 Pipeline Ekstraksi Fitur Visual]**

Pada Gambar 3.5, jalur pertama (**Global Feature Extractor**) memproses gambar coretan secara utuh tanpa segmentasi region. Gambar di-resize menjadi 224×224 piksel dan dinormalisasi menggunakan mean dan standar deviasi ImageNet, kemudian diumpankan ke ResNet18 pretrained yang secara langsung menghasilkan representasi visual context berdimensi `[B, 512]`. Fitur global ini merangkum karakteristik keseluruhan gambar — seperti komposisi umum, distribusi goresan, dan proporsi ruang kosong — yang berfungsi sebagai konteks pelengkap pada cabang klasifikasi visual (Branch A).

Pada jalur kedua (**Region Feature Extractor**), gambar coretan dibaca menggunakan `cv2.imread()` dalam format BGR, kemudian dikonversi ke grayscale. Langkah berikutnya adalah **Auto Invert** — sistem secara otomatis memeriksa apakah rata-rata piksel gambar melebihi 127. Jika ya, berarti gambar memiliki latar belakang terang dengan goresan gelap, sehingga gambar diinvert terlebih dahulu agar tinta menjadi piksel terang di atas latar gelap, yang memudahkan proses binarisasi. Setelah binarisasi menggunakan metode Otsu atau Adaptive, dua operasi morfologi diterapkan secara berurutan: **Closing** untuk menutup celah kecil yang mungkin ada di dalam goresan yang terputus-putus, dan **Opening** untuk menghilangkan noise piksel kecil yang terisolasi.

Selanjutnya, kontur luar (*external contours*) diidentifikasi menggunakan `cv2.findContours` dengan flag `RETR_EXTERNAL`. Dari setiap kontur, bounding box diekstraksi dan difilter berdasarkan `min_area` untuk menyingkirkan region yang terlalu kecil. Bounding box yang saling tumpang tindih kemudian digabungkan menggunakan threshold IoU ≥ 0.15. Setiap region yang tersisa diberi skor menggunakan Formula (11) pada Bab 2, dengan substitusi nilai parameter spesifik sebagai berikut:

$$\text{score} = 0.7 \times \text{ink\_ratio} + 0.3 \times \min(1.0,\ \text{relative\_area} \times 5.0)$$

di mana $\alpha = 0.7$ dan $\beta = 5.0$ sesuai notasi umum Formula (11). `ink_ratio` ($R_{ink}$) adalah rasio piksel tinta dalam bounding box (bobot 70%) dan `relative_area` ($R_{area}$) adalah rasio luas box terhadap total gambar (bobot 30%). Region dengan skor tertinggi dipilih sebagai Top-K = 36 region yang akan diekstraksi fiturnya. Setiap region di-crop dari gambar asli, di-resize ke 224×224, dinormalisasi menggunakan mean dan standar deviasi ImageNet, kemudian diproses oleh ResNet50 dan Global Average Pooling untuk menghasilkan vektor fitur `[K, 2048]`. Seluruh hasil disimpan dalam format `.npz` yang memuat lima field: `features [K, 2048]`, `boxes [K, 4]`, `scores [K]`, `image_h`, dan `image_w`.

**Tabel 3.8 Parameter Ink-Based Detection**

| Parameter | Nilai Default | Deskripsi |
|-----------|--------------|-----------|
| `--k` | 36 | Jumlah region per gambar (Top-K) |
| `--backbone` | resnet50 | Backbone: `resnet18` (512-d) atau `resnet50` (2048-d) |
| `--invert` | auto | Mode invert: `auto` (cek mean>127 otomatis) / `yes` / `no` |
| `--binarize` | otsu | Metode binarisasi: `otsu` atau `adaptive` |
| `--dilate` | 7 | Ukuran kernel morfologi |
| `--close_iter` | 2 | Jumlah iterasi operasi *Closing* (menutup celah pada goresan) |
| `--open_iter` | 0 | Jumlah iterasi operasi *Opening* (menghilangkan noise) |
| `--min_area` | 300 | Area minimum bounding box (piksel) |
| `--merge_iou` | 0.15 | Threshold IoU untuk penggabungan bounding box |

Pada Tabel 3.8, parameter `--k` ditetapkan pada nilai 36 yang berarti setiap gambar coretan akan menghasilkan tepat 36 region sebagai masukan model; nilai ini memastikan dimensi tensor bersifat seragam (*fixed-size*) sehingga proses batching pada DataLoader dapat berjalan tanpa padding tambahan. Parameter `--backbone` menggunakan ResNet50 yang menghasilkan vektor fitur berdimensi 2048, namun ResNet18 (512-d) dapat digunakan sebagai alternatif yang lebih ringan. Parameter `--invert` dengan nilai `auto` memungkinkan sistem mendeteksi secara otomatis apakah gambar perlu diinvert berdasarkan rata-rata piksel, sehingga tidak diperlukan konfigurasi manual untuk setiap gambar. Parameter `--binarize` menentukan metode thresholding, di mana `otsu` digunakan sebagai default karena secara adaptif menentukan threshold optimal berdasarkan distribusi histogram piksel. Parameter `--close_iter` sebesar 2 berarti operasi *Closing* dijalankan sebanyak dua iterasi untuk memastikan celah-celah kecil pada goresan yang terputus-putus dapat tertutup sepenuhnya, sedangkan `--open_iter` sebesar 0 berarti operasi *Opening* tidak dijalankan secara default karena noise pada gambar coretan anak umumnya sudah tertangani oleh filter `min_area`. Parameter `--min_area` sebesar 300 piksel menyaring region yang terlalu kecil, sedangkan `--merge_iou` sebesar 0.15 menggabungkan bounding box yang tumpang tindih melebihi threshold tersebut agar tidak terjadi ekstraksi fitur berulang pada area yang sama.


**D. Modul Ekstraksi Fitur Teks**

Encoding teks menggunakan arsitektur **BERT** (Devlin et al., 2019) yang dikombinasikan dengan **BiGRU** (Cho et al., 2014) untuk menghasilkan representasi pada dua level, yaitu level token untuk interaksi detail lintas modal dan level kalimat untuk konteks global. Arsitektur modul teks diilustrasikan pada Gambar 3.6.

```mermaid
flowchart TB
    TXT_IN[/"Teks Deskripsi"/]

    subgraph BranchA ["Cabang 1: BERT + BiGRU"]
        TOK["Tokenizer\n→ input_ids, attention_mask\n[B, T]"]
        TOK --> BERT_B["BERT-base\n(frozen)"]
        BERT_B --> D["last_hidden_state\n[B, T, 768]"]
        D --> DROP["Dropout"]
        DROP --> GRU["BiGRU\n(hidden=1024, bidirectional)"]
        GRU --> AVG["Avg(Forward + Backward)\n[B, T, 1024]"]
        AVG --> E["Text Tokens\n[B, T, 1024]"]
        AVG --> J["Mean Pooling\n→ Text Context\n[B, 1024]"]
    end

    subgraph BranchB ["Cabang 2: VA Regressor"]
        ROBERTA["VA Values\n[B, 2]\n(Valence, Arousal)"]
        ROBERTA --> VA_LIN["Linear + ReLU + Dropout(0.1)\n(2 → 64)"]
        VA_LIN --> VA_FEAT["VA Features\n[B, 64]"]
    end

    TXT_IN --> TOK
    TXT_IN --> ROBERTA
```

**[Gambar 3.6 Arsitektur Modul Ekstraksi Fitur Teks]**

Modul ekstraksi fitur teks terdiri dari dua cabang yang berjalan secara paralel, keduanya menerima **Teks Deskripsi** yang sama sebagai masukan sebagaimana diilustrasikan pada Gambar 3.6.

Cabang pertama merupakan jalur **VA Regressor** yang menerima **VA Values** berdimensi `[B, 2]` berupa nilai *Valence* dan *Arousal* yang telah di-*precompute* sebelumnya menggunakan model VA Regressor berbasis RoBERTa pada Tahap 2. Nilai dua dimensi ini kemudian diproyeksikan melalui rangkaian **Linear Layer**, **ReLU**, dan **Dropout** (p=0.1) untuk mengekspansi dimensinya dari 2 menjadi 64, menghasilkan **VA Features** berdimensi `[B, 64]`. Ekspansi dimensi ini diperlukan agar fitur VA memiliki kapasitas representasi yang proporsional sebelum digabungkan dengan fitur modalitas lain pada Dual-Branch Classifier.

Cabang kedua merupakan jalur **BERT + BiGRU** di mana teks deskripsi terlebih dahulu diubah ke representasi numerik melalui **Tokenizer** yang menghasilkan `input_ids` dan `attention_mask` berdimensi `[B, T]`. Kedua tensor ini diumpankan ke **BERT-base** yang bobotnya dibekukan (*frozen*) selama pelatihan ITIN agar representasi *pretrained* tidak berubah. Output BERT berupa `last_hidden_state` berdimensi `[B, T, 768]` kemudian dilewatkan melalui lapisan **Dropout** sebagai regularisasi sebelum diteruskan ke **BiGRU** bidireksional dengan `hidden_size=1024`. BiGRU menghasilkan dua set hidden states arah maju (*forward*) dan arah mundur (*backward*) yang kemudian dirata-ratakan elemen per elemen menjadi representasi berdimensi `[B, T, 1024]`. Dari representasi ini dihasilkan dua output secara paralel, yaitu **Text Tokens** berdimensi `[B, T, 1024]` yang mempertahankan representasi per token untuk digunakan pada modul GatedFusionNew dalam proses alignment lintas modal, serta **Text Context** berdimensi `[B, 1024]` yang diperoleh melalui *mean pooling* pada dimensi waktu T sebagai representasi global kalimat yang digunakan pada Branch B Dual-Branch Classifier.

**E. Modul Cross-Modal Interaction dan Gated Fusion**

Modul ini merupakan implementasi dari mekanisme *cross-modal interaction* sebagaimana dinyatakan pada tujuan penelitian poin ketiga (Bab 1), yaitu membuktikan efektivitas interaksi lintas modal dalam menyelaraskan pesan emosional antara gambar dan tulisan refleksi anak. Dalam konteks arsitektur ITIN, *cross-modal interaction* merujuk pada proses di mana representasi dari dua modalitas yang berbeda — region visual dan token teks — saling bertukar informasi melalui mekanisme attention sehingga setiap modalitas diperkaya dengan konteks dari modalitas lainnya. Implementasi konkretnya menggunakan modul **GatedFusionNew** yang menggabungkan dua komponen utama: (1) *cross-modal alignment* berbasis QKV attention dua tahap untuk menghitung korespondensi antara setiap region gambar dan setiap kata dalam teks, serta (2) *adaptive cross-modal gating* untuk menyaring pasangan region–kata yang tidak selaras dan memperkuat interaksi yang relevan secara emosional. Alur mekanisme ini diilustrasikan pada Gambar 3.7.

```mermaid
flowchart TB
    subgraph Stage1 ["Stage 1: First Alignment"]
        V1["Image Regions [B, R, D]"] --> Q1["img_query_fc"]
        V1 --> K1["img_key_fc"]
        V2["Text Tokens [B, T, D]"] --> Q2["txt_query_fc"]
        V2 --> K2["txt_key_fc"]

        Q2 --> ATT1["QKV Attention\n(Q=txt, K=img, V=img)"]
        K1 --> ATT1
        V1 --> ATT1
        ATT1 --> WV1["weighted_v1\n(word→region)"]

        Q1 --> ATT2["QKV Attention\n(Q=img, K=txt, V=txt)"]
        K2 --> ATT2
        V2 --> ATT2
        ATT2 --> WV2["weighted_v2\n(region→word)"]
    end

    subgraph Stage2 ["Stage 2: Second Alignment (Refinement)"]
        WV1 --> WQ2["w_txt_query_fc"]
        WV1 --> WK2["w_txt_key_fc"]
        WV2 --> WQ1["w_img_query_fc"]
        WV2 --> WK1["w_img_key_fc"]

        WQ2 --> ATT3["QKV Attention"]
        WK1 --> ATT3
        WV2 --> ATT3
        ATT3 --> FV1["fused_v1"]

        WQ1 --> ATT4["QKV Attention"]
        WK2 --> ATT4
        WV1 --> ATT4
        ATT4 --> FV2["fused_v2"]
    end

    subgraph Stage3 ["Stage 3: Gating (dengan L2 Norm)"]
        FV1 --> L2A["L2 Norm"]
        FV2 --> L2B["L2 Norm"]
        V1 --> L2C["L2 Norm"]
        V2 --> L2D["L2 Norm"]

        L2C --> DOT1["Dot Product"]
        L2B --> DOT1
        DOT1 --> GATE1["σ → gate_v1"]

        L2D --> DOT2["Dot Product"]
        L2A --> DOT2
        DOT2 --> GATE2["σ → gate_v2"]
    end

    subgraph Stage4 ["Stage 4: Fusion + Reduction"]
        V1 --> CAT1["Concat\n[v1, fused_v2, gate_v1]"]
        FV2 --> CAT1
        GATE1 --> CAT1
        CAT1 --> FUSE1["fuse_img MLP\n+ Residual"]
        FUSE1 --> SUM1["SummaryAttn"]
        SUM1 --> OI["out_img [B, D]"]

        V2 --> CAT2["Concat\n[v2, fused_v1, gate_v2]"]
        FV1 --> CAT2
        GATE2 --> CAT2
        CAT2 --> FUSE2["fuse_txt MLP\n+ Residual"]
        FUSE2 --> SUM2["SummaryAttn"]
        SUM2 --> OT["out_txt [B, D]"]
    end
```

**[Gambar 3.7 Mekanisme GatedFusionNew (Two-Stage)]**

Pada Gambar 3.7, GatedFusionNew terdiri dari empat stage yang berurutan. Pada **Stage 1 (First Alignment)**, setiap modalitas memiliki pasangan linear layer terpisah untuk menghasilkan representasi query dan key: `img_query_fc`, `img_key_fc` untuk modalitas visual, dan `txt_query_fc`, `txt_key_fc` untuk modalitas tekstual. Dua operasi QKV Attention bidireksional kemudian dijalankan: yang pertama menggunakan Query dari teks dan Key-Value dari gambar untuk menghasilkan `weighted_v1` (word→region alignment), sedangkan yang kedua menggunakan Query dari gambar dan Key-Value dari teks untuk menghasilkan `weighted_v2` (region→word alignment). Formula attention yang digunakan adalah *scaled dot-product attention*: $\text{Attention}(Q, K, V) = \text{softmax}(QK^T / \sqrt{d_k}) \times V$ (Vaswani et al., 2017).

Pada **Stage 2 (Second Alignment)**, hasil weighted dari Stage 1 menjadi input untuk tahap refinement dengan set linear layer baru (`w_img_query_fc`, `w_img_key_fc`, `w_txt_query_fc`, `w_txt_key_fc`). Dua QKV Attention kembali dijalankan untuk menghasilkan `fused_v1` dan `fused_v2` yang merupakan representasi hasil penyempurnaan alignment tahap pertama.

Pada **Stage 3 (Gating)**, nilai gate dihitung berdasarkan dot product antara representasi yang telah melalui **L2 Normalization**. Keempat tensor — `fused_v1`, `fused_v2`, `V1` (image asli), dan `V2` (text asli) — semuanya di-L2-normalize terlebih dahulu sebelum dot product dilakukan. `gate_v1` dihitung dari dot product antara L2-norm(`V1`) dan L2-norm(`fused_v2`), kemudian dilewatkan fungsi sigmoid; demikian pula `gate_v2` dari dot product antara L2-norm(`V2`) dan L2-norm(`fused_v1`). L2 normalization sebelum dot product memastikan perhitungan skor keselarasan tidak dipengaruhi oleh besaran magnitudo vektor.

Pada **Stage 4 (Fusion + Reduction)**, untuk jalur image, tiga tensor digabungkan: `[v1, fused_v2, gate_v1]` — yaitu fitur image asli, hasil fusi dari sisi teks, dan nilai gate sebagai bobot keselarasan. Hasil concatenation diproses oleh MLP dengan *residual connection* (`fuse_img MLP + Residual`), lalu dirangkum menjadi satu vektor `out_img [B, D]` menggunakan **SummaryAttn** yang secara adaptif mempelajari bobot kepentingan tiap token. Proses serupa berlaku untuk jalur teks menggunakan `[v2, fused_v1, gate_v2]` menghasilkan `out_txt [B, D]`.

**F. Dual-Branch Classifier**

Klasifikasi akhir menggunakan arsitektur dual-branch di mana setiap cabang menerima fitur fusi modalitasnya masing-masing yang diperkaya dengan fitur VA dan konteks modalitas tunggal. Komposisi dimensi input tiap cabang disajikan pada Tabel 3.9.

**Tabel 3.9 Dimensi Input Dual-Branch Classifier**

| Branch | Komponen Input | Dimensi | Total |
|--------|---------------|---------|-------|
| **Image Branch (A)** | Fused Image (`out_img`) | 1024 | **1600** |
| | Visual Context (ResNet18) | 512 | |
| | VA Features | 64 | |
| **Text Branch (B)** | Fused Text (`out_txt`) | 1024 | **2112** |
| | Text Context (mean pool) | 1024 | |
| | VA Features | 64 | |

Penetapan konfigurasi dan dimensi input pada Tabel 3.9 merupakan usulan arsitektural dalam penelitian ini. Meskipun dimensi dasar seperti *Fused Image/Text* (1024) serta *Context* visual (512) dan tekstual (1024) merujuk pada standar keluaran *encoder* arsitektur asalnya (seperti ResNet18 dan BiGRU pada kerangka Zhu dkk., 2022), penggabungannya ke dalam arsitektur klasifikasi *dual-branch* yang terpisah serta injeksi fitur khusus adalah modifikasi orisinal penelitian ini. Pada Image Branch (A), fitur menerima tiga komponen input yang digabungkan melalui operasi *concatenation*. Komponen pertama adalah *Fused Image* (`out_img`) berdimensi 1024, yaitu representasi visual hasil dari proses interaksi lintas modal *two-stage cross-attention* dan *gating*. Komponen kedua adalah *Visual Context* berdimensi 512 dari ResNet18 yang mewakili konteks gambar secara global. Komponen ketiga yang murni diusulkan dalam riset ini adalah *VA Features* berdimensi 64 untuk menyediakan sinyal afektif kontinu dari teks. Ketiga komponen tersebut menghasilkan total dimensi baru sebesar 1600 untuk input lapisan *fully connected* Branch A. Untuk Text Branch (B), struktur input juga dirancang spesifik dengan tiga komponen: *Fused Text* (`out_txt`) berdimensi 1024, *Text Context* berdimensi 1024 dari hasil *mean pooling* BiGRU, serta *VA Features* berdimensi 64 yang sama dengan Branch A. Total dimensi Branch B adalah 2112, lebih besar dari Branch A karena dimensi *text context* (1024) yang lebih besar dari *visual context* (512), mencerminkan kapasitas representasi semantik yang lebih kaya pada modalitas teks. Dimensi agregat akhir (1600 dan 2112) tidak terdapat pada arsitektur ITIN bawaan dan murni dikembangkan untuk mengakomodasi integrasi sinyal Valence-Arousal dengan representasi multimodal.

Output akhir klasifikasi dihitung menggunakan *weighted logit fusion* berdasarkan Persamaan (11), dengan substitusi nilai bobot spesifik sebagai berikut:

$$\text{logits\_final} = 0.7 \times \text{logits}_A + 0.3 \times \text{logits}_B$$

Pada formula di atas, $w_{img} = 0.7$ dan $w_{txt} = 0.3$ sesuai notasi umum Formula (9). Bobot 0.7 pada branch visual mencerminkan prioritas yang lebih besar pada informasi visual, mengingat gambar coretan merupakan modalitas utama ekspresi emosi anak. Bobot ini bersifat dapat dikonfigurasi dan menjadi salah satu variabel dalam ablation study.

### Pelatihan Model

Setelah arsitektur sistem dirancang dan fitur-fitur telah diekstraksi, tahap berikutnya adalah pelatihan model ITIN secara multimodal. Alur pelatihan diilustrasikan pada Gambar 3.8.

```mermaid
flowchart LR
    A["Load Multimodal Dataset\n(.npz + .csv + teks)"] --> B["Initialize ITIN Model"]
    B --> C["Training Loop\n(CrossEntropy Loss)"]
    C --> D["Evaluate Accuracy\n(val set)"]
    D --> E["Save Best Checkpoint"]
    E --> F["Generate Evaluation Artifacts"]
```

**[Gambar 3.8 Alur Pelatihan ITIN Classifier]**

Pada fase ini, fitur region (`.npz`), fitur VA (`.csv`), dan fitur teks diproses secara terpadu melalui DataLoader agar model mempelajari relasi komplementer antar modalitas. Proses ini merupakan inti eksperimen utama dalam penelitian ini.

Pada setiap iterasi pelatihan, data batch diumpankan ke model melalui *forward pass* yang secara berurutan menjalankan ekstraksi fitur, cross-modal fusion, dan klasifikasi dual-branch hingga menghasilkan logits gabungan menggunakan formula weighted logit fusion `0.7 × logits_A + 0.3 × logits_B`. Logits gabungan tersebut kemudian dihitung loss-nya menggunakan **Cross-Entropy Loss** sebagaimana didefinisikan pada Persamaan (12), terhadap label emosi ground truth (0 untuk Happiness, 1 untuk Sadness). Setelah loss dihitung, *backward pass* menghitung gradien terhadap seluruh parameter yang dapat dilatih, kemudian optimizer AdamW memperbarui bobot model berdasarkan gradien tersebut.

Konfigurasi hyperparameter pelatihan ITIN disajikan pada Tabel 3.10.

**Tabel 3.10 Hyperparameter Pelatihan ITIN**

| Parameter | Nilai |
|-----------|-------|
| Learning Rate | 1e-4 |
| Batch Size | 16 |
| Epochs | 29 |
| Weight Decay | 1e-5 |
| Dropout | 0.2 |
| `val_ratio` | 0.15 |
| Loss Function | Cross-Entropy Loss |
| `img_dim` | 2048 |
| `embed_size` | 1024 |
| `hidden_dim` | 1024 |
| Optimizer | AdamW (Loshchilov & Hutter, 2019) |
| Scheduler | StepLR (gamma=0.1, step=10) |
| Seed | 42 |
| `k_regions` | 36 |
| `freeze_bert` | True |
| `use_va` | True |
| `va_proj_dim` | 64 |

Pada Tabel 3.10, *Learning Rate* ditetapkan pada 1e-4 berdasarkan hasil eksperimen yang menunjukkan bahwa nilai ini memberikan keseimbangan optimal antara kecepatan konvergensi dan stabilitas pelatihan pada arsitektur multimodal ITIN. Nilai ini lebih besar dibandingkan pelatihan VA Regressor (1e-5) karena lapisan-lapisan ITIN diinisialisasi secara acak sehingga membutuhkan learning rate yang lebih besar, namun tetap lebih kecil dari nilai umum (1e-3) untuk menghindari divergensi mengingat kompleksitas arsitektur tiga modalitas. *Batch Size* sebesar 16 dipilih dengan pertimbangan kapasitas memori GPU yang tersedia. Jumlah *Epochs* sebesar 29 ditentukan berdasarkan hasil eksperimen di mana model mencapai konvergensi optimal pada rentang epoch tersebut, dengan checkpoint terbaik dipilih berdasarkan akurasi validasi tertinggi selama proses pelatihan. *Weight Decay* sebesar 1e-5 dan *Dropout* sebesar 0.2 diterapkan secara bersamaan sebagai mekanisme regularisasi ganda untuk mencegah overfitting pada data latih KIDO yang berjumlah terbatas, di mana nilai dropout 0.2 dipilih lebih tinggi dari nilai default karena dataset yang kecil memerlukan regularisasi yang lebih agresif. Parameter `val_ratio` sebesar 0.15 berarti 15% dari data latih disisihkan sebagai himpunan validasi untuk memantau performa model selama pelatihan dan memilih checkpoint terbaik. Parameter `img_dim` sebesar 2048 sesuai dengan dimensi output ResNet50 per region sebelum proyeksi, `embed_size` sebesar 1024 menentukan dimensi ruang embedding bersama yang digunakan di seluruh modul fusi, dan `hidden_dim` sebesar 1024 merupakan dimensi hidden state BiGRU yang konsisten dengan `embed_size` agar operasi alignment dapat dilakukan tanpa mismatch dimensi. *Optimizer* AdamW (Loshchilov & Hutter, 2019) dipilih karena penanganan weight decay yang lebih tepat dibandingkan Adam standar. *Scheduler* StepLR dengan `gamma=0.1` dan `step=10` akan menurunkan learning rate sebesar 10 kali lipat setiap 10 epoch sehingga pada epoch ke-10 dan ke-20 model melakukan penyesuaian halus setelah fase konvergensi awal. *Seed* ditetapkan pada nilai 42 untuk memastikan reproducibility seluruh proses pelatihan mulai dari inisialisasi bobot hingga pembagian data validasi. Parameter `k_regions` sebesar 36 menentukan jumlah slot region per gambar yang diekstraksi oleh Ink-Based Region Detection; slot yang tidak terisi oleh region aktual diisi dengan *zero-padding* agar setiap sampel memiliki dimensi masukan visual yang seragam pada setiap *batch*. Parameter `freeze_bert` yang ditetapkan pada nilai *True* membekukan seluruh bobot encoder BERT-base sehingga hanya lapisan BiGRU, proyeksi VA, komponen GatedFusion, dan *classifier* yang diperbarui selama pelatihan; keputusan ini mengurangi jumlah parameter yang dioptimasi secara signifikan dan mencegah *catastrophic forgetting* pada representasi bahasa *pretrained* yang sudah kaya. Parameter `use_va` yang ditetapkan pada nilai *True* mengaktifkan jalur fitur VA dalam model sehingga nilai *Valence* dan *Arousal* dari VA Regressor diintegrasikan ke dalam representasi multimodal ITIN; nilai *False* digunakan pada skenario ablasi untuk mengukur kontribusi komponen tersebut secara independen. Parameter `va_proj_dim` sebesar 64 menentukan dimensi keluaran proyeksi linear dari vektor VA berdimensi 2 ke dalam ruang fitur yang lebih ekspresif melalui lapisan *Linear-ReLU-Dropout* sebelum vektor tersebut digabungkan dengan fitur teks dan visual. Checkpoint dengan akurasi validasi tertinggi disimpan sebagai model terbaik yang akan digunakan pada Tahap 4.

---

## 3.6 Evaluasi dan Deployment

### Pengujian Model

Pengujian dilakukan menggunakan himpunan data uji sebanyak 1.632 sampel yang telah ditetapkan oleh penyedia dataset KIDO dan tidak pernah terlihat selama pelatihan maupun pemilihan *checkpoint*. Himpunan ini berbeda dari himpunan validasi (15% dari data latih yang disisihkan via `val_ratio=0.15`) — validasi digunakan selama pelatihan untuk memantau konvergensi, sedangkan himpunan uji hanya digunakan sekali untuk pelaporan performa final. Evaluasi performa model secara kuantitatif menggunakan rangkaian metrik sebagaimana dirangkum pada Tabel 3.11.

**Tabel 3.11 Metrik Evaluasi**

| Metrik | Target Komponen | Keterangan |
|--------|----------------|------------|
| Akurasi | Classifier ITIN | Proporsi prediksi benar terhadap seluruh sampel |
| Presisi | Classifier ITIN | Ketepatan prediksi kelas positif |
| Recall | Classifier ITIN | Kemampuan mendeteksi seluruh sampel kelas positif |
| F1-Score | Classifier ITIN | Harmonik mean presisi dan recall |
| CCC | VA Regressor | Keselarasan distribusi prediksi VA dengan ground truth |
| MSE | VA Regressor | Rata-rata kuadrat error prediksi VA |
| ECE | Classifier ITIN | Kalibrasi kepercayaan probabilitas keluaran model |

Untuk memvalidasi kontribusi setiap komponen modifikasi secara independen, pengujian dilakukan melalui **ablation study** dengan enam skenario yang disajikan pada Tabel 3.12.

**Tabel 3.12 Skenario Ablation Study**

| Komponen | S1 — Baseline | S2 — +VA | S3 — +2Stage | S4 — +DualBranch | S5 — +Res+SumAttn | S6 — Full Model |
|----------|:---:|:---:|:---:|:---:|:---:|:---:|
| Alignment | Single-stage | Single-stage | **Two-stage QKV** | Single-stage | Single-stage | **Two-stage QKV** |
| Residual connection | Tidak | Tidak | Tidak | Tidak | **Ya** | **Ya** |
| Seq. reduction | Avg pooling | Avg pooling | Avg pooling | Avg pooling | **SummaryAttn** | **SummaryAttn** |
| Fusion | Feature-level (λF) | Feature-level (λF) | Feature-level (λF) | **Dual Branch** | Feature-level (λF) | **Dual Branch** |
| VA features (64-d) | Tidak | **Ya** | Tidak | Tidak | Tidak | **Ya** |
| Region source | Faster R-CNN | Ink-based | Ink-based | Ink-based | Ink-based | Ink-based |
| Optimizer | Adam | Adam | Adam | Adam | Adam | **AdamW** |
| Jumlah region | m=2 | k=36 | k=36 | k=36 | k=36 | k=36 |
| Cross-modal gating | Sigmoid elem-wise | Sigmoid elem-wise | **L2-norm cosine** | Sigmoid elem-wise | Sigmoid elem-wise | **L2-norm cosine** |
| Output fusion | Single C (avg pool) | Single C (avg pool) | **(C_img, C_txt)** avg pool | Single C (avg pool) | Single C **(SummaryAttn)** | **(C_img, C_txt)** SummaryAttn |

Keterangan:
- Fokus Utama Skenario 1 (S1) : Baseline (Zhu dkk., 2022)
- Fokus Utama Skenario 2 (S2) : Valence Arousal
- Fokus Utama Skenario 3 (S3) : Two-stage QKV
- Fokus Utama Skenario 4 (S4) : Dual Branch Classifier
- Fokus Utama Skenario 5 (S5) : Sequence Reduction dan Summary Attention
- Fokus Utama Skenario 6 (S6) : Full Model

Tabel 3.12 menyajikan perbandingan konfigurasi komponen arsitektur untuk setiap skenario ablation. Nilai yang dicetak **tebal** menandai komponen yang berbeda dari Skenario 1 (Baseline). Pada baris *Jumlah region*, notasi **m** mengacu pada jumlah kandidat region yang diekstraksi oleh detektor Faster R-CNN + ResNet101 FPN (*Feature Pyramid Network*) yang digunakan pada Skenario 1, di mana nilai m=2 merupakan jumlah proposal terpilih setelah *non-maximum suppression* sesuai hyperparameter optimal yang dilaporkan oleh Zhu et al. (2022). Notasi **k** mengacu pada jumlah region hasil deteksi berbasis *ink-stroke* OpenCV yang digunakan pada Skenario 2–6, di mana k=36 diperoleh dari analisis morfologi kontur coretan yang mengekstrak hingga 36 region kandidat per gambar. Perbedaan notasi ini mencerminkan perbedaan fundamental kedua metode deteksi: Faster R-CNN menghasilkan m region dari *region proposal network* berbasis *confidence threshold*, sedangkan metode ink-based menghasilkan k region dari analisis struktur goresan secara langsung tanpa melalui jaringan proposal.

Setiap skenario pada Tabel 3.12 dirancang untuk menguji satu komponen tambahan secara independen di atas Skenario 1 (Baseline), kecuali Skenario 6 yang mengaktifkan semua komponen sekaligus. Skenario 1 mereproduksi perilaku ITIN referensi (Zhu et al., 2022) pada domain coretan anak tanpa modifikasi apapun dan dijadikan acuan performa awal yang akan dibandingkan oleh seluruh skenario berikutnya. Skenario 2 menguji hipotesis utama penelitian ini: apakah penambahan sinyal afektif kontinu dari VA Regressor memberikan peningkatan nyata terhadap akurasi klasifikasi dibandingkan baseline. Skenario 3 menguji apakah proses refinement alignment pada tahap kedua memberikan representasi lintas modal yang lebih baik dibandingkan single-stage attention. Skenario 4 menguji apakah strategi late fusion di level logits lebih unggul dibandingkan fusi di level fitur. Skenario 5 menguji dampak residual connection dan learned attention pooling (SummaryAttn) terhadap kualitas akhir model. Skenario 6 (Full Model) adalah sistem lengkap yang diusulkan, di mana perbandingannya terhadap Baseline (Skenario 1) menunjukkan kontribusi total seluruh modifikasi secara gabungan.

Perbandingan antara Skenario 1 (Baseline) dan Skenario 6 (Full Model) digunakan untuk mengukur peningkatan performa keseluruhan, sementara Skenario 2–5 memungkinkan identifikasi komponen mana yang paling berkontribusi terhadap peningkatan tersebut. Untuk memastikan perbandingan yang adil (*fair comparison*), seluruh skenario dilatih dengan parameter utama yang identik, yaitu: jumlah epoch = 29, ukuran batch = 16, *learning rate* = 1×10⁻⁴, *weight decay* = 1×10⁻⁵, dimensi fitur gambar = 2048, *dropout* = 0,2, BERT dibekukan (*freeze*), dan *random seed* = 42.

### Analisis Hasil

Analisis hasil dilakukan secara kuantitatif dan kualitatif. Secara kuantitatif, hasil metrik dari setiap skenario pada Tabel 3.12 dibandingkan untuk menentukan apakah integrasi VA dan modifikasi arsitektur memberikan peningkatan yang signifikan. Secara kualitatif, sistem menghasilkan beberapa visualisasi analitik sebagai berikut:

1. **Confusion Matrix** — Distribusi prediksi vs ground truth per kelas emosi
2. **ROC Curve** — Kurva karakteristik operasi penerima untuk evaluasi diskriminabilitas
3. **Precision-Recall Curve** — Trade-off presisi dan recall pada berbagai threshold
4. **Training Curves** — Grafik loss dan akurasi pada set latih dan validasi per epoch
5. **Calibration Curve** — *Reliability diagram* untuk memverifikasi kalibrasi probabilitas (Guo et al., 2017)
6. **VA Scatter Plot** — Distribusi nilai Valence-Arousal per kelas emosi pada data uji
7. **Error Gallery** — Galeri sampel yang salah diklasifikasi untuk analisis penyebab kesalahan

Hasil analisis secara keseluruhan kemudian disintesis menjadi kesimpulan mengenai efektivitas pendekatan yang diusulkan, yang disajikan pada Bab 4 dan Bab 5.

### Deployment Web API

Sebagai luaran tambahan, sistem dikemas ke dalam antarmuka web berbasis **FastAPI** agar dapat digunakan secara interaktif oleh praktisi pendidikan maupun kesehatan mental anak. Arsitektur deployment diilustrasikan pada Gambar 3.9.

```mermaid
flowchart LR
    subgraph Client ["Client (Browser)"]
        UI["Antarmuka Web\n(HTML/JS)"]
    end
    
    subgraph Server ["FastAPI Server"]
        ROUTER["API Router"]
        PREDICT["Endpoint /predict\n(ITIN Inference)"]
        RENDER["Jinja2 Templates"]
    end
    
    UI -- "HTTP POST\n(Image + Text)" --> ROUTER
    ROUTER --> PREDICT
    PREDICT -- "JSON Response\n(Emosi, VA, Probabilitas)" --> RENDER
    RENDER -- "Rendered View" --> UI
```

**[Gambar 3.9 Arsitektur Sistem Antarmuka Web]**

Kedua model (*ITIN Best Checkpoint* dan *VA Regressor*) dimuat ke memori saat server diinisialisasi menggunakan pendekatan *caching* pra-operasional, sehingga latensi inferensi per request tetap minimal. Sistem menerima unggahan gambar coretan dan teks refleksi melalui protokol *HTTP POST*, lalu mengembalikan prediksi kelas emosi, skor probabilitas, dan nilai Valence-Arousal dalam format JSON yang dirender menjadi tampilan HTML melalui templat Jinja2.

---


## 3.7 Lingkungan Pengembangan

Seluruh tahapan penelitian diimplementasikan menggunakan spesifikasi perangkat keras dan perangkat lunak yang telah ditampilkan pada Tabel 3.13 dan Tabel 3.14 berikut.

**Tabel 3.13 Spesifikasi Perangkat Keras**

| Komponen | Spesifikasi |
|---|---|
| Laptop | ASUS TUF Gaming F15 FX506HC |
| *Processor* | Intel Core i5-11400H @ 2.70GHz (6 Core, 12 Thread) |
| RAM | 16 GB |
| Storage | Intel SSD NVMe 512 GB (SSDPEKNU512GZ) |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |

Pada Tabel 3.13 spesifikasi perangkat keras yang digunakan mencerminkan kelas perangkat tingkat menengah yang umum tersedia sehingga penelitian ini dapat direproduksi tanpa memerlukan infrastruktur komputasi khusus. Prosesor Intel Core i5-11400H dengan 6 core dan 12 thread memberikan kemampuan komputasi paralel yang memadai dalam menangani pipeline praproses data yang melibatkan operasi morfologi OpenCV dan tokenisasi teks secara bersamaan. RAM 16 GB mencukupi untuk memuat batch data multimodal beserta bobot model ITIN dengan 32 juta parameter trainable dan BERT-base dengan 110 juta parameter frozen ke dalam memori secara bersamaan selama pelatihan. GPU NVIDIA GeForce RTX 3050 Laptop dengan kapasitas VRAM 4 GB menjadi komponen utama akselerasi pelatihan meskipun tergolong GPU kelas menengah ke bawah dimana kapasitas ini masih memadai untuk batch size 16 yang ditetapkan dalam penelitian ini karena fitur region telah diekstraksi dan disimpan sebagai file .npz terlebih dahulu sehingga tidak ada bottleneck dari komputasi ResNet50 saat pelatihan berlangsung. Storage berbasis NVMe SSD memastikan kecepatan baca data yang tinggi, meminimalkan waktu tunggu DataLoader saat memuat ribuan file .npz per epoch.

**Tabel 3.14 Spesifikasi Perangkat Lunak**

| Komponen | Spesifikasi |
|---|---|
| Sistem Operasi | Windows 10/11 |
| Bahasa Pemrograman | Python 3.8+ |
| Framework Deep Learning | PyTorch |
| Library NLP | *Hugging Face Transformers* |
| Computer Vision | OpenCV, torchvision |
| Web Framework | FastAPI, Jinja2 |
| IDE | Visual Studio Code |

Seluruh komponen perangkat lunak pada Tabel 3.14 dipilih dari ekosistem *open-source* yang telah menjadi standar penting dalam penelitian *deep learning* modern, sehingga reproduksibilitas eksperimen dan kolaborasi lintas institusi dapat terjamin. PyTorch digunakan sebagai framework inti karena dukungan *dynamic computational graph* yang memudahkan debugging dan eksperimentasi arsitektur, serta integrasi yang mulus dengan ekosistem library lainnya. *Hugging Face Transformers* menyediakan implementasi pretrained BERT-base dan RoBERTa-base yang terstandarisasi dimana dapat menghilangkan kebutuhan untuk melatih model bahasa dari awal dan memastikan bobot yang digunakan konsisten dengan yang dilaporkan pada penelitian-penelitian sebelumnya. OpenCV dan torchvision bekerja bersama untuk menangani seluruh pipeline pemrosesan gambar mulai dari operasi morfologi *ink-based detection* hingga transformasi normalisasi untuk input ResNet. Terakhir, penggunaan FastAPI dan Jinja2 dipilih untuk *deployment* karena kemampuan penanganan request asinkron yang efisien dan penulisan kode yang ringkas.

---

## Daftar Pustaka

Boateng, G., Santhanam, P., Fleisch, E., Lüscher, J., Pauly, T., Scholz, U., Bodenmann, G., & Kowatsch, T. (2022). "Are you okay, honey?": Recognizing emotions among couples managing diabetes in daily life using multimodal real-world smartwatch data. arXiv. https://doi.org/10.48550/arXiv.2208.08909

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. In *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 2, Short Papers (pp. 578–585)*. Association for Computational Linguistics. https://aclanthology.org/E17-2092/

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734). Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1179

Çiftçi, S., Karci, H., Karaca, N., Söylemez, B., & Koçakoğlu, H. (2025). Emotion analysis of children's drawings. *IEEE Access*, 13, 159730–159748. https://doi.org/10.1109/ACCESS.2025.3606359

Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics*, 4171–4186. https://doi.org/10.18653/v1/N19-1423

Guo, C., Pleiss, G., Sun, S., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning*, *70*, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778. https://doi.org/10.1109/CVPR.2016.90

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv. https://doi.org/10.48550/arXiv.1907.11692

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *In 7th International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1711.05101

Mendes, G. A., & Martins, B. (2023). Quantifying valence and arousal in text with multilingual pre-trained transformers. In J. Kamps dkk. (Eds.), *Advances in Information Retrieval (ECIR 2023)* (Lecture Notes in Computer Science, Vol. 13980). Springer. https://doi.org/10.1007/978-3-031-28244-7_6

Sugiyono. (2019). *Metode Penelitian Kuantitatif, Kualitatif, dan R&D* (2nd ed.). Bandung: Alfabeta.

Zhu, T., Li, L., Yang, J., Zhao, S., Liu, H., & Qian, J. (2022). Multimodal Sentiment Analysis With Image-Text Interaction Network. *IEEE Transactions on Multimedia*, 25, 3375–3387. https://doi.org/10.1109/TMM.2022.3160060

---

**[Halaman selanjutnya: BAB 4 - Hasil dan Pembahasan]**
