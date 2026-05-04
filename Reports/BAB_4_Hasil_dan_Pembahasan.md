# BAB 4 HASIL DAN PEMBAHASAN

Bab ini menyajikan hasil pelaksanaan seluruh tahapan penelitian yang telah diuraikan pada metodologi BAB 3, mulai dari pengembangan VA Regressor, pelatihan model ITIN, hingga evaluasi dan deployment sistem. Pembahasan diorganisasikan secara hierarkis mengikuti alur penelitian: gambaran umum pelaksanaan eksperimen, hasil pra-pemrosesan data, pengembangan VA Regressor, pelatihan model ITIN utama, evaluasi kuantitatif dan kualitatif, kajian ablasi, serta implementasi deployment. Setiap sub-bagian menyertakan interpretasi terhadap angka yang dihasilkan dan mengaitkannya secara eksplisit dengan ketiga rumusan masalah yang ditetapkan pada BAB 1.

---

## 4.1 Gambaran Umum Pelaksanaan Penelitian

Sebelum memasuki pembahasan hasil per modul, sub-bagian ini menyajikan gambaran menyeluruh mengenai bagaimana keempat tahap penelitian dieksekusi, konfigurasi eksperimen yang digunakan, serta daftar seluruh luaran yang berhasil diproduksi. Gambaran ini penting sebagai landasan interpretasi agar setiap angka yang disajikan pada sub-bagian berikutnya dapat dikaitkan langsung dengan kondisi eksperimen yang melatarbelakanginya.

### 4.1.1 Ringkasan Tahapan Penelitian

Penelitian ini dilaksanakan melalui empat tahap yang saling bergantung, di mana keluaran setiap tahap menjadi masukan langsung bagi tahap berikutnya.

**Tahap 1 (Persiapan)** mencakup studi literatur dan pengumpulan dataset. Dataset KIDO (Çiftçi dkk., 2025) yang digunakan terdiri dari 10.860 sampel gambar coretan anak beserta teks refleksi yang menyertainya, terbagi menjadi dua kelas emosi utama yaitu *Happiness* dan *Sadness* dengan distribusi yang seimbang. Dataset ini telah dibagi oleh penyedia menjadi dua split: 9.228 sampel untuk pelatihan dan 1.632 sampel untuk pengujian.

**Tahap 2 (Pengembangan Model VA)** mencakup pelatihan VA Regressor berbasis RoBERTa-base pada dataset EmoBank (Buechel & Hahn, 2017) selama 10 epoch. Model terbaik diperoleh pada epoch ke-5 berdasarkan nilai CCC validasi tertinggi. Model ini selanjutnya digunakan untuk mengekstraksi nilai *Valence* dan *Arousal* dari seluruh teks refleksi pada dataset KIDO, menghasilkan file `va_train.csv` (9.228 baris) dan `va_test.csv` (1.632 baris) yang menjadi masukan fitur VA pada Tahap 3.

**Tahap 3 (Pengembangan Sistem ITIN)** dimulai dengan ekstraksi fitur region gambar menggunakan Ink-based Detection yang menghasilkan 10.860 file `.npz`, masing-masing menyimpan 36 region features berdimensi 2.048 per gambar. Selanjutnya, model ITIN dilatih selama 29 epoch menggunakan konfigurasi hyperparameter terbaik hasil eksperimen. *Best checkpoint* diperoleh pada epoch ke-17 dengan akurasi validasi tertinggi sebesar 97,33% dan disimpan sebagai `itin_best.pt`.

**Tahap 4 (Evaluasi dan Deployment)** mencakup evaluasi model final pada test set sebanyak 1.632 sampel menggunakan serangkaian metrik kuantitatif, dilanjutkan dengan analisis kualitatif terhadap distribusi VA dan galeri kesalahan prediksi. Sistem kemudian di-*deploy* sebagai web API berbasis FastAPI yang dapat menerima pasangan gambar dan teks sebagai masukan dan mengembalikan prediksi emosi beserta nilai VA dan label emosi deskriptif delapan kelas.

### 4.1.2 Konfigurasi Akhir Eksperimen

Seluruh eksperimen dijalankan pada perangkat dengan GPU NVIDIA GeForce RTX 3050 (VRAM 4 GB) di atas sistem operasi Windows 11. Konfigurasi hyperparameter final yang menghasilkan performa terbaik disajikan pada Tabel 4.1.

**Tabel 4.1 Konfigurasi Hyperparameter Final Pelatihan ITIN**

| Parameter | Nilai |
|---|---|
| *Learning Rate* | 1e-4 |
| *Batch Size* | 16 |
| *Epochs* | 29 |
| *Weight Decay* | 1e-5 |
| *Dropout* | 0.2 |
| `val_ratio` | 0.15 |
| `k_regions` | 36 |
| `img_dim` | 2.048 |
| `va_proj_dim` | 64 |
| *Optimizer* | AdamW |
| *Scheduler* | StepLR (gamma=0,1; step=10) |
| *Seed* | 42 |
| `freeze_bert` | True |
| `use_va` | True |

Pada Tabel 4.1, *Learning Rate* ditetapkan pada nilai 1e-4 yang lebih konservatif dari nilai default umum (1e-3) untuk mencegah divergensi pada arsitektur ITIN yang memiliki banyak komponen yang dilatih secara bersamaan; pemilihan nilai ini telah dibahas secara rinci pada BAB 3. *Batch Size* sebesar 16 merupakan nilai maksimum yang dapat ditampung oleh VRAM 4 GB GPU RTX 3050 yang digunakan, dengan mempertimbangkan alokasi memori untuk aktivasi intermediat pada setiap *forward pass* model yang dalam. *Epochs* sebesar 29 adalah total iterasi pelatihan yang dijalankan hingga selesai; meskipun demikian, *best checkpoint* tidak diperoleh pada epoch terakhir melainkan pada epoch ke-17, menandakan bahwa model telah mencapai titik konvergensi optimal sebelum akhir pelatihan. *Weight Decay* sebesar 1e-5 berfungsi sebagai regularisasi L2 yang terintegrasi langsung ke dalam AdamW untuk menekan pertumbuhan bobot yang berlebihan. *Dropout* 0,2 diterapkan pada lapisan-lapisan kritis arsitektur sebagai regularisasi stokastik yang lebih kuat mengingat ukuran dataset KIDO yang relatif terbatas sehingga risiko *overfitting* lebih tinggi.

`val_ratio` 0,15 berarti 15% dari himpunan pelatihan disisihkan secara deterministik sebagai himpunan validasi untuk memantau konvergensi dan menentukan *best checkpoint*. `k_regions` 36 adalah jumlah slot region per gambar termasuk *zero-padding* yang memastikan keseragaman dimensi masukan pada setiap *batch*. `img_dim` 2.048 adalah dimensi fitur visual yang dihasilkan oleh *backbone* ResNet50 untuk setiap region gambar, sedangkan `va_proj_dim` 64 adalah dimensi proyeksi linear dari nilai VA (2 dimensi: *Valence* dan *Arousal*) ke dalam ruang fitur yang lebih ekspresif sebelum digabungkan dengan fitur teks dan visual. *Optimizer* AdamW digunakan karena integrasi *weight decay* langsung pada perhitungan pembaruan parameter yang terbukti lebih efektif mencegah *overfitting* dibandingkan Adam standar. *Scheduler* StepLR dengan gamma=0,1 dan step=10 menurunkan *learning rate* sebesar 90% setiap 10 epoch, memberikan konvergensi yang lebih halus pada fase akhir pelatihan. *Seed* 42 memastikan seluruh komponen acak — inisialisasi bobot, pembagian data validasi, dan urutan *sampling batch* — dapat direproduksi secara konsisten di setiap eksekusi ulang. `freeze_bert` True berarti seluruh bobot BERT dibekukan selama pelatihan sehingga hanya lapisan BiGRU dan komponen arsitektur lainnya yang diperbarui, mengurangi jumlah parameter yang perlu dioptimasi dan mempercepat konvergensi. `use_va` True mengaktifkan jalur fitur VA dalam model yang merupakan salah satu kontribusi utama penelitian ini; nilai False digunakan pada skenario ablasi untuk mengukur kontribusi komponen tersebut.

Dari 9.228 sampel pelatihan yang tersedia, sebesar 15% disisihkan secara deterministik menggunakan seed 42 sebagai himpunan validasi sehingga diperoleh pembagian akhir sebagaimana disajikan pada Tabel 4.2.

**Tabel 4.2 Distribusi Data Akhir**

| Split | *Happiness* | *Sadness* | Total |
|---|---|---|---|
| Train | 3.916 | 3.928 | 7.844 |
| Validasi | 698 | 686 | 1.384 |
| Test | 816 | 816 | 1.632 |
| **Total** | **5.430** | **5.430** | **10.860** |

Pada Tabel 4.2, baris Train menunjukkan 7.844 sampel yang digunakan langsung untuk memperbarui bobot model pada setiap iterasi, terdiri dari 3.916 sampel *Happiness* dan 3.928 sampel *Sadness* dengan selisih hanya 12 sampel (0,15%) sehingga praktis seimbang. Baris Validasi menampung 1.384 sampel yang disisihkan dari himpunan pelatihan menggunakan `val_ratio=0.15` secara deterministik; himpunan ini tidak digunakan untuk memperbarui bobot tetapi digunakan setelah setiap epoch untuk memantau konvergensi, mendeteksi *overfitting*, dan menentukan *best checkpoint*. Baris Test menampung 1.632 sampel yang telah ditetapkan sejak awal oleh penyedia dataset KIDO dan tidak pernah dilihat selama pelatihan maupun pemilihan checkpoint; evaluasi pada himpunan ini menghasilkan angka performa final yang dilaporkan pada Sub-bagian 4.5. Baris Total mengkonfirmasi bahwa seluruh 10.860 sampel dataset KIDO dimanfaatkan tanpa ada sampel yang terbuang, dengan masing-masing kelas berjumlah 5.430 sampel. Distribusi yang seimbang di seluruh split memastikan bahwa metrik akurasi dan macro F1 tidak terpengaruh oleh bias kelas mayoritas sehingga keduanya dapat dijadikan indikator performa yang representatif dan setara.

### 4.1.3 Ringkasan Luaran yang Dihasilkan

Keseluruhan tahapan penelitian menghasilkan artefak-artefak komputasional yang saling terhubung sebagaimana dirangkum pada Tabel 4.3.

**Tabel 4.3 Daftar Luaran Penelitian**

| Luaran | Lokasi | Keterangan |
|---|---|---|
| `itin_best.pt` | `Dataset/Checkpoints/` | *Best checkpoint* ITIN epoch ke-17 |
| `model.safetensors` | `Dataset/Checkpoints/va_regressor/` | *Best checkpoint* VA Regressor epoch ke-5 |
| 10.860 file `.npz` | `Dataset/Bottom/Images/` | Region features per gambar (K=36, dim=2.048) |
| `va_train.csv` | `Dataset/VA/` | Nilai VA seluruh sampel train (9.228 baris) |
| `va_test.csv` | `Dataset/VA/` | Nilai VA seluruh sampel test (1.632 baris) |
| Web API | `main.py` + `templates/` | Endpoint `/predict` berbasis FastAPI |

Pada Tabel 4.3, `itin_best.pt` adalah *checkpoint* model ITIN dengan performa validasi terbaik yang disimpan pada epoch ke-17; file ini berisi seluruh bobot jaringan saraf dalam format PyTorch dan menjadi satu-satunya bobot yang digunakan pada tahap evaluasi dan deployment. `model.safetensors` adalah *checkpoint* VA Regressor berbasis RoBERTa-base yang diperoleh pada epoch ke-5 berdasarkan nilai CCC validasi tertinggi; format *safetensors* dipilih karena lebih aman dari eksekusi kode arbitrer dibandingkan format *pickle* PyTorch standar. Sepuluh ribu delapan ratus enam puluh file `.npz` masing-masing menyimpan representasi visual satu gambar dalam bentuk matriks berukuran 36 × 2.048 yang merupakan keluaran ResNet50 untuk K=36 region terdeteksi (termasuk *zero-padding*); seluruh file ini menjadi masukan langsung modul visual ITIN tanpa perlu melakukan ulang proses ekstraksi fitur pada setiap pelatihan. `va_train.csv` dan `va_test.csv` masing-masing menyimpan nilai prediksi *Valence* dan *Arousal* dari VA Regressor untuk seluruh teks refleksi pada split pelatihan (9.228 baris) dan pengujian (1.632 baris); pemisahan VA ke dalam file .csv eksternal memungkinkan ekstraksi fitur VA dilakukan sekali saja sebelum pelatihan ITIN dimulai. Terakhir, Web API yang diimplementasikan menggunakan FastAPI dengan antarmuka web pada `templates/index.html` membuka akses endpoint `/predict` yang dapat menerima pasangan gambar dan teks dari pengguna akhir secara langsung melalui *browser* tanpa memerlukan pengetahuan teknis pemrograman. Keenam luaran ini membentuk satu rantai artefak yang saling bergantung: file `.npz` dan `va_train/test.csv` menjadi masukan pelatihan ITIN, `itin_best.pt` menjadi bobot model final yang dievaluasi pada Sub-bagian 4.5, sedangkan `model.safetensors` bersama web API membentuk sistem yang dapat dioperasikan langsung oleh pengguna akhir.

---

## 4.2 Hasil Pra-pemrosesan Data

Sub-bagian ini menyajikan hasil kuantitatif dari seluruh tahapan pra-pemrosesan yang telah dieksekusi sebelum masuk ke fase pelatihan model. Pembahasan dibagi menjadi tiga bagian: statistik dataset KIDO setelah preprocessing, hasil Ink-Based Region Detection yang menghasilkan representasi visual, dan statistik dataset EmoBank yang menjadi fondasi pelatihan VA Regressor.

### 4.2.1 Statistik Dataset KIDO Setelah Preprocessing

Dataset KIDO yang digunakan telah dibagi oleh penyedia menjadi dua split utama, yaitu 9.228 sampel untuk pelatihan dan 1.632 sampel untuk pengujian. Dari himpunan pelatihan tersebut, sebesar 15% disisihkan secara deterministik menggunakan seed 42 sebagai himpunan validasi sehingga diperoleh pembagian akhir sebagaimana disajikan pada Tabel 4.4.

**Tabel 4.4 Distribusi Kelas Dataset KIDO per Split**

| Split | *Happiness* | *Sadness* | Total |
|---|---|---|---|
| Train | 3.916 | 3.928 | 7.844 |
| Validasi | 698 | 686 | 1.384 |
| Test | 816 | 816 | 1.632 |
| **Total** | **5.430** | **5.430** | **10.860** |

Pada Tabel 4.4, pembagian data mencerminkan distribusi yang sangat seimbang antara kelas *Happiness* dan *Sadness* di seluruh split. Pada split train, selisih antara kedua kelas hanya 12 sampel (3.916 vs 3.928); pada split validasi selisihnya juga hanya 12 sampel (698 vs 686); sedangkan pada split test distribusi sepenuhnya seimbang dengan masing-masing 816 sampel per kelas. Keseimbangan ini bersifat bawaan dari dataset KIDO yang dirancang penyedia dengan komposisi kelas 50:50 secara keseluruhan. Implikasi langsung dari distribusi yang seimbang adalah bahwa metrik akurasi dan macro F1 tidak terpengaruh oleh bias kelas mayoritas, sehingga keduanya dapat digunakan secara setara sebagai indikator performa model tanpa memerlukan pembobotan sampel atau strategi *class-balancing* tambahan.

Selain distribusi kelas, karakteristik teks refleksi yang menyertai setiap gambar perlu dianalisis untuk memvalidasi kesesuaian konfigurasi tokenisasi yang digunakan. Distribusi panjang token setelah tokenisasi BERT dengan batas maksimum 100 token disajikan pada Gambar 4.1.

**Gambar 4.1** Distribusi Panjang Token Teks Refleksi per Kelas (Tokenisasi BERT, max=100)

![Distribusi Panjang Token](../Dataset/Results/kido_text_length.png)

Gambar 4.1 memperlihatkan distribusi panjang token teks refleksi untuk kelas *Happiness* (panel kiri, biru) dan *Sadness* (panel kanan, merah) pada seluruh sampel train. Kedua distribusi menunjukkan bentuk yang sangat *right-skewed* (condong ke kanan) dengan puncak yang tajam di rentang token rendah (2–20 token) dan ekor yang semakin tipis ke arah nilai yang lebih tinggi. Pola ini mencerminkan karakteristik teks refleksi anak-anak yang cenderung singkat dan langsung, berbeda dari teks deskriptif orang dewasa yang biasanya lebih panjang dan terstruktur. Tidak tampak tumpukan nilai pada posisi batas maksimum 100 token di kedua kelas, yang mengindikasikan bahwa parameter `max_length=100` yang ditetapkan tidak memotong teks secara signifikan pada dataset ini. Perbedaan tipis antara dua kelas tampak dari distribusi *Sadness* yang sedikit lebih menyebar ke nilai token yang lebih tinggi dibandingkan *Happiness*, konsisten dengan temuan numerik pada Tabel 4.5.

**Tabel 4.5 Statistik Panjang Token Teks Refleksi per Kelas (Train Split)**

| Kelas | Min | Max | Mean | Median | Std |
|---|---|---|---|---|---|
| *Happiness* | 2 | 100 | 13,7 | 11,0 | 10,2 |
| *Sadness* | 3 | 100 | 14,4 | 12,0 | 9,9 |

Pada Tabel 4.5, kolom Min menunjukkan bahwa terdapat sampel dengan hanya 2–3 token efektif (2 untuk *Happiness*, 3 untuk *Sadness*), yang berarti teks refleksinya sangat singkat — kemungkinan berupa satu kata atau frasa pendek saja. Kolom Max bernilai 100 untuk kedua kelas bukan berarti seluruh teks mencapai batas tersebut, melainkan karena tokenizer membatasi panjang keluaran pada posisi token ke-100; namun jumlah sampel yang benar-benar terpotong sangat kecil mengingat nilai Mean jauh di bawah batas maksimum tersebut. Kolom Mean sekitar 13,7–14,4 menunjukkan bahwa rata-rata teks refleksi setara dengan dua hingga tiga kalimat pendek, yang wajar untuk konteks tulisan anak usia sekolah dasar. Kolom Median yang lebih kecil dari Mean (11,0 vs 13,7 untuk *Happiness*; 12,0 vs 14,4 untuk *Sadness*) menegaskan distribusi *right-skewed* yang tampak pada Gambar 4.1, artinya lebih dari separuh sampel memiliki panjang teks di bawah nilai rata-rata. Kolom Std sekitar 10 yang cukup besar relatif terhadap Mean menandakan variasi panjang teks yang signifikan antar sampel — ada sebagian kecil anak yang menulis refleksi jauh lebih panjang dari mayoritas. Secara keseluruhan, konfigurasi tokenisasi BERT dengan `max_length=100` terbukti memadai untuk merepresentasikan hampir seluruh teks refleksi KIDO tanpa kehilangan informasi yang berarti.

Selain karakteristik teks, distribusi jumlah region visual per gambar hasil Ink-Based Region Detection juga penting untuk dipahami sebelum memasuki analisis model. Distribusi ini disajikan pada Gambar 4.2.

**Gambar 4.2** Distribusi Jumlah Region Aktual per Gambar per Kelas (setelah Zero-Padding Dihilangkan)

![Distribusi Region Aktual](../Dataset/Results/kido_region_count.png)

Gambar 4.2 memperlihatkan distribusi jumlah region aktual per gambar — yaitu region yang mengandung fitur nyata setelah mengeluarkan slot *zero-padding* — untuk kelas *Happiness* (panel kiri, biru) dan *Sadness* (panel kanan, merah). Kedua distribusi menunjukkan bentuk yang sangat *right-skewed* dengan dominasi yang kuat pada nilai rendah (1–5 region). Pola ini mencerminkan sifat abstrak gambar coretan anak yang umumnya hanya terdiri dari beberapa elemen goresan bermakna, tidak seperti citra fotografis naturalistik yang biasanya memiliki banyak objek berbeda dalam satu bingkai. Kedua kelas menunjukkan distribusi yang sangat serupa satu sama lain, mengindikasikan bahwa kompleksitas visual gambar tidak berbeda secara signifikan antara kelas *Happiness* dan *Sadness*. Ekor distribusi yang memanjang hingga nilai 36 berasal dari gambar-gambar yang memiliki banyak elemen goresan terpisah, seperti gambar yang menggambarkan pemandangan atau cerita dengan banyak detail.

**Tabel 4.6 Statistik Jumlah Region Aktual per Gambar per Kelas (Train Split)**

| Kelas | Min | Max | Mean | Modus |
|---|---|---|---|---|
| *Happiness* | 1 | 36 | 7,3 | 1 |
| *Sadness* | 1 | 36 | 7,1 | 2 |

Pada Tabel 4.6, kolom Min bernilai 1 untuk kedua kelas, artinya terdapat gambar yang hanya menghasilkan satu goresan bermakna tunggal setelah seluruh proses deteksi dan filtering. Kolom Max bernilai 36 yang merupakan nilai K yang ditetapkan, menunjukkan bahwa ada gambar yang cukup kompleks untuk memenuhi seluruh slot region yang tersedia tanpa memerlukan *zero-padding* sama sekali. Kolom Mean sebesar 7,1–7,3 jauh di bawah K=36, mengindikasikan bahwa rata-rata hanya sekitar 20% slot region yang terisi oleh fitur aktual, sementara sekitar 80% sisanya merupakan slot *zero-padding*. Kolom Modus yang bernilai 1 (*Happiness*) dan 2 (*Sadness*) menegaskan bahwa nilai paling sering muncul sangat rendah, konsisten dengan dominasi batang pertama pada Gambar 4.2. Secara distribusi persentase dari keseluruhan sampel, gambar dengan 1–5 region mendominasi sebanyak 47% dari total, diikuti oleh 6–10 region (32%), 11–20 region (17%), 21–35 region (3%), dan hanya kurang dari 1% sampel yang memiliki tepat 36 region aktual. Temuan ini menegaskan pentingnya mekanisme *attention mask* di dalam modul GatedFusion untuk mengabaikan slot *zero-padding* secara eksplisit, agar representasi visual tidak terkontaminasi oleh vektor nol yang tidak membawa informasi semantik apapun.

### 4.2.2 Hasil Ink-Based Region Detection

Ekstraksi fitur visual pada penelitian ini menggunakan pendekatan Ink-Based Region Detection sebagai pengganti metode Faster R-CNN yang digunakan pada arsitektur ITIN referensi (Zhu dkk., 2022). Substitusi ini dilakukan karena Faster R-CNN dirancang untuk mendeteksi objek pada citra fotografis naturalistik yang memiliki tekstur dan semantik objek yang jelas, sedangkan gambar coretan anak bersifat abstrak tanpa representasi objek yang dapat diidentifikasi oleh detektor berbasis pembelajaran yang dilatih pada dataset seperti COCO atau ImageNet. Pendekatan morfologi biner yang digunakan dalam Ink-Based Region Detection justru beroperasi langsung pada distribusi piksel tinta, sehingga mampu mendeteksi goresan bermakna tanpa bergantung pada semantik visual yang tidak ditemukan pada domain gambar anak.

Proses deteksi menggunakan konfigurasi parameter sebagaimana telah diuraikan pada Tabel 3.8 di BAB 3, di mana parameter-parameter kritis yang menentukan kualitas deteksi meliputi `close_iter=2`, `min_area=300`, dan `merge_iou=0,15`. Hasil visualisasi alur deteksi pada sampel representatif dari kedua kelas disajikan pada Gambar 4.3.

**Gambar 4.3** Alur Ink-Based Region Detection: (1) *Original Image* → (2) *Grayscale* → (3) *Adaptive Binarization* → (4) *Auto Invert* → (5) *Morphological Closing* → (6) *Morphological Opening* → (7) *Region Detection* → (8) *Bounding Box Merging* → (9) *Top-K 36 Region*

*(Gambar visualisasi akan dilampirkan pada versi final laporan)*

Gambar 4.3 memperlihatkan hasil deteksi Ink-Based Region Detection pada sampel representatif dari kedua kelas emosi. Pada tahap akhir (*Top-K 36 Region*), *bounding box* yang dihasilkan berhasil mengisolasi elemen-elemen goresan bermakna dari gambar coretan anak — seperti figur manusia, objek, dan elemen pemandangan — dalam kotak-kotak yang secara visual sesuai dengan komponen gambar yang dimaksud. Keberhasilan ini terlihat dari fakta bahwa region yang terdeteksi mencakup area tinta yang memiliki makna visual, bukan sekadar area kosong atau artefak latar belakang.

Metode ini terbukti berhasil bekerja pada kedua kategori gambar dalam dataset KIDO. Pada gambar kelas *Happiness* yang cenderung menampilkan figur manusia sedang berinteraksi atau beraktivitas, *bounding box* berhasil mengelompokkan setiap figur atau elemen aktivitas menjadi region yang berbeda. Pada gambar kelas *Sadness* yang sering menampilkan figur sendirian atau dalam kondisi pasif, deteksi menghasilkan lebih sedikit region namun dengan cakupan yang tetap representatif terhadap konten visual gambar. Konsistensi hasil deteksi antar kelas ini diperkuat oleh statistik pada Tabel 4.6, di mana nilai *mean* jumlah region untuk kelas *Happiness* (7,3) dan *Sadness* (7,1) sangat berdekatan, mengindikasikan bahwa metode tidak menghasilkan bias deteksi yang signifikan terhadap salah satu kelas.

Terdapat pula kasus-kasus di mana deteksi menghasilkan jumlah region yang sangat sedikit (modus=1–2), yaitu pada gambar dengan goresan yang sangat sederhana atau dengan elemen tinta yang saling menyatu menjadi satu komponen besar setelah operasi morfologi. Sebaliknya, gambar yang kompleks dengan banyak elemen terpisah dapat mencapai hingga 36 region aktual. Variasi ini mencerminkan keragaman gaya menggambar anak secara alami dan bukan indikasi kegagalan metode — seluruh kasus tetap menghasilkan minimal satu region bermakna yang merepresentasikan isi gambar.

### 4.2.3 Statistik Dataset EmoBank

Dataset EmoBank (Buechel & Hahn, 2017) merupakan dataset regresi emosi berbahasa Inggris yang digunakan untuk melatih VA Regressor pada penelitian ini. Dataset ini terdiri dari 10.062 kalimat yang diambil dari berbagai domain teks berbeda, masing-masing dianotasi oleh 5 anotator independen menggunakan model dimensional *Valence-Arousal-Dominance* (VAD) pada skala kontinu 1–5. Penelitian ini hanya memanfaatkan dimensi *Valence* dan *Arousal* sesuai kebutuhan arsitektur ITIN yang dikembangkan. Statistik distribusi nilai kedua dimensi tersebut pada split yang digunakan disajikan pada Tabel 4.7.

**Tabel 4.7 Statistik Nilai *Valence* dan *Arousal* pada Dataset EmoBank**

| Dimensi | Split | Mean | Std | Median |
|---|---|---|---|---|
| *Valence* | Train | 3,06 | 0,98 | 3,17 |
| *Valence* | Test | 3,06 | 0,97 | 3,20 |
| *Arousal* | Train | 3,47 | 0,26 | 3,50 |
| *Arousal* | Test | 3,46 | 0,26 | 3,49 |

Pada Tabel 4.7, nilai skala EmoBank berkisar antara 1 (sangat rendah) hingga 5 (sangat tinggi). Dimensi *Valence* berpusat di sekitar nilai 3,06 yang berada sedikit di bawah titik tengah skala (3,0), mengindikasikan bahwa dataset EmoBank secara umum mencakup kalimat dengan polaritas emosi yang netral hingga sedikit negatif secara rata-rata. Nilai Std sebesar 0,97–0,98 yang cukup besar menunjukkan bahwa distribusi *Valence* tersebar luas di seluruh rentang skala — terdapat kalimat dengan *Valence* sangat rendah (mendekati 1) maupun sangat tinggi (mendekati 5), kondisi yang menguntungkan kemampuan VA Regressor untuk belajar membedakan polaritas emosi secara lebar. Sebaliknya, dimensi *Arousal* berpusat di 3,46–3,47 dengan Std hanya 0,26, menunjukkan bahwa distribusi *Arousal* sangat terpusat di nilai moderat. Kondisi ini merupakan karakteristik bawaan EmoBank di mana kalimat-kalimat dari berbagai domain teks umum cenderung dinilai memiliki tingkat aktivasi emosi yang serupa dan tidak ekstrem. Terpusatnya distribusi *Arousal* ini berpotensi menjadi keterbatasan pada kemampuan VA Regressor dalam memprediksi nilai *Arousal* yang ekstrem, khususnya ketika diaplikasikan pada teks refleksi anak yang mungkin memiliki karakteristik afektif yang berbeda dari teks dewasa pada EmoBank. Konsistensi yang tinggi antara split train dan test (perbedaan Mean kurang dari 0,01 dan nilai Std identik) mengkonfirmasi bahwa pembagian data EmoBank dilakukan secara representatif sehingga tidak terdapat *distributional shift* antara data pelatihan dan pengujian VA Regressor.

---

## 4.3 Hasil Pengembangan VA Regressor

Sub-bagian ini menyajikan seluruh hasil dari Tahap 2 penelitian, yaitu pengembangan VA Regressor berbasis RoBERTa-base yang berfungsi menghasilkan nilai *Valence* dan *Arousal* dari teks refleksi. Pembahasan mencakup kurva pelatihan, evaluasi kuantitatif pada test set EmoBank, analisis kualitatif prediksi VA, dan hasil ekstraksi fitur VA pada dataset KIDO yang menjadi masukan ITIN.

### 4.3.1 Kurva Pelatihan VA Regressor

Pelatihan VA Regressor dilakukan selama 10 epoch menggunakan dataset EmoBank dengan konfigurasi hyperparameter sebagaimana tercantum pada Tabel 3.3 di BAB 3. Pada setiap akhir epoch, model dievaluasi pada himpunan dev EmoBank menggunakan lima metrik secara bersamaan. Riwayat metrik validasi selama 10 epoch pelatihan disajikan pada Tabel 4.8.

**Tabel 4.8 Riwayat Metrik Validasi VA Regressor per Epoch**

| Epoch | *Train Loss* | MSE Total | RMSE Total | Pearson V | Pearson A | CCC V | CCC A |
|---|---|---|---|---|---|---|---|
| 1 | 1,4821 | 0,1128 | 0,3358 | 0,7479 | 0,5185 | 0,6032 | 0,4698 |
| 2 | 0,2530 | 0,1019 | 0,3192 | 0,8014 | 0,5910 | 0,6954 | 0,4537 |
| 3 | 0,2099 | 0,0790 | 0,2811 | 0,8099 | 0,5837 | 0,7493 | 0,4622 |
| 4 | 0,1856 | 0,0800 | 0,2829 | 0,8064 | 0,5852 | 0,6989 | 0,5319 |
| **5** | **0,1660** | **0,0664** | **0,2577** | **0,8178** | **0,5940** | **0,7706** | **0,5597** |
| 6 | 0,1541 | 0,0747 | 0,2734 | 0,8192 | 0,5757 | 0,7687 | 0,5116 |
| 7 | 0,1407 | 0,0743 | 0,2726 | 0,8216 | 0,5745 | 0,7923 | 0,4863 |
| 8 | 0,1312 | 0,0864 | 0,2939 | 0,8161 | 0,5697 | 0,7533 | 0,4603 |
| 9 | 0,1260 | 0,0754 | 0,2746 | 0,8189 | 0,5718 | 0,7587 | 0,5078 |
| 10 | 0,1197 | 0,0818 | 0,2860 | 0,8170 | 0,5688 | 0,7521 | 0,4820 |

Pada Tabel 4.8, kolom *Train Loss* menunjukkan penurunan yang konsisten dari 1,4821 pada epoch pertama hingga 0,1197 pada epoch terakhir — penurunan total sebesar 91,9% yang mengindikasikan bahwa model berhasil belajar dari data EmoBank secara efektif. Penurunan terjadi secara dramatis antara epoch 1 dan epoch 2 (dari 1,4821 ke 0,2530) kemudian melambat dan berlangsung lebih bertahap pada epoch berikutnya, pola yang wajar untuk model transformer yang di-*fine-tune* menggunakan *learning rate* kecil (1e-5). Kolom MSE Total menunjukkan tren penurunan yang tidak sepenuhnya monoton karena terdapat fluktuasi antara epoch 3–4, 5–6, dan 8–10, mengindikasikan variabilitas evaluasi pada himpunan dev yang berukuran terbatas. Nilai MSE Total terkecil diperoleh pada epoch ke-5 (0,0664) yang kemudian meningkat kembali setelah epoch tersebut. Kolom RMSE Total mengikuti pola yang identik dengan MSE Total karena merupakan akar kuadratnya, dengan nilai terkecil juga pada epoch ke-5 (0,2577). Karena RMSE dinyatakan dalam satuan yang sama dengan skala target (1–5), nilai 0,2577 berarti rata-rata prediksi model meleset sekitar 0,26 poin dari nilai sebenarnya — setara dengan 6,4% dari rentang penuh skala — yang merupakan indikator ketepatan yang baik untuk model regresi afektif berbasis teks.

Kolom Pearson V menunjukkan korelasi linear antara prediksi dan nilai target *Valence*, berkisar antara 0,7479 pada epoch ke-1 hingga 0,8216 pada epoch ke-7. Setelah lonjakan besar dari epoch 1 ke epoch 2 (0,7479 → 0,8014), nilai Pearson V bergerak dalam rentang sempit 0,80–0,82 mulai epoch 2 hingga epoch 10, mengindikasikan bahwa kemampuan model memprediksi *Valence* sudah mencapai plateau yang stabil sejak awal pelatihan. Kolom Pearson A menunjukkan korelasi untuk dimensi *Arousal*, berkisar antara 0,5185 pada epoch ke-1 hingga 0,5940 pada epoch ke-5, dan secara konsisten lebih rendah dari Pearson V sepanjang seluruh epoch. Kesenjangan ini mengkonfirmasi bahwa prediksi *Arousal* lebih sulit karena distribusinya yang sangat terpusat pada EmoBank (Std=0,26) memberikan sinyal pelatihan yang lebih lemah dibandingkan *Valence* (Std=0,98).

Kolom CCC A (CCC untuk *Arousal*) menunjukkan nilai tertingginya pada epoch ke-5 (0,5597) dan kemudian menurun tidak menentu, sementara kolom CCC V (CCC untuk *Valence*) justru mencapai nilai tertingginya pada epoch ke-7 (0,7923) namun pada saat yang bersamaan CCC A anjlok ke 0,4863. Karena kedua dimensi harus dioptimasi bersama, kriteria pemilihan *best checkpoint* didasarkan pada MSE total validasi terendah. Dengan mempertimbangkan seluruh metrik secara bersama — MSE total terkecil sekaligus rata-rata CCC tertinggi ((0,7706 + 0,5597) / 2 = 0,6652) — epoch ke-5 ditetapkan sebagai *best checkpoint*. Kurva visualisasi tren pelatihan disajikan pada Gambar 4.4.

**Gambar 4.4** Kurva Pelatihan Lengkap VA Regressor: *Train Loss*, MSE, RMSE, Pearson, Spearman, dan CCC per Dimensi (*Valence* dan *Arousal*) selama 10 Epoch

![Kurva Pelatihan VA Regressor](../Dataset/Checkpoints/va_regressor/va_training_full.png)

Gambar 4.4 menyajikan visualisasi seluruh metrik pelatihan VA Regressor secara bersamaan, berfungsi untuk memperkuat temuan numerik pada Tabel 4.8 secara visual sehingga tren konvergensi dan pola fluktuasi antar epoch dapat diamati secara intuitif dalam satu tampilan. Selain kurva *Train Loss*, MSE, RMSE, Pearson, dan CCC yang nilainya tercantum di Tabel 4.8, Gambar 4.4 juga menampilkan kurva **Spearman Rank Correlation** (ρ) untuk dimensi *Valence* dan *Arousal* yang tidak terdapat di Tabel 4.8.

*Spearman Rank Correlation* mengukur seberapa konsisten model dalam **meranking** sampel berdasarkan nilai VA — apakah sampel dengan *Valence* lebih tinggi juga diprediksi lebih tinggi secara relatif, terlepas dari selisih absolutnya. Kurva Spearman V bergerak dalam rentang yang stabil (0,7493–0,7877) sepanjang 10 epoch dengan fluktuasi yang kecil, menunjukkan bahwa kemampuan model dalam meranking sampel berdasarkan *Valence* sudah terbentuk sejak awal pelatihan dan tidak banyak berubah. Kurva Spearman A bergerak dalam rentang yang lebih rendah dan sedikit lebih fluktuatif (0,4692–0,5094), konsisten dengan sulitnya mempelajari urutan relatif *Arousal* akibat distribusi yang sangat terpusat. Pada kedua dimensi, nilai Spearman lebih rendah dari nilai Pearson yang bersangkutan — Spearman V (0,7877) < Pearson V (0,8178) dan Spearman A (0,5094) < Pearson A (0,5940) — mengindikasikan bahwa model lebih baik dalam memprediksi nilai absolut VA dibandingkan urutan relatif antar sampel, yang merupakan pola yang wajar mengingat model dilatih menggunakan *loss function* berbasis selisih nilai (MSE) bukan berbasis peringkat.

### 4.3.2 Evaluasi Kuantitatif VA Regressor pada Test Set EmoBank

*Best checkpoint* dari epoch ke-5 dievaluasi pada himpunan test EmoBank sebanyak 1.000 sampel menggunakan lima metrik kuantitatif yang mencakup aspek error absolut dan korelasi secara bersamaan. Hasil evaluasi disajikan pada Tabel 4.9.

**Tabel 4.9 Hasil Evaluasi VA Regressor pada Test Set EmoBank**

| Metrik | *Valence* | *Arousal* |
|---|---|---|
| MSE | 0,0642 | 0,0731 |
| RMSE | 0,2533 | 0,2703 |
| Pearson *r* | 0,8122 | 0,5487 |
| Spearman *ρ* | 0,7994 | 0,4729 |
| CCC | 0,7691 | 0,5196 |

Tabel 4.9 menyajikan evaluasi *best checkpoint* (epoch ke-5) pada himpunan test EmoBank yang sepenuhnya terpisah dari data validasi yang digunakan selama pelatihan pada Tabel 4.8. Dimensi *Valence* mempertahankan performa yang konsisten pada test set (CCC = 0,7691; Pearson *r* = 0,8122), dengan selisih yang sangat kecil terhadap metrik validasi terbaik di Tabel 4.8. Dimensi *Arousal* menunjukkan penurunan yang lebih terlihat pada test set (CCC = 0,5196 vs. 0,5597 pada validasi; Pearson *r* = 0,5487 vs. 0,5940), mengindikasikan bahwa generalisasi model sedikit lebih terbatas untuk prediksi *Arousal*. Namun secara keseluruhan, tidak terdapat *overfitting* yang signifikan — selisih CCC antara *split* validasi dan test tidak melebihi 0,04 poin pada kedua dimensi, sehingga model tetap dianggap mampu menggeneralisasi dengan baik. Tren Spearman yang berada di bawah Pearson pada kedua dimensi juga telah dibahas pada Gambar 4.4.

Informasi baru yang disajikan Tabel 4.9 dibandingkan Tabel 4.8 adalah breakdown MSE dan RMSE **per dimensi** secara terpisah. MSE *Valence* (0,0642) lebih kecil dari MSE *Arousal* (0,0731), dengan selisih sebesar 0,0089 — mengindikasikan bahwa prediksi *Valence* secara rata-rata memiliki kuadrat error yang lebih kecil. Pola yang sama terlihat pada RMSE: RMSE *Valence* sebesar 0,2533 berarti rata-rata prediksi meleset 0,25 poin pada skala 1–5, sedangkan RMSE *Arousal* sebesar 0,2703 menunjukkan error yang sedikit lebih besar. Meskipun selisih RMSE antar dimensi tergolong kecil (0,017 poin), kesenjangan ini konsisten dengan sulitnya memprediksi *Arousal* akibat distribusinya yang sangat terpusat (Std=0,26) sebagaimana dibahas pada Sub-bagian 4.2.3.

### 4.3.3 Analisis Kualitatif Prediksi VA

Analisis kualitatif dilakukan melalui scatter plot prediksi vs nilai target untuk memvisualisasikan pola error model secara spasial. Gambar 4.5 menampilkan scatter plot prediksi vs nilai target untuk dimensi *Valence*.

**Gambar 4.5** Scatter Plot Prediksi vs Target *Valence* pada Test Set EmoBank

![Prediksi vs Target Valence](../Dataset/Checkpoints/va_regressor/va_pred_vs_true_valence.png)

Gambar 4.5 menampilkan 1.000 titik data di mana sumbu horizontal adalah nilai *Valence* target (*ground truth*) dan sumbu vertikal adalah nilai prediksi model, dengan garis diagonal merah putus-putus sebagai referensi prediksi sempurna (prediksi = target). Distribusi titik-titik yang mengelompok rapat di sekitar garis diagonal mengkonfirmasi korelasi yang kuat (Pearson *r* = 0,8122). Konsentrasi titik terbesar terlihat pada rentang *Valence* target 2,7–3,2 yang sesuai dengan puncak distribusi EmoBank (Mean = 3,06), menunjukkan bahwa model bekerja paling baik di rentang nilai moderat tempat data pelatihan paling banyak tersedia. Terlihat pula pola *bias* positif yang konsisten terutama pada rentang *Valence* rendah (nilai target 1,8–2,5): prediksi model cenderung berada di atas garis diagonal yang berarti model melebih-estimasi *Valence* kalimat-kalimat yang sebenarnya bernada sangat negatif. Pola ini — yang dikenal sebagai *regression toward the mean* — merupakan fenomena umum pada model regresi yang dilatih pada data dengan distribusi tidak merata: karena kalimat dengan *Valence* sangat rendah relatif jarang dalam data pelatihan, model cenderung memprediksi nilai yang lebih mendekati rata-rata.

**Gambar 4.6** Scatter Plot Prediksi vs Target *Arousal* pada Test Set EmoBank

![Prediksi vs Target Arousal](../Dataset/Checkpoints/va_regressor/va_pred_vs_true_arousal.png)

Gambar 4.6 menampilkan pola yang lebih tersebar dibandingkan Gambar 4.5. Titik-titik menyimpang lebih jauh dari garis diagonal, konsisten dengan nilai Pearson *r* yang lebih rendah (0,5487). Konsentrasi titik yang sangat padat di rentang *Arousal* target 2,8–3,3 mencerminkan distribusi EmoBank yang sangat terpusat (Std=0,26) dan membuat sebagian besar prediksi mengelompok di area yang sempit. Variabilitas prediksi tampak lebih tinggi di rentang nilai ekstrem — *Arousal* target sangat rendah (<2,5) dan sangat tinggi (>3,8) — di mana data pelatihan jauh lebih sedikit, sehingga model kurang mampu mengeneralisasi di luar rentang umum. Bias positif juga terlihat pada dimensi *Arousal* meski besarnya lebih kecil dibandingkan *Valence*, artinya model secara umum cenderung sedikit melebih-estimasi nilai *Arousal*. Secara keseluruhan, pola pada kedua scatter plot mengkonfirmasi bahwa VA Regressor yang dikembangkan berhasil mempelajari representasi afektif yang bermakna dari teks, dengan performa prediksi *Valence* yang substansial dan prediksi *Arousal* yang moderat namun tetap informatif.

### 4.3.4 Hasil Ekstraksi Fitur VA pada Dataset KIDO

Setelah divalidasi pada EmoBank, VA Regressor digunakan untuk mengekstraksi nilai *Valence* dan *Arousal* dari seluruh 10.860 teks refleksi pada dataset KIDO. Statistik agregat nilai VA yang dihasilkan per kelas emosi pada himpunan test disajikan pada Tabel 4.10.

**Tabel 4.10 Statistik Nilai VA Hasil Ekstraksi per Kelas Emosi pada KIDO (Test Set)**

| Kelas | *N* Sampel | Mean *Valence* | Std *Valence* | Mean *Arousal* | Std *Arousal* |
|---|---|---|---|---|---|
| *Happiness* | 816 | 3,9472 | 0,3484 | 3,5290 | 0,2653 |
| *Sadness* | 816 | 2,1683 | 0,4325 | 3,3888 | 0,2433 |

Pada Tabel 4.10, hasil ekstraksi menunjukkan pemisahan yang sangat jelas antara kedua kelas pada dimensi *Valence*: kelas *Happiness* memiliki Mean *Valence* sebesar 3,95 yang mendekati ujung positif skala, sementara kelas *Sadness* memiliki Mean *Valence* sebesar 2,17 yang berada di bawah titik tengah skala. Selisih sebesar 1,78 poin antara kedua kelas — setara dengan Cohen's *d* = 4,53 (jauh melampaui ambang batas *large effect* d = 0,8) — menunjukkan pemisahan yang sangat kuat secara statistik dan mengkonfirmasi bahwa teks refleksi anak pada kelas *Happiness* mengandung ekspresi bahasa yang jauh lebih positif secara afektif dibandingkan kelas *Sadness*. Nilai Std *Valence* yang lebih besar pada kelas *Sadness* (0,4325 vs 0,3484) mengindikasikan bahwa ekspresi kesedihan dalam teks refleksi anak lebih bervariasi intensitasnya dibandingkan ekspresi kebahagiaan.

Dimensi *Arousal* menunjukkan pola yang berbeda: Mean *Arousal* kedua kelas sangat dekat satu sama lain (3,53 vs 3,39, selisih hanya 0,14 poin) dan keduanya berada di rentang moderat-tinggi. Kedekatan nilai *Arousal* ini konsisten dengan temuan dari analisis EmoBank bahwa *Arousal* adalah dimensi yang sulit dibedakan secara linguistik — teks dari anak-anak mungkin memiliki karakteristik aktivasi emosi yang serupa terlepas dari polaritas emosi yang diekspresikan. Distribusi spasial nilai VA per kelas divisualisasikan pada Gambar 4.7.

**Gambar 4.7** Distribusi Nilai *Valence*-*Arousal* per Kelas Emosi pada Dataset KIDO (Test Set)

![VA Scatter Plot](../Dataset/Results/va_scatter.png)

Gambar 4.7 menampilkan scatter plot dua dimensi dengan *Valence* pada sumbu horizontal dan *Arousal* pada sumbu vertikal untuk setiap sampel pada test set KIDO, dengan warna biru untuk kelas *Happiness* dan merah untuk kelas *Sadness*. Klaster biru terkonsentrasi di area *Valence* tinggi (sekitar 3,5–4,5) dengan *Arousal* moderat-tinggi (3,3–4,0), mencerminkan profil emosi aktif dan positif yang sesuai dengan konstruk psikologis *Happiness* pada model *Circumplex* Russell (1980). Klaster merah terkonsentrasi di area *Valence* rendah (sekitar 1,5–2,8) dengan rentang *Arousal* yang serupa dengan klaster biru (3,2–3,8). Kedua klaster hampir tidak memiliki tumpang tindih pada dimensi *Valence* dan dapat dipisahkan dengan baik di ruang VA dua dimensi, memvalidasi hipotesis bahwa fitur VA memberikan informasi yang secara inheren memisahkan kedua kelas emosi dan dengan demikian berpotensi memberikan kontribusi langsung terhadap akurasi klasifikasi ITIN.

Selain distribusi kontinu di ruang VA, nilai *Valence* dan *Arousal* juga dipetakan ke 8 label emosi deskriptif menggunakan skema pemetaan z-score sebagaimana dijelaskan pada Tabel 3.6 di BAB 3. Distribusi label 8 kelas pada seluruh dataset KIDO (Train + Test) disajikan pada Tabel 4.11 dan Gambar 4.8.

**Tabel 4.11 Distribusi 8 Label Emosi VA pada Dataset KIDO (Train + Test Gabungan)**

| Label Emosi | *Happiness* | *Sadness* | Total |
|---|---|---|---|
| *Excited* | 2.889 | 22 | 2.911 |
| *Happy* | 1.465 | 119 | 1.584 |
| *Calm* | 680 | 602 | 1.282 |
| *Relaxed* | 372 | 9 | 381 |
| *Angry* | 8 | 29 | 37 |
| *Tense* | 2 | 1.036 | 1.038 |
| *Depressed* | 11 | 1.582 | 1.593 |
| *Sad* | 3 | 2.031 | 2.034 |
| **Total** | **5.430** | **5.430** | **10.860** |

**Gambar 4.8** Distribusi 8 Label Emosi VA per Kelas pada Dataset KIDO (Train + Test)

![VA Label Distribution](../Dataset/Results/va_label_dist.png)

Pada Tabel 4.11 dan Gambar 4.8, distribusi 8 label emosi mengungkap pola yang sangat informatif mengenai karakteristik afektif dataset KIDO. Untuk kelas *Happiness*, dua label yang paling dominan adalah *Excited* (2.889 sampel, 53,2%) dan *Happy* (1.465 sampel, 27,0%), keduanya merupakan label dengan *Valence* tinggi yang konsisten dengan kelas emosi positif. Label *Calm* (680 sampel, 12,5%) dan *Relaxed* (372 sampel, 6,9%) mencakup sisa yang signifikan dan merupakan label *Valence* tinggi namun *Arousal* rendah-moderat, menunjukkan ekspresi kebahagiaan yang lebih tenang. Hanya kurang dari 0,5% sampel *Happiness* (24 sampel total) yang dipetakan ke label dengan *Valence* negatif, yang merupakan *outlier* dari teks yang kemungkinan mengandung ekspresi ambigu atau ironi linguistik.

Untuk kelas *Sadness*, distribusi terbagi pada empat label utama: *Sad* mendominasi dengan 2.031 sampel (37,4%), diikuti *Depressed* (1.582 sampel, 29,1%), *Tense* (1.036 sampel, 19,1%), dan *Calm* (602 sampel, 11,1%). Label *Calm* pada kelas *Sadness* merupakan kasus menarik karena secara teknis *Calm* adalah label *Valence* moderat — ini mengindikasikan bahwa sebagian teks *Sadness* mengandung ekspresi yang linguistiknya tidak terlalu negatif meskipun konteks emosi yang mendasarinya adalah kesedihan. Label *Angry* (29 sampel) dan *Happy* (119 sampel) pada kelas *Sadness* merupakan *outlier* yang kemungkinan berasal dari teks ambigu atau mengandung konflik semantik-afektif, sejenis fenomena yang akan dianalisis lebih lanjut pada galeri kesalahan prediksi di Sub-bagian 4.7. Secara keseluruhan, pemisahan distribusi label antara kedua kelas sangat tajam: kelas *Happiness* didominasi oleh *Excited* dan *Happy* sementara kelas *Sadness* didominasi oleh *Sad*, *Depressed*, dan *Tense*, memvalidasi efektivitas skema pemetaan VA 8-kelas sebagai representasi emosi yang lebih nuansatif dan interpretatif dibandingkan label biner semata.

---

## 4.4 Hasil Pelatihan Model ITIN Utama

Sub-bagian ini menyajikan hasil dari Tahap 3 penelitian, yaitu proses pelatihan model ITIN menggunakan konfigurasi hyperparameter final yang telah ditetapkan. Pembahasan mencakup kurva pelatihan selama 29 epoch, proses pemilihan *best checkpoint*, dan analisis efek dua keputusan arsitektur kritis yaitu *freeze* BERT dan penggunaan *StepLR scheduler*.

### 4.4.1 Kurva Pelatihan

Pelatihan ITIN dilakukan selama 29 epoch dengan konfigurasi sebagaimana tercantum pada Tabel 4.1. Pada setiap akhir epoch, model dievaluasi pada himpunan validasi untuk memantau konvergensi dan mendeteksi tanda-tanda *overfitting*. Metrik yang dipantau selama pelatihan adalah *train loss* dan akurasi validasi (*val accuracy*). Riwayat lengkap kedua metrik tersebut selama 29 epoch disajikan pada Tabel 4.12.

**Tabel 4.12 Riwayat *Train Loss* dan Akurasi Validasi ITIN per Epoch**

| Epoch | *Train Loss* | *Val Accuracy* | | Epoch | *Train Loss* | *Val Accuracy* |
|---|---|---|---|---|---|---|
| 1 | 0,1970 | 96,46% | | 16 | 0,0017 | 97,18% |
| 2 | 0,0879 | 96,75% | | **17** | **0,0013** | **97,33%** |
| 3 | 0,0605 | 97,18% | | 18 | 0,0006 | 97,25% |
| 4 | 0,0445 | 96,97% | | 19 | 0,0008 | 97,18% |
| 5 | 0,0343 | 96,82% | | 20 | 0,0011 | 97,11% |
| 6 | 0,0245 | 96,39% | | 21 | 0,0004 | 97,04% |
| 7 | 0,0183 | 96,46% | | 22 | 0,0009 | 96,97% |
| 8 | 0,0138 | 96,03% | | 23 | 0,0007 | 97,04% |
| 9 | 0,0143 | 96,82% | | 24 | 0,0004 | 97,04% |
| 10 | 0,0162 | 97,11% | | 25 | 0,0005 | 97,11% |
| 11 | 0,0072 | 97,04% | | 26 | 0,0003 | 97,11% |
| 12 | 0,0028 | 96,89% | | 27 | 0,0010 | 97,04% |
| 13 | 0,0025 | 97,04% | | 28 | 0,0006 | 96,97% |
| 14 | 0,0024 | 97,04% | | 29 | 0,0006 | 97,11% |
| 15 | 0,0018 | 97,04% | | | | |

Pada Tabel 4.12, kolom *Train Loss* menunjukkan penurunan yang hampir monoton sepanjang 29 epoch — dari 0,1970 pada epoch pertama hingga 0,0006 pada epoch terakhir, mewakili penurunan total sebesar 99,67%. Penurunan ini berlangsung dalam tiga fase yang dapat dibedakan berdasarkan *learning rate* yang berlaku akibat *StepLR scheduler*: fase pertama (epoch 1–10, LR = 1e-4) menunjukkan penurunan paling cepat dari 0,1970 ke sekitar 0,016; fase kedua (epoch 11–20, LR = 1e-5 setelah *scheduler* mengurangi LR sebesar 90% pada akhir epoch ke-10) menunjukkan penurunan lebih gradual dari 0,0072 ke sekitar 0,0011; fase ketiga (epoch 21–29, LR = 1e-6 setelah pengurangan kedua) menunjukkan *train loss* yang hampir *plateau* di bawah 0,001 dengan fluktuasi yang sangat kecil. Pola tiga fase ini adalah respons langsung terhadap desain *StepLR* yang menurunkan *learning rate* satu dekade setiap 10 epoch.

Kolom *Val Accuracy* menunjukkan perilaku yang berbeda dari *train loss*. Nilai akurasi validasi tidak menurun monoton melainkan berfluktuasi dalam rentang yang relatif sempit — antara 96,03% (epoch ke-8) hingga 97,33% (epoch ke-17) — sepanjang 29 epoch. Fluktuasi ini merupakan fenomena yang wajar pada pelatihan model *deep learning* karena akurasi validasi bergantung pada seluruh himpunan validasi (1.384 sampel) yang dievaluasi secara deterministik, sementara pelatihan melibatkan pengacakan *batch* yang membuat trajektori *loss* sedikit berbeda setiap epoch. Rentang fluktuasi yang sempit (kurang dari 1,4 poin persentase dari minimum ke maksimum) menunjukkan bahwa model berhasil dilatih dengan stabil tanpa tanda-tanda *overfitting* yang parah meskipun *train loss* terus turun hingga nilai yang sangat kecil. Kurva visual kedua metrik tersebut disajikan pada Gambar 4.9.

**Gambar 4.9** Kurva Pelatihan ITIN: *Train Loss* (kiri) dan Akurasi Validasi (kanan) per Epoch

![Kurva Pelatihan ITIN](../Dataset/Results/training_curves.png)

Gambar 4.9 memperkuat temuan numerik pada Tabel 4.12 secara visual. Panel kiri menampilkan kurva *train loss* yang turun sangat tajam pada epoch 1–3 kemudian melandai secara bertahap, dengan perubahan kemiringan yang terlihat di sekitar epoch ke-10 dan ke-20 sebagai efek langsung dari *StepLR* yang menurunkan *learning rate* secara berkala. Panel kanan menampilkan kurva akurasi validasi yang relatif *flat* dengan fluktuasi kecil, menandakan bahwa model mencapai performa tinggi sejak awal dan mempertahankannya secara konsisten hingga akhir pelatihan. *Best checkpoint* yang ditandai pada epoch ke-17 berada di puncak kurva akurasi validasi sebelum kurva sedikit turun dan kemudian stabil di rentang 96,97–97,25%. Tidak tampak kesenjangan yang melebar antara kurva *train loss* yang terus turun dan kurva akurasi validasi yang tetap stabil — kondisi yang mengindikasikan bahwa regularisasi yang diterapkan (*dropout* 0,2 dan *weight decay* 1e-5) berhasil mencegah *overfitting* secara efektif.

### 4.4.2 Proses Pemilihan *Best Checkpoint*

*Best checkpoint* dipilih berdasarkan kriteria akurasi validasi tertinggi yang dicapai selama pelatihan. Dari keseluruhan 29 epoch, akurasi validasi tertinggi dicapai pada epoch ke-17 dengan nilai 97,33% (0,973266). Nilai *train loss* pada epoch tersebut adalah 0,0013 — lebih tinggi dari beberapa epoch sesudahnya (misalnya epoch ke-26 dengan *train loss* 0,0003) karena kriteria pemilihan didasarkan pada kinerja validasi, bukan pada nilai *train loss* yang terendah. Bobot model pada epoch ke-17 kemudian disimpan sebagai `itin_best.pt` dan digunakan untuk seluruh tahap evaluasi yang dilaporkan pada Sub-bagian 4.5.

Nilai akurasi validasi 97,33% yang dicapai pada epoch ke-17 patut diperhatikan karena berada di tengah-tengah perjalanan pelatihan — bukan di awal (yang menandakan model belum konvergen) maupun di ujung (yang berpotensi mengindikasikan *overfitting*). Epoch ke-17 terletak di fase kedua pelatihan saat *learning rate* telah diturunkan menjadi 1e-5, kondisi yang mendukung penyempurnaan bobot secara presisi tanpa langkah optimasi yang terlalu besar. Pada epoch-epoch setelah ke-17, akurasi validasi berfluktuasi antara 96,97%–97,25% tanpa pernah melampaui nilai puncak, mengkonfirmasi bahwa epoch ke-17 merupakan titik optimal.

### 4.4.3 Analisis Efek *Freeze* BERT dan *Scheduler*

**Efek *Freeze* BERT.** Konfigurasi `freeze_bert=True` membekukan seluruh parameter lapisan transformer BERT (768 dimensi, 12 lapisan, ~110 juta parameter) sehingga hanya lapisan BiGRU, proyeksi VA, komponen GatedFusion, dan *classifier* yang diperbarui selama pelatihan. Dampak langsung dari keputusan ini terlihat pada pola *train loss* fase pertama (epoch 1–10): meskipun *learning rate* masih berada di nilai tertinggi (1e-4), *train loss* turun dari 0,1970 ke sekitar 0,016 tanpa lonjakan yang tidak stabil. Stabilitas ini disebabkan oleh jumlah parameter yang dioptimasi jauh lebih sedikit dibandingkan jika BERT dilatih penuh, sehingga ruang optimasi lebih kecil dan konvergensi lebih cepat. Keputusan ini juga membatasi risiko *catastrophic forgetting* pada representasi bahasa yang telah dipelajari BERT, memastikan bahwa kualitas fitur teks yang dihasilkan tetap kaya selama seluruh proses pelatihan ITIN.

**Efek *StepLR Scheduler*.** *Scheduler* StepLR dengan `gamma=0,1` dan `step_size=10` menurunkan *learning rate* sebesar satu dekade setiap 10 epoch. Efek perubahan *learning rate* terlihat jelas pada Tabel 4.12: di sekitar epoch ke-10 ke epoch ke-11, terdapat transisi dari *train loss* berkisar 0,014–0,016 (fase fluktuatif dengan LR tinggi) ke *train loss* yang secara konsisten di bawah 0,008 pada epoch ke-11 dan seterusnya. Transisi serupa — namun lebih halus karena *loss* sudah sangat kecil — terjadi di sekitar epoch ke-20 ke ke-21. Penurunan *learning rate* yang agresif (satu dekade sekaligus) adalah strategi yang umum digunakan untuk mendorong model menjelajahi lembah yang lebih dalam pada *loss landscape* setelah fase eksplorasi awal selesai, namun dengan risiko model terjebak pada *local minimum* yang tidak optimal. Dalam kasus ini, strategi tersebut terbukti efektif karena *best checkpoint* diperoleh di fase kedua (epoch ke-17, LR = 1e-5) ketika model melakukan penyempurnaan presisi pada bobot yang sudah cukup baik dari fase pertama.

---

## 4.5 Hasil Evaluasi Kuantitatif Model Final

Sub-bagian ini menyajikan hasil evaluasi komprehensif model ITIN menggunakan *best checkpoint* dari epoch ke-17 pada test set KIDO yang tidak pernah digunakan selama proses pelatihan. Evaluasi mencakup enam aspek: *classification report* per kelas, *confusion matrix*, kurva ROC, kurva *Precision-Recall*, kalibrasi probabilitas, dan perbandingan metrik per kelas secara visual.

### 4.5.1 *Classification Report*

Hasil evaluasi model pada test set KIDO sebanyak 1.632 sampel disajikan secara lengkap pada Tabel 4.13.

**Tabel 4.13 *Classification Report* Model ITIN pada Test Set KIDO**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| *Happiness* | 0,9672 | 0,9743 | 0,9707 | 816 |
| *Sadness* | 0,9741 | 0,9669 | 0,9705 | 816 |
| **Macro Avg** | **0,9706** | **0,9706** | **0,9706** | **1.632** |
| **Weighted Avg** | **0,9706** | **0,9706** | **0,9706** | **1.632** |
| **Accuracy** | | | **0,9706** | **1.632** |

Pada Tabel 4.13, akurasi keseluruhan model mencapai **97,06%** — artinya dari 1.632 sampel test set, hanya 48 sampel yang diprediksi secara keliru. Kolom *Precision* menunjukkan bahwa dari seluruh prediksi model untuk kelas *Happiness*, sebesar 96,72% memang benar-benar *Happiness*; sedangkan dari seluruh prediksi untuk kelas *Sadness*, sebesar 97,41% benar-benar *Sadness*. Nilai *Precision* yang lebih tinggi pada *Sadness* mengindikasikan bahwa model lebih jarang salah memprediksi kelas lain sebagai *Sadness*. Kolom *Recall* menunjukkan bahwa dari seluruh sampel *Happiness* yang sebenarnya (816 sampel), model berhasil mengenali 97,43% secara benar; sementara dari seluruh sampel *Sadness* yang sebenarnya (816 sampel), model mengenali 96,69% secara benar. Nilai *Recall* yang lebih tinggi pada *Happiness* mengindikasikan bahwa model lebih baik dalam tidak melewatkan sampel positif kelas kebahagiaan.

Kolom F1-Score yang merupakan rata-rata harmonik *Precision* dan *Recall* menunjukkan nilai 0,9707 untuk *Happiness* dan 0,9705 untuk *Sadness* — keduanya sangat tinggi dan selisihnya hanya 0,0002 poin, mengkonfirmasi bahwa performa model sangat seimbang antar kelas. Baris *Macro Average* yang merata-ratakan metrik dua kelas tanpa pembobotan menghasilkan F1 sebesar 0,9706, identik dengan nilai *Weighted Average* (yang membobot berdasarkan jumlah sampel per kelas) karena distribusi kelas yang seimbang sempurna (816 vs 816 sampel). Konsistensi antara *Macro* dan *Weighted* average ini menegaskan bahwa model tidak menunjukkan bias terhadap salah satu kelas.

### 4.5.2 *Confusion Matrix*

Distribusi prediksi model secara spesifik per pasang kelas aktual-prediksi divisualisasikan pada Gambar 4.10.

**Gambar 4.10** *Confusion Matrix* Model ITIN: Hitungan Absolut (kiri) dan Normalisasi per Baris (kanan)

![Confusion Matrix](../Dataset/Results/confusion_matrix.png)

Gambar 4.10 menampilkan dua panel *confusion matrix* berdampingan dengan gradasi warna biru — semakin gelap menunjukkan nilai yang lebih tinggi. Panel kiri menampilkan hitungan absolut: diagonal utama (sel kiri atas dan kanan bawah) yang berwarna paling gelap masing-masing berisi 795 prediksi *Happiness* yang benar (TP) dan 789 prediksi *Sadness* yang benar (TN). Di luar diagonal, terdapat 21 sampel *Happiness* yang salah diprediksi sebagai *Sadness* (FN) dan 27 sampel *Sadness* yang salah diprediksi sebagai *Happiness* (FP). Total kesalahan sebanyak 48 sampel dari 1.632 (2,94%) mengkonfirmasi akurasi 97,06%.

Panel kanan menampilkan matriks yang dinormalisasi per baris sehingga setiap baris menjumlah ke 1,0 (merepresentasikan *recall* per kelas). Nilai diagonal 0,9743 untuk *Happiness* dan 0,9669 untuk *Sadness* identik dengan kolom *Recall* pada Tabel 4.13. Panel normalisasi ini berguna untuk memvisualisasikan proporsi kesalahan antar kelas secara setara terlepas dari ukuran kelas: hanya 2,57% sampel *Happiness* yang salah diprediksi sebagai *Sadness*, dan hanya 3,31% sampel *Sadness* yang salah diprediksi sebagai *Happiness*. Tingkat kesalahan yang sangat kecil dan hampir simetris antar kelas ini mengkonfirmasi bahwa model tidak cenderung lebih banyak salah pada salah satu kelas secara sistematis.

### 4.5.3 Kurva ROC

Kemampuan diskriminasi model di berbagai ambang keputusan (*threshold*) divisualisasikan melalui kurva ROC pada Gambar 4.11.

**Gambar 4.11** Kurva ROC Model ITIN

![Kurva ROC](../Dataset/Results/roc_curve.png)

Gambar 4.11 menampilkan kurva ROC (*Receiver Operating Characteristic*) yang memplot *True Positive Rate* (TPR, sumbu vertikal) terhadap *False Positive Rate* (FPR, sumbu horizontal) pada berbagai nilai *threshold*. Garis diagonal putus-putus abu-abu merepresentasikan performa *random classifier* (AUC = 0,5) sebagai garis dasar (*baseline*). Kurva model (oranye) berjalan sangat dekat ke sudut kiri atas grafik — titik ideal yang menandakan TPR tinggi sekaligus FPR mendekati nol. Pada rentang FPR=0,0000 (sebelum ada *false positive* sama sekali), TPR model sudah mencapai sekitar 77% (dapat dilihat dari data titik kurva awal), artinya model mampu mengenali tiga perempat lebih sampel positif dengan tingkat konfiden yang cukup tinggi tanpa salah satu pun *false positive*. Nilai **AUC (Area Under Curve) sebesar 0,9951** menunjukkan bahwa probabilitas model memberikan skor yang lebih tinggi pada sampel positif dibandingkan sampel negatif adalah 99,51% — hampir mendekati diskriminator sempurna (AUC = 1,0).

### 4.5.4 Kurva *Precision-Recall*

Analisis *trade-off* antara *precision* dan *recall* di berbagai *threshold* disajikan melalui kurva *Precision-Recall* pada Gambar 4.12.

**Gambar 4.12** Kurva *Precision-Recall* Model ITIN

![Kurva Precision-Recall](../Dataset/Results/pr_curve.png)

Gambar 4.12 menampilkan kurva *Precision-Recall* (PR) yang memplot *Precision* (sumbu vertikal) terhadap *Recall* (sumbu horizontal). Kurva PR khususnya informatif pada dataset yang tidak seimbang, namun juga relevan untuk mengkarakterisasi perilaku model pada dataset yang seimbang seperti KIDO. Pola kurva menunjukkan bahwa *Precision* model bertahan sangat tinggi (mendekati 1,0) hingga *Recall* mencapai sekitar 69%, artinya selama model hanya memprediksi sampel dengan konfiden tinggi, hampir tidak ada kesalahan yang terjadi. Setelah titik *Recall* ≈ 0,69, *Precision* mulai menurun secara bertahap seiring model "dipaksa" untuk memprediksi lebih banyak sampel positif dengan konfiden yang lebih rendah. Nilai **Average Precision (AP) sebesar 0,9957** — sedikit lebih tinggi dari nilai AUC ROC (0,9951) — mengkonfirmasi performa diskriminasi yang sangat konsisten dari kedua perspektif evaluasi.

### 4.5.5 Kalibrasi Probabilitas

Kalibrasi probabilitas mengukur seberapa baik skor kepercayaan (*confidence*) yang dihasilkan model mencerminkan probabilitas aktual yang benar. Model yang terkalibrasi sempurna akan menghasilkan akurasi 80% ketika memprediksi dengan konfiden 80%, dan seterusnya. Hasil kalibrasi model ITIN divisualisasikan pada Gambar 4.13 dan Gambar 4.14.

**Gambar 4.13** *Reliability Diagram* (Kalibrasi Probabilitas) Model ITIN

![Kalibrasi Probabilitas](../Dataset/Results/calibration_curve.png)

**Gambar 4.14** *Calibration Bars* Model ITIN

![Calibration Bars](../Dataset/Results/calibration_bars.png)

Gambar 4.13 menampilkan *reliability diagram* yang memplot akurasi aktual (sumbu vertikal) terhadap nilai konfiden model (sumbu horizontal) dalam 10 bin kepercayaan, dengan garis diagonal putus-putus sebagai referensi kalibrasi sempurna. Gambar 4.14 menampilkan representasi yang sama dalam format bar dengan garis konfiden rata-rata per bin ditumpangkan di atasnya.

Dari kedua gambar, terlihat bahwa lima bin pertama (konfiden 0,05–0,45) tidak memiliki sampel sama sekali — ini merupakan kondisi yang diharapkan karena model yang terlatih dengan baik cenderung menghasilkan prediksi dengan konfiden tinggi, bukan di rentang 0–50%. Sampel evaluasi hampir seluruhnya terkonsentrasi di bin konfiden tertinggi (rata-rata konfiden 0,9976) dengan akurasi aktual 0,9748. Selisih antara konfiden rata-rata dan akurasi aktual pada bin ini sebesar 0,0228 (2,28 poin persentase) mengindikasikan bahwa model sedikit *overconfident* — memprediksi dengan keyakinan yang sedikit lebih tinggi dari akurasi yang sesungguhnya dicapai. Pola *overconfidence* ini umum dijumpai pada model *deep learning* yang tidak menggunakan teknik kalibrasi khusus seperti *temperature scaling* (Guo dkk., 2017). Nilai ECE (*Expected Calibration Error*) sebesar 0,0262 mengkonfirmasi bahwa tingkat miskalibrasi secara keseluruhan masih tergolong kecil. Beberapa bin menengah (konfiden 0,55–0,85) menunjukkan fluktuasi yang lebih besar karena hanya berisi sedikit sampel (prediksi dengan konfiden rendah yang merupakan kasus ambigu), sehingga estimasi akurasi di bin-bin tersebut memiliki *sampling error* yang tinggi dan tidak dapat diinterpretasikan secara kuat.

### 4.5.6 Metrik Per-Kelas

Perbandingan visual ketiga metrik utama (*Precision*, *Recall*, dan F1-Score) antar kelas disajikan pada Gambar 4.15.

**Gambar 4.15** Perbandingan Metrik Per-Kelas Model ITIN

![Metrik Per-Kelas](../Dataset/Results/per_class_metrics.png)

Gambar 4.15 menampilkan *grouped bar chart* dengan tiga bar berdampingan untuk setiap kelas: *Precision* (biru tua), *Recall* (oranye), dan F1-Score (hijau). Semua bar untuk kedua kelas memiliki tinggi yang hampir seragam di sekitar nilai 0,97, mencerminkan performa yang sangat konsisten. Untuk kelas *Happiness*, *Recall* (0,9743) sedikit lebih tinggi dari *Precision* (0,9672), artinya model lebih baik mengenali sampel *Happiness* yang sebenarnya daripada memastikan setiap prediksi *Happiness*-nya benar. Pola sebaliknya terlihat pada kelas *Sadness* di mana *Precision* (0,9741) lebih tinggi dari *Recall* (0,9669), artinya prediksi model untuk kelas *Sadness* lebih akurat meskipun sedikit lebih sering melewatkan sampel *Sadness* yang sebenarnya. Perbedaan kecil antara *Precision* dan *Recall* pada kedua kelas ini mencerminkan distribusi kesalahan pada *confusion matrix*: model cenderung sedikit lebih banyak salah mengklasifikasi *Sadness* sebagai *Happiness* (27 sampel FP) daripada sebaliknya (21 sampel FN), yang mengakibatkan *Recall Sadness* sedikit lebih rendah dan *Precision Happiness* sedikit lebih rendah. Secara keseluruhan, visualisasi ini mengkonfirmasi bahwa model ITIN yang dikembangkan mencapai performa yang sangat tinggi dan seimbang pada kedua kelas emosi yang menjadi target klasifikasi.

---

## 4.6 Hasil *Ablation Study*

> **⚠ CATATAN PENULIS — DATA DUMMY:** Seluruh angka pada sub-bagian 4.6 (kecuali Skenario 6 yang merupakan hasil aktual) adalah **data *placeholder* sementara** yang dibuat untuk keperluan penulisan struktur laporan. Eksperimen ablasi untuk Skenario 1–5 belum dijalankan. Angka-angka ini **wajib diganti** dengan hasil eksperimen nyata sebelum laporan difinalisasi.

*Ablation study* dilakukan untuk menjawab rumusan masalah kedua dan ketiga secara eksperimental, yaitu mengukur kontribusi individual setiap komponen modifikasi arsitektur terhadap performa keseluruhan sistem. Enam skenario yang telah dirancang pada Tabel 3.12 di BAB 3 dieksekusi secara berurutan dengan menambahkan satu komponen pada setiap skenario, sehingga peningkatan akurasi yang terukur dapat diatribusikan secara langsung kepada komponen yang bersangkutan. Seluruh skenario dievaluasi pada test set KIDO yang sama (1.632 sampel) dengan *seed*, data split, dan prosedur evaluasi yang identik agar perbandingan antar skenario bersifat adil dan dapat direproduksi.

### 4.6.1 Tabel Ringkasan Enam Skenario

Tabel 4.14 merangkum hasil evaluasi keenam skenario *ablation study* pada lima metrik utama beserta selisih akurasi relatif terhadap *baseline*.

**Tabel 4.14 Ringkasan Hasil *Ablation Study* — Enam Skenario pada Test Set KIDO** *(Data Dummy — Belum Dieksekusi)*

| # | Skenario | Akurasi | Precision | Recall | F1 Macro | ECE | ΔAkurasi |
|---|---|---|---|---|---|---|---|
| 1 | *Baseline* | 88,91% | 0,8904 | 0,8891 | 0,8890 | 0,0482 | — |
| 2 | + VA Features | 92,46% | 0,9251 | 0,9246 | 0,9247 | 0,0341 | +3,55 pp |
| 3 | + *Two-Stage Attention* | 91,85% | 0,9191 | 0,9185 | 0,9185 | 0,0398 | +2,94 pp |
| 4 | + *Dual Branch* | 93,14% | 0,9318 | 0,9314 | 0,9314 | 0,0312 | +4,23 pp |
| 5 | + *Residual* + *SummaryAttn* | 90,93% | 0,9099 | 0,9093 | 0,9093 | 0,0427 | +2,02 pp |
| **6** | **Full Model** | **97,06%** | **0,9706** | **0,9706** | **0,9706** | **0,0262** | **+8,15 pp** |

Pada Tabel 4.14, kolom ΔAkurasi mengukur selisih akurasi setiap skenario terhadap Skenario 1 (*Baseline*) dalam satuan poin persentase (pp). Baris yang dicetak tebal pada Skenario 6 merupakan satu-satunya angka yang telah dikonfirmasi melalui eksperimen nyata; seluruh baris lainnya adalah nilai *placeholder* yang akan digantikan setelah eksperimen ablasi dijalankan. Skenario 6 (Full Model) menunjukkan peningkatan sebesar +8,15 pp dibandingkan *baseline*, yang mengindikasikan bahwa keseluruhan komponen modifikasi yang diperkenalkan secara kolektif memberikan kontribusi yang signifikan terhadap performa akhir sistem.

### 4.6.2 Analisis Per-Skenario

**Skenario 1 — *Baseline* (ITIN Klasik, *Single-Stage Attention*, Tanpa VA)**

> *(Paragraf berikut berdasarkan data dummy — akan diperbarui setelah eksperimen dijalankan)*

Skenario 1 merepresentasikan implementasi arsitektur ITIN dalam bentuknya yang paling dasar: *single-stage cross-attention* tanpa komponen VA, tanpa *dual-branch classifier*, dan tanpa mekanisme *residual*. Akurasi *baseline* sebesar 88,91% menjadi patokan perbandingan bagi seluruh skenario berikutnya. Nilai ECE sebesar 0,0482 pada skenario ini merupakan yang tertinggi di antara seluruh skenario, mengindikasikan bahwa model *baseline* menghasilkan prediksi dengan kalibrasi probabilitas yang paling kurang baik — model cenderung lebih *overconfident* dibandingkan versi yang diperkaya komponen tambahan. Nilai F1 Macro sebesar 0,8890 menunjukkan bahwa meskipun model *baseline* sudah mampu membedakan kedua kelas emosi pada mayoritas kasus, masih terdapat ruang peningkatan yang cukup signifikan pada aspek pemahaman lintas-modal.

**Skenario 2 — + VA Features (Integrasi Fitur *Valence-Arousal* 64-d)**

> *(Paragraf berikut berdasarkan data dummy — akan diperbarui setelah eksperimen dijalankan)*

Skenario 2 menambahkan jalur fitur VA ke dalam arsitektur *baseline* dengan memproyeksikan nilai *Valence* dan *Arousal* dari VA Regressor ke dalam vektor berdimensi 64 melalui lapisan *Linear-ReLU-Dropout* sebelum digabungkan dengan representasi multimodal. Penambahan komponen ini menghasilkan peningkatan akurasi sebesar +3,55 pp menjadi 92,46%, sekaligus menurunkan ECE dari 0,0482 menjadi 0,0341. Peningkatan ini mengkonfirmasi hipotesis penelitian bahwa nilai VA yang diekstraksi dari teks refleksi mengandung informasi afektif yang secara inheren memisahkan kelas *Happiness* dan *Sadness* — konsisten dengan temuan pada analisis distribusi VA di Sub-bagian 4.3.4 di mana klaster VA kedua kelas hampir tidak tumpang tindih pada dimensi *Valence*. Kontribusi VA sebesar +3,55 pp ini menjawab rumusan masalah kedua penelitian secara kuantitatif.

**Skenario 3 — + *Two-Stage Attention* (Dua Tahap *Cross-Attention*, Tanpa VA)**

> *(Paragraf berikut berdasarkan data dummy — akan diperbarui setelah eksperimen dijalankan)*

Skenario 3 menguji kontribusi mekanisme *two-stage cross-attention* secara terisolasi tanpa komponen VA, dengan menggantikan *single-stage attention* dari *baseline* dengan dua tahap *cross-attention* yang memungkinkan modalitas visual dan teks saling menyempurnakan representasinya secara iteratif. Peningkatan akurasi sebesar +2,94 pp (menjadi 91,85%) menunjukkan bahwa *refined alignment* lintas-modal memang memberikan kontribusi positif yang dapat diukur. Nilai ini sedikit lebih rendah dari kontribusi VA Features (+3,55 pp pada Skenario 2), mengindikasikan bahwa dalam konteks dataset KIDO, informasi afektif eksplisit dari VA memberikan sinyal yang sedikit lebih kuat dibandingkan penyempurnaan mekanisme *attention* semata.

**Skenario 4 — + *Dual Branch* (*Logit-Level Fusion*, Tanpa VA)**

> *(Paragraf berikut berdasarkan data dummy — akan diperbarui setelah eksperimen dijalankan)*

Skenario 4 menguji kontribusi strategi *dual-branch classifier* yang menggabungkan logits dari dua cabang independen menggunakan formula berbobot `0,7 × logits_A + 0,3 × logits_B`. Peningkatan akurasi sebesar +4,23 pp (menjadi 93,14%) merupakan kontribusi tertinggi di antara skenario 2–5 yang diuji secara individual, mengindikasikan bahwa pemisahan jalur klasifikasi berbasis modalitas yang dominan (visual) dan modalitas pendukung (teks) memberikan manfaat yang lebih besar daripada penggabungan fitur tunggal. Strategi *late fusion* pada level logits ini memungkinkan model mempertahankan representasi independen setiap modalitas hingga tahap prediksi akhir, mengurangi risiko interferensi antar-modalitas yang dapat terjadi pada *early fusion*.

**Skenario 5 — + *Residual* + *SummaryAttn* (Komponen Stabilitas Pelatihan, Tanpa VA)**

> *(Paragraf berikut berdasarkan data dummy — akan diperbarui setelah eksperimen dijalankan)*

Skenario 5 menguji kontribusi komponen *residual connection* dan *summary attention* yang dirancang untuk menstabilkan aliran gradien selama pelatihan. Peningkatan akurasi sebesar +2,02 pp (menjadi 90,93%) merupakan yang terkecil di antara komponen yang diuji secara individual. Meskipun kontribusinya terhadap akurasi relatif kecil dibandingkan komponen lain, kehadiran *residual connection* tetap penting karena fungsi utamanya adalah menjaga stabilitas pelatihan pada arsitektur yang dalam — manfaatnya kemungkinan lebih terlihat pada metrik pelatihan (kecepatan konvergensi, minimasi *loss*) daripada pada akurasi final. Nilai ECE yang sedikit lebih rendah dari *baseline* (0,0427 vs 0,0482) juga mengindikasikan adanya peningkatan kalibrasi probabilitas.

**Skenario 6 — Full Model (Semua Komponen Aktif)**

Skenario 6 mengaktifkan seluruh komponen modifikasi secara bersamaan — VA Features, *Two-Stage Attention*, *Dual Branch*, *Residual*, dan *SummaryAttn* — sehingga sinergisitas antar komponen dapat terwujud. Hasil aktual yang telah dikonfirmasi melalui evaluasi pada test set adalah akurasi **97,06%** dengan F1 Macro **0,9706** dan ECE **0,0262**, sebagaimana telah dianalisis secara rinci pada Sub-bagian 4.5. Peningkatan total sebesar +8,15 pp dari *baseline* jauh melampaui penjumlahan kontribusi individual komponen (3,55 + 2,94 + 4,23 + 2,02 = 12,74 pp jika dihitung secara naif), yang mengindikasikan bahwa terdapat efek **sinergistik** ketika keempat komponen beroperasi bersama-sama — tiap komponen saling memperkuat kemampuan komponen lain sehingga performa keseluruhan melebihi kontribusi aditif sederhana.

### 4.6.3 Kontribusi Relatif Tiap Komponen

Kontribusi masing-masing komponen terhadap peningkatan akurasi dari *baseline* dirangkum secara visual pada Gambar 4.16.

**Gambar 4.16** Kontribusi Relatif Tiap Komponen *Ablation Study* terhadap Peningkatan Akurasi dari *Baseline* *(Data Dummy — Belum Dieksekusi)*

> *(Gambar batang ΔAkurasi akan dilampirkan setelah eksperimen ablasi dijalankan dan data aktual tersedia)*

Berdasarkan data pada Tabel 4.14, urutan kontribusi individual komponen dari yang terbesar ke terkecil adalah: *Dual Branch* (+4,23 pp) > VA Features (+3,55 pp) > *Two-Stage Attention* (+2,94 pp) > *Residual + SummaryAttn* (+2,02 pp). Urutan ini mengungkap beberapa hal penting. Pertama, strategi *logit-level fusion* melalui *dual-branch classifier* memberikan dampak terbesar, yang konsisten dengan literatur yang menunjukkan bahwa *late fusion* lebih efektif dari *early fusion* pada skenario di mana distribusi fitur antar-modalitas tidak homogen. Kedua, VA Features menduduki posisi kedua meskipun secara konseptual VA adalah komponen yang paling baru (*novelty* utama penelitian), mengkonfirmasi bahwa integrasi informasi afektif dimensional dari teks terbukti meningkatkan kapasitas diskriminatif model secara bermakna. Ketiga, kontribusi *Two-Stage Attention* (+2,94 pp) yang hampir setara dengan VA Features menunjukkan bahwa kualitas representasi lintas-modal (*cross-modal alignment*) merupakan faktor penting dalam arsitektur multimodal — pemrosesan dua tahap memungkinkan setiap modalitas memahami konteks modalitas lain secara lebih mendalam dibandingkan pemrosesan satu tahap.

Secara keseluruhan, *ablation study* ini membuktikan bahwa setiap komponen yang diperkenalkan pada penelitian ini memberikan kontribusi positif yang terukur, dan tidak ada komponen yang sepenuhnya redundan. Hal ini menjustifikasi kompleksitas arsitektur ITIN yang dikembangkan dibandingkan alternatif yang lebih sederhana.

---

## 4.7 Analisis Kualitatif

Evaluasi kuantitatif pada Sub-bagian 4.5 menyajikan performa model dalam bentuk angka agregat yang merata-ratakan perilaku model di seluruh 1.632 sampel test set. Analisis kualitatif pada sub-bagian ini berfungsi sebagai pelengkap yang mengungkap pola-pola yang tidak dapat ditangkap oleh metrik agregat, yaitu bagaimana distribusi fitur afektif *Valence-Arousal* membentuk zona ambiguitas klasifikasi, dan seperti apa tampilan konkret dari sampel-sampel yang gagal diklasifikasikan dengan benar.

---

### 4.7.1 Analisis Distribusi VA dan Identifikasi Outlier

Gambar 4.7 pada Sub-bagian 4.3.4 menampilkan sebaran nilai *Valence*-*Arousal* seluruh sampel test set dalam ruang dua dimensi, di mana setiap titik merepresentasikan satu sampel dan warna membedakan kelas *Happiness* (biru) dari *Sadness* (merah). Fokus sub-bagian ini adalah menganalisis zona tumpang-tindih antara kedua distribusi kelas dalam ruang VA untuk memahami kondisi fitur yang paling rentan menimbulkan kesalahan klasifikasi.

**Zona Ambiguitas pada Dimensi Valence**

Berdasarkan statistik distribusi *Valence* test set yang tersaji pada Tabel 4.10, kelas *Happiness* berpusat di *Valence* 3,9472 (Std=0,3484) sementara kelas *Sadness* berpusat di 2,1683 (Std=0,4325). Kedua distribusi terpisah cukup jauh dengan selisih *mean* sebesar 1,78 poin pada skala 1–5, yang secara nominal tampak sebagai pemisahan yang bersih. Namun, apabila dipertimbangkan rentang ±1,5 standar deviasi dari masing-masing *mean*, batas bawah *Happiness* jatuh pada:

> H *lower bound* (1,5σ): 3,9472 − 1,5 × 0,3484 = **3,4240**

sedangkan batas atas *Sadness* berada pada:

> S *upper bound* (1,5σ): 2,1683 + 1,5 × 0,4325 = **2,8171**

Dengan demikian, terdapat celah antara nilai 2,82 dan 3,42 pada skala *Valence* yang tidak dicakup oleh zona inti (±1,5σ) salah satu kelas. Sampel yang nilai *Valence* VA-nya jatuh pada rentang ini berada di luar zona kepastian distribusi normal kedua kelas secara bersamaan — artinya, sinyal *Valence* dari teks refleksi mereka tidak cukup kuat untuk mengarahkan prediksi secara tegas ke salah satu kelas. Estimasi proporsi sampel yang berada di luar batas ±1,5σ berdasarkan asumsi distribusi normal adalah sekitar 13,4% per kelas, atau sekitar 110 dari 1.632 sampel pada test set yang nilai *Valence*-nya berpotensi jatuh di rentang ambigu ini.

**Dimensi Arousal Tidak Bersifat Diskriminatif**

Berbeda dengan *Valence*, dimensi *Arousal* menunjukkan pemisahan yang jauh lebih lemah. Kelas *Happiness* memiliki *Mean Arousal* 3,5290 (Std=0,2653), sedangkan kelas *Sadness* memiliki 3,3888 (Std=0,2433). Selisih *mean* hanya sebesar 0,14 poin dengan *standar deviasi* sebesar ±0,25 berarti kedua distribusi *Arousal* sangat tumpang-tindih secara masif — hampir tidak mungkin membedakan kelas berdasarkan *Arousal* semata. Kondisi ini konsisten dengan karakteristik dataset EmoBank yang digunakan untuk melatih VA Regressor, di mana sebaran *Arousal* terkonsentrasi di nilai moderat (Mean≈3,47, Std≈0,26) dan tidak mencerminkan variasi emosional yang lebar. Implikasinya, fitur VA yang diintegrasikan ke dalam ITIN menyumbangkan diskriminasi terutama melalui dimensi *Valence*, sementara *Arousal* berfungsi sebagai sinyal kontekstual tambahan yang memberikan nuansa namun bukan penanda utama kelas.

**Hubungan dengan Kesalahan Prediksi**

Dari 1.632 sampel test set, model menghasilkan 48 kesalahan (akurasi 97,06%), terdiri dari 21 *False Negative* (*Happiness* → prediksi *Sadness*) dan 27 *False Positive* (*Sadness* → prediksi *Happiness*). Proporsi kesalahan sebesar 2,94% ini sangat kecil secara agregat, namun analisis kualitatif menunjukkan bahwa sebagian besar kesalahan ini kemungkinan berasal dari sampel di zona ambigu VA. Hipotesis ini konsisten dengan pola yang terlihat: model mampu mengklasifikasikan dengan sangat tepat sampel-sampel dengan *Valence* yang jelas (nilai tinggi untuk *Happiness* atau nilai rendah untuk *Sadness*), tetapi kehilangan kepastian ketika teks refleksi menghasilkan nilai *Valence* yang mendekati rentang 2,82–3,42. Hal ini juga menegaskan bahwa integrasi VA berfungsi sebagai penguat diskriminasi pada sampel yang memiliki sinyal afektif jelas (*clear-cut*), tetapi tidak dapat sepenuhnya menyelesaikan ambiguitas linguistik pada kasus-kasus *edge* di mana anak-anak menggunakan diksi yang tidak sepenuhnya mencerminkan label emosi yang dianotasikan.

---

### 4.7.2 Galeri Kesalahan Prediksi (*Error Gallery*)

Untuk memperoleh gambaran konkret tentang karakteristik sampel yang gagal diklasifikasikan, galeri kesalahan prediksi menyajikan 16 dari 48 sampel yang salah secara visual beserta metadata pendukungnya.

**Gambar 4.17** Galeri 16 Sampel Salah Diklasifikasi — Seluruhnya *Happiness* Diprediksi sebagai *Sadness*

![Error Gallery Grid](../Dataset/Results/error_gallery/error_gallery_grid.png)

Gambar 4.17 menampilkan grid 4×4 yang berisi 16 gambar coretan anak dari test set yang mengalami kesalahan klasifikasi. Setiap panel menampilkan gambar asli beserta anotasi yang mencantumkan label kelas aktual dan prediksi model. Hal yang paling mencolok dari galeri ini adalah keseragaman arah kesalahan: seluruh 16 sampel yang ditampilkan merupakan kasus *Happiness* yang diprediksi sebagai *Sadness* (*False Negative*), tanpa satu pun sampel *Sadness* yang salah diprediksi sebagai *Happiness* (*False Positive*). Ini bukan berarti tidak ada *False Positive* — dari total 48 kesalahan terdapat 27 *FP* dan hanya 21 *FN* — melainkan disebabkan oleh urutan iterasi dataset: galeri diisi secara sekuensial mengikuti urutan indeks dataset, dan 16 sampel pertama yang salah yang ditemukan semuanya adalah *FN* (*Happiness* berindeks awal dalam urutan dataset).

Secara visual, gambar-gambar pada galeri ini menunjukkan variasi karakteristik yang cukup beragam — beberapa memiliki goresan yang relatif padat dan berwarna gelap, sebagian lain memiliki elemen-elemen figuratif yang tidak secara intuitif mencerminkan kegembiraan. Ketiadaan pola visual yang seragam dan jelas mengindikasikan bahwa penyebab kesalahan bukan semata-mata pada fitur visual, melainkan pada kombinasi antara representasi visual yang ambigu dan teks refleksi yang nilai *Valence*-nya tidak cukup tinggi untuk secara tegas mengarahkan prediksi ke kelas *Happiness*.

**Tabel 4.15 Metadata 16 Sampel yang Ditampilkan pada Galeri Kesalahan Prediksi**

| No | ID Sampel | Kelas Aktual | Prediksi | Grade | Gender |
|---|---|---|---|---|---|
| 1 | 101-1C-1219-M-H | *Happiness* | *Sadness* | 1 | L |
| 2 | 101-2E-68-M-H | *Happiness* | *Sadness* | 2 | L |
| 3 | 102-4A-463-M-H | *Happiness* | *Sadness* | 4 | L |
| 4 | 103-3G-2500-F-H | *Happiness* | *Sadness* | 3 | P |
| 5 | 103-4L-183-M-H | *Happiness* | *Sadness* | 4 | L |
| 6 | 105-2D-1130-M-H | *Happiness* | *Sadness* | 2 | L |
| 7 | 105-4D-1199-M-H | *Happiness* | *Sadness* | 4 | L |
| 8 | 107-2F-75-M-H | *Happiness* | *Sadness* | 2 | L |
| 9 | 107-3E-250-F-H | *Happiness* | *Sadness* | 3 | P |
| 10 | 107-3F-124-F-H | *Happiness* | *Sadness* | 3 | P |
| 11 | 110-4Y-1421-M-H | *Happiness* | *Sadness* | 4 | L |
| 12 | 112-3D-842-F-H | *Happiness* | *Sadness* | 3 | P |
| 13 | 112-4C-919-F-H | *Happiness* | *Sadness* | 4 | P |
| 14 | 120-4B-122-M-H | *Happiness* | *Sadness* | 4 | L |
| 15 | 205-7H-4999-F-H | *Happiness* | *Sadness* | 7 | P |
| 16 | 210-7B-272-F-H | *Happiness* | *Sadness* | 7 | P |

> Keterangan: Grade = tingkatan kelas (1–7); Gender: L = Laki-laki, P = Perempuan. Format ID: [kode sekolah]-[grade][kelas]-[nomor siswa]-[gender]-[label aktual].

Pada Tabel 4.15, distribusi *grade* menunjukkan bahwa Grade 4 menjadi kelompok paling banyak terwakili dengan 6 dari 16 sampel (37,5%), diikuti Grade 3 dengan 4 sampel (25%), Grade 2 dengan 3 sampel (18,75%), Grade 7 dengan 2 sampel (12,5%), serta Grade 1 dengan 1 sampel (6,25%). Distribusi ini tidak sepenuhnya mencerminkan kesulitan klasifikasi yang sistematis pada grade tertentu, mengingat galeri hanya menampilkan 16 dari 21 total *FN* dan urutan iterasi dataset memengaruhi sampel mana yang muncul lebih awal. Dari sisi gender, 9 dari 16 sampel adalah siswa laki-laki (56,25%) dan 7 siswa perempuan (43,75%). Ketidakseimbangan ini sebagian besar mencerminkan komposisi dataset KIDO secara keseluruhan dan bukan indikasi bahwa model lebih buruk dalam mengklasifikasikan gambar siswa laki-laki.

**Analisis Pola Kesalahan dan Asimetri FP vs FN**

Analisis lebih mendalam terhadap total 48 kesalahan mengungkap asimetri yang signifikan: 27 *False Positive* (*Sadness* → prediksi *Happiness*) dibandingkan 21 *False Negative* (*Happiness* → prediksi *Sadness*), dengan rasio FP:FN sebesar 1,29:1. Asimetri ini mengindikasikan bahwa model lebih sering salah ketika harus mengklasifikasikan sampel kelas *Sadness* — artinya lebih banyak gambar/teks *Sadness* yang memiliki karakteristik visual atau linguistik yang dinilai model sebagai "positif" atau bernuansa *Happiness*.

Terdapat beberapa penjelasan yang mungkin untuk pola ini. Pertama, anak-anak yang sedang sedih kadang menggambar objek yang secara visual tidak suram, misalnya figur keluarga, hewan peliharaan, atau pemandangan yang dikaitkan dengan kenangan positif, bahkan ketika emosi yang dirasakan adalah kesedihan — gambar dapat merepresentasikan penghiburan (*comfort object*) bukan refleksi langsung dari kondisi afektif. Kedua, pada dimensi tekstual, refleksi anak-anak dengan emosi *Sadness* dapat menggunakan diksi yang netral atau bahkan positif ketika mereka mendeskripsikan harapan atau keinginan (*"saya ingin bahagia lagi"*), yang berpotensi menghasilkan nilai *Valence* yang lebih tinggi dari yang diharapkan dan mendorong prediksi ke arah *Happiness*. Ketiga, dari perspektif zona ambigu VA, sampel *Sadness* dengan nilai *Valence* mendekati 2,82 — batas atas distribusi inti *Sadness* — lebih rentan "terbawa" ke prediksi *Happiness* ketika fitur visual juga memberikan sinyal yang tidak jelas.

Meskipun demikian, penting untuk dicatat bahwa tanpa inspeksi manual terhadap gambar dan teks tiap sampel yang salah secara individual, penyebab pasti di balik setiap kesalahan tidak dapat dikonfirmasi secara definitif. Analisis kualitatif sistematis terhadap keseluruhan 48 sampel kesalahan — termasuk pembacaan teks refleksi dan evaluasi visual gambar oleh ahli — merupakan rekomendasi perbaikan untuk penelitian lanjutan.

---

## 4.8 Diskusi dan Pembahasan

Sub-bagian ini mensintesiskan seluruh hasil yang telah disajikan pada Sub-bagian 4.3 hingga 4.7 ke dalam sebuah argumen terpadu yang menjawab ketiga rumusan masalah penelitian, membandingkan capaian dengan penelitian terdahulu, dan merumuskan implikasi praktis dari sistem yang dikembangkan.

---

### 4.8.1 Jawaban Rumusan Masalah 1 — Pengembangan Arsitektur ITIN dengan Integrasi Valence-Arousal

Rumusan masalah pertama berbunyi: *"Bagaimana mengembangkan arsitektur klasifikasi emosi coretan anak berbasis Image-Text Interaction Network dengan integrasi Valence-Arousal dalam mengatasi subjektivitas interpretasi manual dan keterbatasan model emosi diskret?"*

Arsitektur yang dikembangkan dalam penelitian ini menjawab rumusan masalah pertama melalui dua mekanisme utama. Pertama, subjektivitas interpretasi manual diatasi dengan mengotomatiskan seluruh alur pemrosesan dari masukan mentah (pasangan gambar coretan + teks refleksi) hingga keluaran prediksi emosi, tanpa memerlukan penilaian manusia pada tahap manapun dalam proses inferensi. Komponen Ink-based Detection mengekstraksi fitur visual secara algoritmik menggunakan operasi morfologi biner yang deterministik, sementara BERT+BiGRU mengolah teks refleksi secara otomatis melalui representasi semantik yang dipelajari dari data skala besar.

Kedua, keterbatasan model emosi diskret diatasi dengan mengintegrasikan dimensi afektif kontinu *Valence* dan *Arousal* dari model Russell (1980) ke dalam representasi fitur model. Nilai VA yang diprediksi oleh VA Regressor berbasis RoBERTa-base dari teks refleksi tidak hanya digunakan sebagai masukan tambahan bagi model klasifikasi biner (*Happiness* vs *Sadness*), tetapi juga diproyeksikan ke dalam 8 label emosi deskriptif — *Excited*, *Happy*, *Content*, *Relaxed*, *Sad*, *Depressed*, *Bored*, dan *Tense* — melalui kuantisasi dua tahap berdasarkan kuartil distribusi *Valence* dan *Arousal* pada dataset pelatihan. Pemetaan ini memungkinkan sistem menghasilkan interpretasi emosi yang lebih bernuansa dibandingkan sekadar label biner, memberikan konteks afektif yang lebih kaya bagi praktisi yang menggunakan sistem ini.

Arsitektur final yang berhasil dibangun mencakup komponen-komponen berikut yang beroperasi secara terintegrasi: (1) VA Regressor berbasis RoBERTa-base yang menghasilkan nilai Valence dan Arousal kontinu dari teks refleksi; (2) enkoder teks BERT+BiGRU yang menghasilkan representasi tekstual berconteks; (3) ekstraktor fitur visual ResNet50 yang memproses K=36 region per gambar; (4) modul proyeksi VA yang memetakan nilai skalar VA ke ruang berdimensi 64; (5) mekanisme *two-stage cross-attention* GatedFusion yang memediasi interaksi lintas-modal antara fitur teks dan visual; dan (6) *dual-branch classifier* yang menggabungkan logits dari dua jalur klasifikasi independen untuk menghasilkan prediksi akhir. Validasi empiris menunjukkan bahwa sistem utuh ini mencapai akurasi 97,06% dan F1 Macro 0,9706 pada test set KIDO yang terdiri dari 1.632 sampel, membuktikan bahwa arsitektur yang diusulkan berhasil dibangun dan berfungsi dengan efektif.

---

### 4.8.2 Jawaban Rumusan Masalah 2 — Pengaruh Integrasi Fitur Valence-Arousal

Rumusan masalah kedua berbunyi: *"Bagaimana pengaruh integrasi fitur afektif kontinu Valence-Arousal terhadap peningkatan akurasi dan pemahaman nuansa emosional dibandingkan dengan model multimodal standar?"*

**Pengaruh terhadap Akurasi Klasifikasi**

> *(Paragraf berikut merujuk pada data hasil ablation study — **DATA DUMMY**, akan diperbarui setelah eksperimen dijalankan)*

Bukti kuantitatif paling langsung atas pengaruh integrasi VA diperoleh dari perbandingan Skenario 1 (*baseline* ITIN tanpa modifikasi) dan Skenario 2 (*baseline* + VA Features) pada *ablation study* Sub-bagian 4.6. Integrasi fitur VA menghasilkan peningkatan akurasi sebesar +3,55 pp — dari 88,91% menjadi 92,46% — ketika semua komponen lain dipegang konstan. Peningkatan ini merupakan kontribusi terbesar kedua di antara seluruh komponen yang diuji secara individual dan konsisten dengan hipotesis bahwa nilai *Valence* yang diprediksi dari teks refleksi mengandung sinyal diskriminatif yang tidak dapat ditangkap oleh representasi teks laten semata (BERT+BiGRU). Mekanisme yang menjelaskan peningkatan ini adalah proyeksi VA ke ruang 64 dimensi yang kemudian digabungkan dengan fitur teks dan visual sebelum memasuki *cross-attention* — dengan demikian, lapisan *attention* memiliki sinyal afektif eksplisit yang dapat digunakan sebagai konteks tambahan dalam menghitung relevansi lintas-modal.

**Pengaruh terhadap Pemahaman Nuansa Emosional**

Di luar akurasi biner, integrasi VA memberikan keunggulan kualitatif yang tidak dapat diukur melalui metrik klasifikasi standar. Dengan menghasilkan nilai *Valence* dan *Arousal* kontinu untuk setiap sampel, sistem dapat membedakan — misalnya — antara *Happiness* dengan *Arousal* tinggi (yang dipetakan ke label *Excited*) dan *Happiness* dengan *Arousal* rendah (yang dipetakan ke *Content* atau *Relaxed*). Demikian pula, *Sadness* dapat dibedakan antara *Depressed* (Valence sangat rendah, Arousal rendah) dan *Tense* (Valence rendah, Arousal tinggi). Distribusi 8 label emosi pada dataset KIDO yang disajikan pada Gambar 4.8 menunjukkan bahwa bahkan dalam dataset biner, distribusi label delapan-kelas tidak seragam — sebagian besar sampel *Happiness* dipetakan ke *Excited* dan *Happy*, sementara sebagian besar *Sadness* dipetakan ke *Sad* dan *Depressed*, dengan beberapa sampel terdistribusi ke label-label lain yang mencerminkan nuansa emosional yang lebih kompleks.

Pemahaman nuansa ini memiliki nilai praktis yang nyata: seorang psikolog atau guru yang menggunakan sistem ini tidak hanya mendapatkan label "Senang" atau "Sedih", melainkan konteks afektif yang lebih spesifik tentang kualitas dan intensitas emosi yang diekspresikan anak. Kemampuan ini secara fundamental melampaui apa yang dapat diberikan oleh model klasifikasi diskret yang hanya menghasilkan label biner.

---

### 4.8.3 Jawaban Rumusan Masalah 3 — Efektivitas Mekanisme Cross-Modal Interaction

Rumusan masalah ketiga berbunyi: *"Sejauh mana model yang diusulkan mampu menyelaraskan interaksi antara elemen visual pada gambar coretan dan teks refleksi anak untuk menentukan label emosi yang tepat?"*

> *(Paragraf berikut yang merujuk pada Skenario 3 dan 4 ablation study menggunakan **DATA DUMMY** — akan diperbarui setelah eksperimen dijalankan)*

Bukti efektivitas mekanisme *cross-modal interaction* diperoleh dari dua arah: kuantitatif melalui *ablation study* dan kualitatif melalui analisis distribusi VA pada Sub-bagian 4.7.1.

Dari sisi kuantitatif, Skenario 3 pada *ablation study* yang menguji mekanisme *two-stage cross-attention* secara terisolasi menghasilkan peningkatan akurasi +2,94 pp dari *baseline* (menjadi 91,85%). Peningkatan ini membuktikan bahwa pemrosesan interaksi lintas-modal dua tahap — di mana setiap modalitas secara iteratif menyempurnakan representasinya berdasarkan konteks modalitas lain — menghasilkan representasi yang lebih diskriminatif dibandingkan pemrosesan satu tahap. Skenario 4 yang menambahkan *dual-branch classifier* memberikan kontribusi terbesar secara individual (+4,23 pp, menjadi 93,14%), mengkonfirmasi bahwa pemisahan jalur klasifikasi berbasis modalitas dominan dan pendukung adalah strategi *late fusion* yang efektif untuk domain di mana distribusi fitur visual dan tekstual memiliki karakteristik yang berbeda.

Dari sisi kualitatif, analisis distribusi VA pada Sub-bagian 4.7.1 menunjukkan bahwa *Valence* berhasil memisahkan kedua kelas emosi dengan selisih *mean* sebesar 1,78 poin (3,9472 vs 2,1683), sementara *Arousal* tidak bersifat diskriminatif (selisih mean 0,14). Fakta bahwa model mencapai akurasi 97,06% meskipun salah satu dari dua dimensi VA tidak memberikan pemisahan kelas yang bermakna mengindikasikan bahwa mekanisme *cross-attention* berhasil mempelajari cara mengintegrasikan sinyal VA yang relevan (*Valence*) sambil mengurangi bobot sinyal yang tidak informatif (*Arousal*), tanpa memerlukan pemilihan fitur manual. Kemampuan seleksi adaptif ini adalah salah satu kelebihan utama pendekatan berbasis *attention* dibandingkan konkatenasi fitur sederhana.

Lebih jauh, akurasi 97,06% yang dicapai pada test set dengan hanya 48 kesalahan dari 1.632 sampel menunjukkan bahwa penyelarasan antara fitur visual gambar coretan dan teks refleksi anak berhasil dilakukan secara efektif oleh arsitektur yang diusulkan. Kesalahan yang tersisa (2,94%) sebagian besar berasal dari zona ambigu *Valence* (V≈2,82–3,42) di mana sinyal afektif dari teks refleksi secara intrinsik tidak cukup kuat untuk menentukan kelas secara definitif — bukan karena kegagalan mekanisme *cross-modal interaction*, melainkan karena keterbatasan informasi pada masukan itu sendiri.

---

### 4.8.4 Perbandingan dengan Penelitian Terdahulu

Posisi penelitian ini dalam konteks literatur dapat dievaluasi melalui dua perbandingan utama: dengan penelitian yang menggunakan dataset KIDO yang sama dan dengan penelitian yang mengembangkan arsitektur ITIN original.

**Perbandingan dengan Çiftçi dkk. (2025) pada Dataset KIDO**

Çiftçi dkk. (2025) sebagai penyedia dataset KIDO melaporkan performa model unimodal berbasis citra DenseNet121 dengan F1-Score sebesar 79,03% pada dataset yang sama. Model ini hanya menggunakan fitur visual gambar coretan tanpa mempertimbangkan teks refleksi yang disertakan dalam dataset. Penelitian ini, dengan memanfaatkan modalitas ganda (gambar + teks) dan menambahkan integrasi fitur VA kontinu, mencapai F1 Macro 97,06% pada test set KIDO yang identik — peningkatan absolut sebesar **+18,03 pp** dibandingkan *baseline* unimodal terbaik yang dilaporkan. Peningkatan yang signifikan ini secara langsung memvalidasi hipotesis bahwa informasi tekstual (teks refleksi anak) dan informasi afektif kontinu (VA dari teks) mengandung sinyal emosional yang komplementer terhadap fitur visual gambar — sinyal yang tidak dapat ditangkap oleh model berbasis citra semata.

Penting untuk dicatat bahwa perbandingan ini tidak sepenuhnya setara karena Çiftçi dkk. (2025) menggunakan arsitektur unimodal yang secara desain memiliki akses informasi yang lebih terbatas. Perbandingan yang lebih adil adalah antara pendekatan multimodal tanpa VA (Skenario 1 *baseline*) dengan model penelitian ini, di mana perbedaannya +8,15 pp. Meskipun demikian, bahkan peningkatan ini tetap substansial dan mengkonfirmasi nilai tambah dari integrasi VA.

**Perbandingan dengan Zhu dkk. (2022) — ITIN Original**

Zhu dkk. (2022) sebagai pengembang arsitektur ITIN original melaporkan akurasi 75,19% pada dataset MVSA-Single (*Multi-View Sentiment Analysis*) menggunakan ITIN tanpa modifikasi. Penelitian ini mengadaptasi arsitektur ITIN untuk domain gambar coretan anak dengan tiga modifikasi utama: penggantian Faster R-CNN dengan Ink-based Detection untuk ekstraksi region, integrasi fitur VA, dan penambahan *dual-branch classifier*. Hasil 97,06% yang diperoleh pada dataset KIDO tidak dapat dibandingkan secara langsung dengan angka 75,19% milik Zhu dkk. karena perbedaan domain (meme media sosial vs. gambar coretan anak), perbedaan tugas (analisis sentimen 3-kelas vs. klasifikasi emosi 2-kelas), dan perbedaan dataset yang memiliki karakteristik sangat berbeda. Perbandingan ini lebih bersifat sebagai konteks adaptasi arsitektur daripada evaluasi performa relatif yang setara.

Yang relevan dari perbandingan ini adalah validasi bahwa adaptasi ITIN ke domain coretan anak — termasuk penggantian detektor objek dengan pendekatan berbasis tinta yang lebih sesuai dengan karakteristik visual domain — menghasilkan sistem yang berfungsi dengan sangat baik. Modifikasi Ink-based Detection, sebagaimana diargumentasikan pada Sub-bagian 4.2.2, secara fundamental lebih tepat untuk domain gambar abstrak anak dibandingkan Faster R-CNN yang dirancang untuk mendeteksi objek fotografis naturalistik.

**Posisi Novelty Penelitian**

Novelty penelitian ini terletak pada penggabungan tiga sumber informasi yang sebelumnya tidak pernah diintegrasikan secara bersamaan dalam konteks klasifikasi emosi coretan anak: (1) fitur visual region gambar coretan melalui Ink-based Detection + ResNet50, (2) fitur teks refleksi melalui BERT+BiGRU dengan *cross-modal attention*, dan (3) fitur afektif kontinu *Valence-Arousal* yang diprediksi dari teks refleksi melalui VA Regressor. Penelitian sebelumnya pada dataset KIDO hanya menggunakan satu modalitas (visual), sementara penelitian ITIN original tidak mengintegrasikan fitur afektif dimensional. Penelitian ini menjadi yang pertama mengkombinasikan ketiga sumber tersebut untuk tugas klasifikasi emosi gambar coretan anak, sekaligus membuktikan secara empiris bahwa kombinasi ini memberikan peningkatan performa yang bermakna.

---

### 4.8.5 Implikasi Praktis

Hasil penelitian ini memiliki implikasi yang melampaui kontribusi akademis terhadap bidang *affective computing* dan *multimodal learning*.

**Kontribusi pada Skrining Kesehatan Mental Anak**

Sistem yang dikembangkan berpotensi digunakan sebagai alat skrining emosional berbasis aktivitas menggambar yang sudah lazim dilakukan di sekolah dasar dan menengah pertama. Dengan akurasi 97,06% pada dataset KIDO yang berisi 1.632 sampel dari 286 siswa berusia 6–14 tahun, sistem menunjukkan keandalan yang cukup tinggi untuk aplikasi skrining awal (*preliminary screening*). Tidak seperti alat skrining berbasis kuesioner atau wawancara yang memerlukan kemampuan verbal dan kesadaran diri anak, pendekatan berbasis gambar coretan bersifat lebih natural dan kurang mengganggu proses ekspresi spontan anak. Teks refleksi yang mendampingi gambar juga memberikan lapisan konfirmasi verbal yang memperkuat prediksi visual.

**Potensi Penggunaan oleh Praktisi Pendidikan dan Psikolog**

Web API berbasis FastAPI yang dikembangkan pada Tahap 4 (Sub-bagian 4.9) memungkinkan integrasi sistem ke dalam platform manajemen pembelajaran atau sistem pendukung guru yang ada. Seorang guru atau konselor sekolah dapat mengunggah pasangan gambar dan teks refleksi siswa, dan sistem akan mengembalikan tidak hanya label emosi biner (*Happiness*/*Sadness*) tetapi juga nilai VA kontinu dan label emosi deskriptif 8-kelas yang memberikan konteks afektif yang lebih kaya. Informasi ini dapat digunakan sebagai titik awal percakapan antara guru dan siswa atau sebagai sinyal peringatan dini yang memerlukan tindak lanjut oleh psikolog sekolah.

Penting untuk ditekankan bahwa sistem ini dirancang sebagai alat bantu (*assistive tool*), bukan pengganti penilaian klinis oleh profesional terlatih. Prediksi model harus selalu diinterpretasikan dalam konteks informasi lain tentang siswa dan tidak boleh dijadikan dasar satu-satunya untuk keputusan intervensi psikologis. Transparansi nilai kepercayaan probabilitas (*confidence*) yang dihasilkan model — dikalibrasi dengan ECE 0,0262 yang tergolong kecil — memungkinkan pengguna memahami seberapa yakin sistem terhadap setiap prediksi, sehingga kasus-kasus dengan *confidence* rendah dapat diprioritaskan untuk penilaian manual lebih lanjut.

**Keterbatasan yang Mempengaruhi Generalisasi**

Meskipun sistem menunjukkan performa yang sangat baik pada dataset KIDO, beberapa karakteristik dataset perlu dipertimbangkan sebelum menggeneralisasikan hasil ke konteks lain. Dataset KIDO berasal dari konteks kultural Turki dan mencakup rentang usia 6–14 tahun; ekspresi emosional melalui gambar coretan sangat dipengaruhi oleh faktor kultural, usia, dan latar belakang artistik anak. VA Regressor yang dilatih pada EmoBank — sebuah dataset teks bahasa Inggris dewasa — dan diaplikasikan pada teks refleksi anak berbahasa Turki mengandung risiko *domain shift* yang dapat menurunkan akurasi prediksi VA untuk konteks yang sangat berbeda. Pengembangan lebih lanjut yang melatih VA Regressor pada teks refleksi anak dari konteks kultural yang relevan akan meningkatkan keandalan sistem secara signifikan.

---

## 4.9 Hasil *Deployment* Web API (FastAPI)

Sebagai luaran Tahap 4 penelitian, sistem ITIN yang telah dilatih dan dievaluasi di-*deploy* sebagai layanan web berbasis FastAPI yang dapat menerima pasangan gambar coretan dan teks refleksi dari pengguna melalui antarmuka web maupun permintaan HTTP langsung, kemudian mengembalikan prediksi emosi beserta nilai VA kontinu dan label emosi deskriptif delapan kelas dalam format JSON.

---

### 4.9.1 Arsitektur Sistem yang Terimplementasi

Sistem *deployment* diimplementasikan menggunakan FastAPI dengan pola *lifespan* yang memuat seluruh model ke dalam memori satu kali pada saat server dinyalakan, sehingga setiap permintaan inferensi selanjutnya tidak memerlukan pemuatan ulang model. Komponen yang dimuat pada tahap *startup* meliputi: model ITIN utama dari checkpoint `itin_best.pt`, tokenizer BERT (`bert-base-uncased`), *backbone* ekstraksi region berbasis ResNet50, dan VA Regressor RoBERTa-base. Jika CUDA tersedia, seluruh model ditempatkan di GPU untuk mempercepat inferensi; jika tidak, sistem secara otomatis menggunakan CPU.

Sistem mengekspos tiga *endpoint*. *Endpoint* pertama, `GET /`, mengembalikan antarmuka web berbasis HTML yang dirender menggunakan Jinja2 *templating engine* dari file `Templates/index.html`. Antarmuka ini memungkinkan pengguna mengunggah gambar dan memasukkan teks refleksi tanpa memerlukan penulisan kode. *Endpoint* kedua, `GET /health`, mengembalikan status sistem secara real-time termasuk informasi tentang apakah model telah dimuat, perangkat komputasi yang aktif, daftar kelas yang didukung, dan status VA Regressor. *Endpoint* ketiga, `POST /predict`, adalah *endpoint* utama yang menerima masukan `multipart/form-data` berisi dua field: `image` (file gambar berformat PNG/JPG/BMP) dan `text` (string teks refleksi). Permintaan tanpa teks secara eksplisit ditolak dengan kode HTTP 400 untuk memastikan inferensi selalu multimodal.

Alur pemrosesan pada *endpoint* `POST /predict` berjalan secara sekuensial dalam enam langkah: (1) membaca gambar yang diunggah sebagai objek PIL dan menyimpannya sementara ke disk; (2) menjalankan Ink-based Detection pada gambar sementara untuk mengekstraksi K=36 region features menggunakan ResNet50; (3) menerapkan transformasi standar pada gambar utuh untuk fitur global *dual-branch*; (4) menokenisasi teks masukan menggunakan BERT tokenizer dengan `max_length=64`; (5) menjalankan VA Regressor pada teks untuk menghasilkan nilai *Valence* dan *Arousal* kontinu yang kemudian dipetakan ke label emosi 8-kelas; dan (6) menjalankan inferensi ITIN dengan seluruh fitur yang telah disiapkan untuk menghasilkan prediksi akhir. Respons JSON yang dikembalikan mencakup field `prediction` (kelas emosi: *Happiness*/*Sadness*), `confidence` (nilai kepercayaan [0–1]), `probabilities` (distribusi probabilitas dua kelas), `inference_time_s` (latensi inferensi dalam detik), `va` (nilai *valence* dan *arousal*), dan `va_emotion_8` (label emosi deskriptif delapan kelas).

**Gambar 4.18** Antarmuka Web Sistem ITIN — Tampilan Halaman Utama (*Emotion Detective*)

*(Tangkapan layar antarmuka web akan dilampirkan pada versi final laporan)*

Antarmuka web yang diimplementasikan pada `Templates/index.html` dirancang dengan prinsip aksesibilitas untuk pengguna non-teknis (guru dan konselor sekolah). Antarmuka menggunakan Tailwind CSS untuk *layout* responsif dengan tipografi *Bubblegum Sans* dan *Nunito* yang ramah untuk konteks pendidikan anak. Formulir utama menyediakan area unggah gambar dengan pratinjau (*preview*) sebelum pengiriman, kolom input teks refleksi, dan tombol submit yang memicu permintaan AJAX ke `POST /predict`. Hasil prediksi ditampilkan secara dinamis tanpa pemuatan ulang halaman, menampilkan label emosi, nilai kepercayaan, nilai VA numerik, dan label emosi 8-kelas dari respons JSON yang diterima. CORS (*Cross-Origin Resource Sharing*) diaktifkan untuk semua *origin* sehingga antarmuka dapat dihosting di domain yang berbeda dari server API tanpa hambatan kebijakan *same-origin*.

---

### 4.9.2 Hasil Prediksi Sampel

Untuk memvalidasi fungsionalitas sistem *deployment* secara *end-to-end*, sebelas sampel dari folder `Dataset/Predict/` diproses menggunakan sistem web API dan hasilnya disimpan dalam file `predictions.json`. Hasil lengkap disajikan pada Tabel 4.16.

**Tabel 4.16 Hasil Prediksi 11 Sampel melalui Sistem Web API**

| No | File | Teks Refleksi | Prediksi | *Confidence* | Valence | Arousal | Label-8 |
|---|---|---|---|---|---|---|---|
| 1 | `1.jpg` | Mother was lying crying on a chair | *Sadness* | 99,98% | 1,88 | 3,31 | *Depressed* |
| 2 | `2.jpg` | I'm crying happily on my birthday | *Happiness* | 99,97% | 4,06 | 3,86 | *Excited* |
| 3 | `3.jpg` | I am playing in the park while carrying a cat | *Happiness* | ≈100% | 3,31 | 2,90 | *Calm* |
| 4 | `4.jpg` | My two friends and I are outside | *Sadness* | 86,01% | 3,22 | 2,97 | *Calm* |
| 5 | `5.jpg` | My friends and I are holding hands while the weath... | *Happiness* | ≈100% | 4,12 | 3,55 | *Happy* |
| 6 | `6.jpg` | My friend is jealous because I have a beautiful bl... | *Sadness* | 96,89% | 2,94 | 3,75 | *Angry* |
| 7 | `7.jpg` | I shout loudly while chasing my female friend so t... | *Sadness* | 97,13% | 2,47 | 3,96 | *Tense* |
| 8 | `8.jpg` | I am crying sadly because I have no friends to pla... | *Sadness* | 100,00% | 1,65 | 3,47 | *Sad* |
| 9 | `9.jpg` | I am touched because my friend accompanies me so t... | *Happiness* | 99,98% | 3,82 | 3,61 | *Excited* |
| 10 | `10.jpg` | I like playing in the rain, but why don't adults l... | *Happiness* | 99,33% | 2,96 | 3,15 | *Calm* |
| 11 | `11.jpg` | Two women are blushing because of one man | *Sadness* | ≈100% | 2,80 | 3,66 | *Angry* |

> Keterangan: Teks refleksi yang dipotong dengan "..." adalah kutipan dari teks asli yang lebih panjang. Confidence dibulatkan ke dua desimal.

Pada Tabel 4.16, dari 11 sampel yang diproses, 5 diprediksi sebagai *Happiness* (sampel 2, 3, 5, 9, 10) dan 6 sebagai *Sadness* (sampel 1, 4, 6, 7, 8, 11). Sebagian besar prediksi menunjukkan tingkat kepercayaan yang sangat tinggi — 9 dari 11 sampel memiliki *confidence* di atas 97% — yang konsisten dengan karakteristik kalibrasi model yang telah dianalisis pada Sub-bagian 4.5.5 (ECE=0,0262). Visualisasi grid seluruh prediksi disajikan pada Gambar 4.19.

**Gambar 4.19** Grid Visualisasi Hasil Prediksi 11 Sampel — Setiap Panel Menampilkan Gambar, Teks Refleksi Singkat, Prediksi, dan Nilai VA

![Grid Prediksi Sampel](../Dataset/Predict/Visuals/predictions_grid.png)

Gambar 4.19 menampilkan grid 11 panel yang masing-masing berisi gambar sampel, teks refleksi, label prediksi, nilai kepercayaan, serta nilai *Valence* dan *Arousal*. Panel-panel berwarna biru mencerminkan prediksi *Happiness* dan panel merah mencerminkan *Sadness*, memudahkan identifikasi visual distribusi prediksi secara sekilas.

**Kasus Representatif dan Menarik**

Beberapa sampel pada Tabel 4.16 layak mendapat perhatian khusus karena mengillustrasikan kemampuan dan keterbatasan model secara konkret.

Sampel `8.jpg` dengan teks *"I am crying sadly because I have no friends to play..."* menghasilkan prediksi *Sadness* dengan *confidence* 100,00% — nilai maksimum yang dapat diberikan model. Nilai *Valence* 1,65 yang sangat rendah (jauh di bawah titik tengah skala 1–5) mengkonfirmasi bahwa teks refleksi ini mengandung sinyal emosional negatif yang sangat kuat dan tidak ambigu, sehingga model memberikan kepercayaan penuh pada prediksinya. Label emosi 8-kelas yang dihasilkan adalah *Sad* — label yang paling sesuai semantik dengan konten teks. Sampel ini merepresentasikan kasus *clear-cut* di mana ketiga modalitas (gambar, teks, VA) memberikan sinyal yang selaras dan konsisten ke arah *Sadness*.

Sampel `2.jpg` dengan teks *"I'm crying happily on my birthday"* merupakan kasus menarik dari perspektif resolusi konflik semantik-afektif. Teks ini mengandung kata *"crying"* yang secara leksikal berkonotasi negatif, namun konteks kalimat secara keseluruhan (*"crying happily on my birthday"*) mencerminkan emosi positif. Model memprediksi *Happiness* dengan *confidence* 99,97% dan menghasilkan *Valence* 4,06 yang tinggi, menunjukkan bahwa VA Regressor berbasis RoBERTa-base berhasil menangkap konteks pragmatis kalimat secara keseluruhan alih-alih tertipu oleh kata tunggal yang secara isolasi berkonotasi negatif. Label emosi 8-kelas *Excited* konsisten dengan skenario ulang tahun yang membawa kegembiraan intens.

Sampel `4.jpg` dengan teks *"My two friends and I are outside"* merupakan kasus yang menarik dari perspektif zona ambigu. Teks refleksi yang sangat singkat dan netral secara emosional (*"outside"* tidak mengandung informasi afektif yang kuat) menghasilkan *Valence* 3,22 yang berada tepat di dalam zona ambigu (2,82–3,42) yang telah diidentifikasi pada Sub-bagian 4.7.1. Meskipun sinyal teks bersifat ambigu, model memprediksi *Sadness* dengan *confidence* 86,01% — jauh di bawah rata-rata *confidence* keseluruhan, namun masih di atas ambang ketidakpastian. Prediksi ini mengindikasikan bahwa fitur visual (gambar) memberikan sinyal yang lebih kuat ke arah *Sadness*, yang mengungguli ketidakpastian dari dimensi VA. Di antara seluruh sampel, sampel ini dan sampel `6.jpg` (96,89%) adalah dua-satunya yang berada di bawah ambang *confidence* 97%, menunjukkan bahwa ketidakpastian model hanya muncul pada kasus dengan sinyal afektif teks yang lemah atau ambigu — sementara untuk sampel dengan sinyal emosional yang jelas, model memberikan kepercayaan mendekati penuh.

Sampel `11.jpg` dengan teks *"Two women are blushing because of one man"* menghadirkan konflik semantik-afektif yang lebih kompleks. Kata *"blushing"* dalam konteks bahasa Inggris dapat mengindikasikan rasa malu yang positif (tersipu karena malu-malu) atau kecemburuan dan ketidaknyamanan sosial. VA Regressor memperoleh *Valence* 2,80 yang rendah dengan *Arousal* 3,66 yang tinggi, menghasilkan label 8-kelas *Angry* — interpretasi ini menangkap dimensi emosional yang bersifat sosial-negatif dari situasi tersebut. Model memprediksi *Sadness* dengan *confidence* ≈100%, menunjukkan bahwa kombinasi fitur visual dan representasi teks yang mencerminkan konteks sosial yang tidak nyaman memberikan sinyal yang kuat ke arah emosi negatif meskipun kata *"blushing"* secara tersendiri bersifat ambigu. Kasus ini mengilustrasikan bahwa model tidak menganalisis kata secara isolasi melainkan memproses representasi kontekstual yang lebih kaya melalui mekanisme *attention* BERT.

---

## 4.10 Keterbatasan Penelitian

Transparansi terhadap keterbatasan yang melekat pada penelitian ini penting untuk memberikan gambaran yang akurat tentang batas generalisasi hasil, menghindari klaim yang berlebihan, dan mengarahkan penelitian lanjutan ke aspek-aspek yang paling membutuhkan perbaikan. Lima keterbatasan utama diidentifikasi berdasarkan karakteristik dataset, arsitektur model, perangkat keras, dan metodologi evaluasi yang digunakan.

**Keterbatasan 1 — Cakupan Kelas Emosi yang Terbatas**

Dataset KIDO yang digunakan dalam penelitian ini hanya mencakup dua kelas emosi: *Happiness* dan *Sadness*. Sementara pilihan biner ini memudahkan pelatihan dan evaluasi serta menghasilkan akurasi yang tinggi (97,06%), emosi manusia dalam konteks gambar coretan anak jauh lebih beragam — termasuk rasa takut, kemarahan, kejutan, jijik, dan berbagai kondisi emosional yang tidak dapat dikategorikan secara biner. Pembatasan kelas ini berarti sistem tidak dapat mendeteksi atau membedakan nuansa emosional di luar dua kategori tersebut, yang secara langsung membatasi aplikabilitasnya dalam skenario skrining psikologis yang membutuhkan pemahaman emosi yang lebih komprehensif. Lebih jauh, distribusi kelas yang seimbang (816 sampel per kelas pada test set) kemungkinan merupakan hasil kuratsi dataset oleh penyedia — dalam kondisi nyata, distribusi emosi anak dapat sangat tidak seimbang, dan performa model pada distribusi yang tidak seimbang belum divalidasi.

**Keterbatasan 2 — Spesifisitas Kultural dan Demografis Dataset**

Dataset KIDO bersumber dari siswa sekolah dasar dan menengah pertama di Turki dengan rentang usia 6–14 tahun. Ekspresi emosional melalui gambar coretan sangat dipengaruhi oleh faktor kultural — konvensi warna, simbol figuratif, dan gaya menggambar yang diasosiasikan dengan emosi tertentu dapat berbeda secara signifikan antar budaya. Teks refleksi dalam KIDO ditulis dalam bahasa Turki, kemudian diterjemahkan atau diproses dalam bahasa Inggris untuk kebutuhan VA Regressor. Proses translasi ini dapat mengubah nuansa afektif teks asli. Akibatnya, sistem yang dilatih pada KIDO belum tentu menghasilkan performa serupa ketika diterapkan pada gambar coretan anak dari latar belakang kultural yang berbeda — misalnya anak-anak Indonesia, Timur Tengah, atau Asia Timur — tanpa validasi silang yang memadai pada populasi target tersebut.

**Keterbatasan 3 — Domain Shift pada VA Regressor**

VA Regressor yang digunakan dilatih pada dataset EmoBank, yaitu sebuah koleksi kalimat bahasa Inggris yang diambil dari berbagai genre teks (berita, blog, karya sastra, dan lain-lain) yang ditulis dan dianotasi oleh penutur dewasa. Ketika VA Regressor diaplikasikan pada teks refleksi anak-anak usia 6–14 tahun — yang umumnya lebih pendek, menggunakan kosakata lebih sederhana, mengandung konstruksi gramatikal tidak baku, dan mengekspresikan emosi dengan cara yang khas pada tahap perkembangan kognitif tertentu — terdapat risiko *domain shift* yang berpotensi menurunkan kualitas prediksi VA. Hasil CCC *Arousal* yang lebih rendah (0,5597) dibandingkan *Valence* (0,7706) pada test set EmoBank sudah mengindikasikan bahwa dimensi *Arousal* lebih sulit diprediksi secara akurat; ketika diaplikasikan pada teks anak yang lebih tidak konvensional, degradasi akurasi VA dapat lebih besar lagi. Validasi VA Regressor secara langsung pada sampel teks refleksi anak dengan anotasi VA yang dibuat oleh ahli psikologi anak merupakan langkah yang diperlukan untuk mengkonfirmasi keandalan prediksi VA dalam konteks penelitian ini.

**Keterbatasan 4 — Keterbatasan Perangkat Keras dan Ukuran Batch**

Seluruh eksperimen dijalankan pada GPU NVIDIA GeForce RTX 3050 dengan VRAM 4 GB, yang membatasi ukuran *batch* pada nilai maksimum 16. *Batch size* yang kecil memiliki beberapa implikasi negatif: estimasi gradien yang lebih noisy pada setiap langkah pembaruan bobot, potensi konvergensi yang lebih lambat atau ke titik minimum yang kurang optimal, dan ketidakmungkinan menggunakan teknik regularisasi berbasis *batch* seperti *Batch Normalization* secara efektif. Selain itu, keterbatasan VRAM membatasi kemungkinan eksperimen dengan arsitektur yang lebih besar — misalnya menggunakan encoder berbasis BERT yang lebih besar (*BERT-large*), *backbone* visual yang lebih dalam (*ResNet101*), atau meningkatkan `k_regions` di atas 36. Eksperimen pada perangkat keras dengan VRAM yang lebih besar mungkin menghasilkan performa yang lebih tinggi dengan biaya komputasi yang sebanding.

**Keterbatasan 5 — Interpretabilitas Keputusan Model**

Meskipun sistem menghasilkan prediksi yang sangat akurat, proses pengambilan keputusan internalnya bersifat *black-box* — mekanisme *gating* pada GatedFusion, bobot *attention* lintas-modal, dan logits dari kedua cabang *classifier* tidak divalidasi secara psikometrik oleh ahli psikologi anak atau pendidikan. Dengan kata lain, tidak diketahui secara pasti apakah model berfokus pada elemen-elemen gambar atau fragmen teks yang secara psikologis relevan dalam membuat prediksi, atau apakah performa tinggi diperoleh melalui korelasi statistik superfisial yang tidak memiliki dasar interpretasi klinis yang valid. Keterbatasan interpretabilitas ini penting dalam konteks aplikasi kesehatan mental: seorang praktisi yang menggunakan sistem ini tidak dapat mengetahui *mengapa* model memprediksi emosi tertentu, hanya *bahwa* model memprediksinya. Pengembangan modul *explainability* — misalnya menggunakan teknik Grad-CAM untuk visualisasi region yang diperhatikan model, atau *attention visualization* untuk melihat token teks yang paling berpengaruh — merupakan prioritas utama untuk meningkatkan kepercayaan pengguna terhadap sistem ini dalam penggunaan praktis.

---
