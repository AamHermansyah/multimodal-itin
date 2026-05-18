# BAB 2
# LANDASAN TEORI

---

## 2.1 Dasar Teori

### Emosi

Emosi didefinisikan sebagai respons kompleks yang dipicu oleh peristiwa stimulus, baik yang bersifat eksternal maupun internal, setelah melalui proses evaluasi terhadap signifikansinya bagi individu (Scherer, 2005). Sebagai kondisi afektif yang muncul secara spontan emosi tidak hanya merefleksikan reaksi terhadap pengalaman internal dan eksternal tetapi juga berperan signifikan dalam membentuk persepsi serta pola interaksi sosial individu. Khusus pada anak-anak, ekspresi emosional sering kali termanifestasi melalui media nonverbal, salah satunya adalah coretan visual yang mampu menyediakan jendela untuk melihat dunia representasi mereka (Cherney dkk., 2006). Hal ini menjadikan aktivitas menggambar sebagai instrumen krusial dalam mengidentifikasi dan memahami kondisi psikologis anak secara lebih mendalam karena gambar diyakini dapat mengungkap perasaan mereka sebagaimana tercermin dalam representasi pengalaman yang mereka miliki (Cherney dkk., 2006).

Dalam ranah *affective computing*, representasi emosi secara komputasional umumnya terbagi ke dalam dua pendekatan utama salah satunya adalah model kategoris atau diskret. Pendekatan ini berakar pada teori emosi dasar yang diusulkan oleh Ekman (1992) yang memandang emosi sebagai sejumlah kondisi mental yang terpisah dan berbeda satu sama lain (*discrete*). Menurut pandangan ini, setiap emosi dasar memiliki karakteristik unik yang berevolusi karena nilai adaptifnya dalam menangani berbagai tugas kehidupan yang mendasar (*fundamental life-tasks*). Model ini mengklasifikasikan emosi ke dalam kategori spesifik seperti *anger, fear, sadness, enjoyment, disgust,* dan *surprise*. Meskipun unggul dalam hal simplisitas interpretasi dan efisiensi proses anotasi data, model diskret sering kali dianggap memiliki keterbatasan dalam menangkap gradasi emosional yang halus karena memperlakukan setiap kategori sebagai unit yang terpisah secara tegas.

Pendekatan kedua adalah model dimensional (kontinu) yang memetakan emosi dalam sebuah ruang bipolar dua dimensi yang saling berkaitan secara sistematis. Salah satu model yang paling representatif adalah *Russell's Circumplex Model of Affect* yang menempatkan konsep-konsep afektif dalam susunan lingkaran di dalam ruang dua dimensi (Boateng dkk., 2022). Model ini membagi emosi ke dalam dua sumbu utama yaitu dimensi horizontal yang merepresentasikan kesenangan-ketidaksenangan yang berkorespondensi dengan *valence* dan dimensi vertikal yang merepresentasikan tingkat gairah atau aktivitas. Keunggulan utama pendekatan ini terletak pada kemampuannya dalam menangkap variasi emosional yang halus karena setiap kata emosi dianggap mewakili rentang perasaan yang dapat saling tumpang tindih tanpa batas pemisah yang kaku. Alih-alih mengelompokkan emosi pada sumbu tertentu, istilah-istilah emosi tersebar secara kontinu di sepanjang ruang afektif tersebut. Penelitian ini secara strategis mengadopsi kedua pendekatan tersebut secara komplementer di mana klasifikasi utama tetap menggunakan label diskret (*Happiness* dan *Sadness*) namun diperkaya dengan fitur dimensional VA supaya menghasilkan representasi emosi yang lebih beragam dan informatif.

### *Russell's Circumplex Model of Affect*

Boateng dkk. (2022) mengimplementasikan konsep dari *Russell's Circumplex Model of Affect* yang memetakan emosi manusia ke dalam dimensi *Valence* dan *Arousal*. Pendekatan dimensional ini memandang emosi sebagai titik koordinat dalam ruang afektif di mana *valence* merepresentasikan kualitas perasaan dan *arousal* merepresentasikan tingkat aktivasi psikologis. Hal ini memungkinkan representasi emosi yang melampaui pelabelan kategorikal kaku, memberikan fleksibilitas lebih dalam mengidentifikasi kondisi mental subjek.

[GAMBAR 2.1]

**Gambar 2.1 Russell's Circumplex Model of Affect (Boateng dkk., 2022)**

Gambar 2.1 menunjukkan distribusi emosi dalam empat kuadran Kartesius berdasarkan nilai ambang dimensi tersebut. Sebagai contoh, emosi *angry* dan *depressed* dikelompokkan dalam domain valensi negatif dengan tingkat *arousal* yang kontras sedangkan *relaxed* dan *excited* berada dalam domain valensi positif (Boateng dkk., 2022). Penggunaan koordinat dua dimensi ini memfasilitasi pendeteksian nuansa emosional yang bersifat kontinu dan dinamis. Dengan demikian, sistem dapat mengenali perubahan emosi yang bersifat halus, sebuah kemampuan yang sulit dicapai jika hanya mengandalkan model klasifikasi sederhana.

Model ini memungkinkan representasi emosi yang lebih variatif dibandingkan kategori diskret karena setiap kondisi afektif dapat diposisikan pada koordinat spesifik dalam ruang dua dimensi. Secara praktis, hasil prediksi VA tersebut dapat diimplementasikan sebagai fitur pendukung untuk memperkuat akurasi pada keputusan klasifikasi utama dengan cara menangkap hubungan rumit antara kedua representasi tersebut serta mengeksploitasi informasi bersama untuk generalisasi yang lebih baik (Bautista & Shin, 2025).

### Gambar Coretan Anak

Sebagai media ekspresi non-invasif, gambar atau coretan anak secara konsisten berfungsi sebagai jendela yang sensitif untuk memahami aspek afeksi, kognisi, serta lingkungan yang dialami oleh subjek (Al Saadi, 2025). Secara teknis, emosi yang terkandung dalam gambar dapat diidentifikasi melalui sejumlah karakteristik visual yang menonjol seperti ukuran dan warna yang ditemukan secara sistematis berdasarkan valensi karakterisasi afektif (positif atau negatif) pada objek yang digambar (Burkitt dkk., 2009).

[GAMBAR 2.2]

**Gambar 2.2 Sampel Gambar Coretan Anak dan Teks Refleksinya**

Integrasi antara media visual dan refleksi tekstual merupakan pendekatan krusial dalam memahami emosi anak, mengingat penggunaan warna dalam gambar tidak secara konsisten merefleksikan muatan afektif karena sangat dipengaruhi oleh preferensi warna pribadi anak terlepas dari konten emosional yang digambarkan (Crawford dkk., 2012). Gambar 2.2 merupakan contoh gambar gambar hasil coretan anak beserta teks refleksi yang berisi pemikiran orisinal anak mengenai kondisi emosional mereka seperti kebahagiaan dan kesedihan (Çiftçi dkk., 2025).

Meskipun dataset gambar coretan anak seperti KIDO dikembangkan dalam konteks budaya tertentu, relevansinya lintas budaya dapat diargumentasikan berdasarkan bukti empiris bahwa objek-objek visual yang muncul dalam gambar anak bersifat universal. Penelitian lintas budaya menunjukkan bahwa anak-anak dari berbagai latar belakang secara konsisten menggambar kategori objek yang serupa, yaitu elemen alam seperti pohon, bunga, dan matahari, serta objek buatan manusia seperti rumah dan kendaraan, terlepas dari perbedaan budaya asal mereka (Restoy dkk., 2022). Hal ini sejalan dengan teori tahap perkembangan seni Lowenfeld yang menyatakan bahwa anak-anak di seluruh dunia mengembangkan visual schema yang distandardisasi untuk merepresentasikan objek-objek yang berulang dalam lingkungan mereka sebagai bagian dari tahapan kognitif yang berlaku universal. Validasi lintas budaya terhadap teori tersebut dalam konteks Indonesia secara khusus menunjukkan bahwa pola perkembangan artistik anak-anak di sekolah dasar Indonesia selaras dengan pola perkembangan yang telah mapan tersebut (Sudanayasa dkk., 2026). Dengan demikian, dataset yang dikembangkan di satu negara tetap dapat merepresentasikan kosakata visual universal anak, sehingga relevan untuk diaplikasikan dalam penelitian di Indonesia.

Analisis otomatis pada coretan anak menghadapi tantangan spesifik yang membedakannya dari domain pengenalan citra konvensional. Pertama, berbeda dengan dataset umum seperti ImageNet yang berisi objek nyata, karya visual anak terutama pada tahap coretan sering kali bersifat abstrak dan tidak merepresentasikan objek secara literal. Tingkat abstraksi ini mempersulit arsitektur CNN standar sebagai alat digital meskipun mampu melakukan kuantifikasi fitur dalam skala besar, sering kali kehilangan nuansa atau konteks penting dalam interpretasinya (Al Saadi, 2025). Terakhir, terdapat ketergantungan makna yang kuat terhadap konteks naratif atau perspektif verbal anak untuk mengidentifikasi emosi dan indikator kesejahteraan anak secara akurat, karena suara anak merupakan sumber informasi terbaik bagi penilaian kesehatan dan kesejahteraan mereka sendiri (Moula dkk., 2021).

### ResNet (*Residual Network*)

ResNet (He dkk., 2016) memperkenalkan inovasi berupa *residual learning* yang memungkinkan pelatihan jaringan saraf dengan kedalaman yang sangat ekstrim. Konsep inti dari arsitektur ini adalah *skip connection* yang secara matematis didefinisikan pada Persamaan (1) berikut (He dkk., 2016):

$$y = F(x) + x \tag{1}$$

Persamaan (1) menunjukkan bahwa *output* dari sebuah blok residual merupakan hasil penjumlahan antara transformasi yang dipelajari *F(x)* dengan input asli $x$. Mekanisme ini memfasilitasi aliran gradien secara langsung melalui jaringan tanpa mengalami degradasi yang signifikan. Maka dari itu, ResNet mampu mengatasi kendala *vanishing gradient* yang umumnya menjadi hambatan utama pada arsitektur CNN konvensional dengan lapisan yang sangat dalam.

[GAMBAR 2.3]

**Gambar 2.3 Arsitektur ResNet 50 (Karim dkk., 2022)**

Gambar 2.3 merupakan arsitektur ResNet50 salah satu varian dari model ResNet yang digunakan sebagai proses klasifikasi citra. Karim dkk. (2022) menjelaskan bahwa ResNet merupakan jaringan saraf residual yang dirancang untuk mengatasi masalah *vanishing gradient* pada jaringan yang sangat dalam melalui mekanisme *skip connection*, yaitu dengan meneruskan informasi dari lapisan sebelumnya ke lapisan berikutnya tanpa perubahan data. Dalam implementasinya, model ResNet50 pada penelitian tersebut dikonfigurasi dengan tujuh lapisan awal yang dibuat *non-trainable* sedangkan lapisan berikutnya dibuat *trainable*. Konfigurasi tersebut menunjukkan bahwa ResNet50 dimanfaatkan sebagai arsitektur yang efektif dan praktis untuk tugas klasifikasi citra karena mampu mempertahankan performa pada jaringan yang lebih dalam.

### Deteksi Region Berbasis Tinta (*Ink-Based Region Detection*)

Deteksi *region* berbasis tinta merupakan teknik prapemrosesan yang berfokus pada pemisahan goresan tinta dari piksel latar belakang untuk mengidentifikasi wilayah penarik (*region of interest*/ROI) secara akurat. Teknik ini sangat krusial dalam analisis gambar coretan anak yang sering kali didominasi oleh ruang kosong (*white space*), abstrak, dan pola goresan yang tidak beraturan (Lee & Yoo, 2025). Dengan mengidentifikasi area spesifik tempat tinta menempel seperti pada Gambar 2.4, model dapat menghindari pemrosesan informasi yang tidak relevan, sehingga fitur wilayah yang dihasilkan untuk mekanisme perhatian silang-modal (*cross-modal attention*) menjadi lebih padat makna dan objektif dalam merepresentasikan emosi subjek.

[GAMBAR 2.4]

**Gambar 2.4 Sampel implementasi ink-based region (Mahadevkar dkk., 2024)**

Mahadevkar dkk. (2024) menyebutkan tahapan utama dalam pendekatan deteksi berbasis tinta ini meliputi:

a. Grayscale dan Binarisasi

Transformasi citra ke skala abu-abu yang dilanjutkan dengan binarisasi menggunakan metode *thresholding* (seperti *Otsu* atau *Adaptive*) untuk menonjolkan piksel tinta terhadap latar belakang secara kontras.

b. Operasi Morfologi

Penggunaan elemen matematis melalui proses dilasi (*dilation*) untuk menyambungkan garis tinta yang terputus serta erosi (*erosion*) untuk menghilangkan derau (*noise*) supaya membentuk kelompok goresan utama sebagai satu entitas wilayah.

c. Ekstraksi Kontur

Penerapan algoritma topologis untuk melacak batas antara piksel tinta dan latar belakang dalam menemukan kurva tertutup berkelanjutan yang dapat merepresentasikan goresan signifikan.

d. Pembentukan *Bounding Box*

Pembuatan kotak pembatas terkecil yang membungkus setiap kontur untuk dijadikan masukan spasial bersifat *fine-grained* dalam arsitektur CNN. Gambar 2.4 memperlihatkan bagaimana proses tersebut dapat menjamin model supaya hanya berfokus pada representasi visual dari tarikan tinta saja.

Setelah keempat tahap di atas dijalankan dan seluruh *bounding box* terbentuk, tahap selanjutnya adalah memberikan skor kuantitatif pada setiap region kandidat untuk menentukan prioritasnya. Region yang terlalu kecil terlebih dahulu difilter berdasarkan ambang batas area minimum, kemudian region yang tersisa diberi skor menggunakan Persamaan kombinasi berbobot sebagai berikut:

$$S_{r} = \alpha \cdot R_{ink} + (1 - \alpha) \cdot min(1.0,\ R_{area} \times \beta) \tag{2}$$

Pada Persamaan (2), $S_{r}$ adalah skor akhir region, $R_{ink}$ adalah *ink ratio* yaitu rasio jumlah piksel tinta terhadap total piksel dalam bounding box yang merepresentasikan kepadatan goresan tinta, dan $R_{area}$ adalah *relative area* yaitu rasio luas bounding box terhadap luas keseluruhan gambar yang merepresentasikan proporsi ukuran region. Parameter $\alpha$ adalah bobot untuk komponen ink ratio yang memberikan prioritas lebih besar pada kepadatan goresan, sedangkan $\beta$ adalah faktor penskalaan yang berfungsi menormalisasi nilai relative area agar berada pada rentang yang sebanding dengan ink ratio. Fungsi $min(1.0,X)$ memastikan komponen area tidak melebihi batas atas 1.0. Pendekatan ini menjamin model hanya berfokus pada representasi visual yang memuat tarikan *ink* aktual sehingga fitur region yang disalurkan ke dalam mekanisme *cross-modal attention* bernilai jauh lebih padat makna dan objektif secara representasi emosional.

### BERT (*Bidirectional Encoder Representations from Transformers*)

BERT (*Bidirectional Encoder Representations from Transformers*) yang diperkenalkan oleh Devlin dkk. (2019) merupakan model bahasa berbasis arsitektur Transformer yang memanfaatkan konteks dua arah (*bidirectional*) dalam pemrosesan teks. Siklus pengembangan BERT terdiri dari dua fase krusial yaitu *pre-training* dan *fine-tuning* seperti yang terlihat di Gambar 2.5.

[GAMBAR 2.5]

**Gambar 2.5 Cara Kerja BERT (Devlin dkk., 2019)**

Selama fase *pre-training* pada korpus data berskala besar, model ini menjalankan tugas *Masked Language Model* (MLM) untuk memprediksi token tersembunyi serta *Next Sentence Prediction* (NSP) untuk memahami koherensi antar-kalimat. Setelah melalui tahap tersebut, BERT dapat diadaptasi (*fine-tune*) untuk berbagai tugas spesifik seperti klasifikasi teks. Sun dkk. (2019) menegaskan bahwa BERT merupakan model representasi berbasis *fine-tuning* yang mencapai hasil *state-of-the-art* pada berbagai tugas NLP, serta menunjukkan potensi besar dari pendekatan *fine-tuning* untuk klasifikasi teks.

Arsitektur dasar pada kedua fase tersebut tetap sama dan perbedaannya terutama terletak pada lapisan output, sementara seluruh parameter turut disesuaikan pada tahap *fine-tuning*. Dalam skema ini, token [CLS] digunakan sebagai simbol khusus di awal input, sedangkan [SEP] berfungsi sebagai token pemisah antarbagian teks.

#### BERT-base Uncased

BERT-base Uncased merupakan konfigurasi standar dari arsitektur BERT yang terdiri dari 12 lapisan enkoder (*Transformer blocks*), 768 unit tersembunyi (*hidden units*), dan 12 *self-attention heads* dengan total parameter mencapai 110 juta (Devlin dkk., 2019). Istilah *"uncased"* merujuk pada tahap pra-pemrosesan teks di mana seluruh karakter diubah menjadi huruf kecil atau *lowercase* dan tanda aksen (diakritik) dihapus sebelum proses tokenisasi dilakukan. Pendekatan ini sangat efektif untuk menangani korpus teks yang memiliki variasi penggunaan huruf kapital yang tidak beraturan, seperti pada teks refleksi atau deskripsi yang ditulis oleh anak-anak.

#### RoBERTa (*Robustly Optimized BERT Approach*)

RoBERTa (*Robustly Optimized BERT Approach*) yang dikembangkan oleh Liu dkk. (2019) merupakan varian BERT yang telah dioptimasi secara menyeluruh untuk meningkatkan kualitas representasi bahasa. Berbeda dengan arsitektur aslinya, RoBERTa dilatih dengan durasi yang lebih lama serta ukuran *batch* (*batch size*) yang lebih besar dalam menjamin stabilitas proses optimasi.

[GAMBAR 2.6]

**Gambar 2.6 Arsitektur RoBERTa (Huang dkk., 2021)**

Gambar 2.6 menunjukkan arsitektur RoBERTa yang digunakan sebagai model klasifikasi berbasis *Transformer*. Pada arsitektur ini, teks masukan terlebih dahulu diproses menggunakan *pre-trained* RoBERTaFastTokenizer kemudian hasil tokenisasi yang telah melalui tahap *citation re-insertion* dimasukkan ke dalam beberapa Transformer block untuk membentuk representasi kontekstual. Selanjutnya, keluaran dari lapisan akhir diteruskan ke rangkaian *dropout*, linear, dan *tanh activation* untuk menghasilkan vektor akhir lalu dipetakan melalui softmax menjadi probabilitas keluaran.

Inovasi utamanya terletak pada penghapusan tugas *Next Sentence Prediction* (NSP) serta penerapan strategi *dynamic masking* yang memvariasikan pola *masking* pada setiap *epoch* pelatihan (Liu dkk., 2019). Dengan memanfaatkan korpus data yang lebih besar serta optimasi proses pre-training, RoBERTa terbukti mampu mengungguli BERT pada berbagai metrik evaluasi seperti *accuracy*, *precision*, *recall*, dan *F1-score* dalam tugas NLP (Fahmi dkk., 2025).

### *Gated Recurrent Unit* (GRU)

*Gated Recurrent Unit* (GRU) merupakan varian dari *Recurrent Neural Network* (RNN) yang diperkenalkan oleh Cho dkk. (2014). Arsitektur ini memanfaatkan dua mekanisme gerbang, yaitu *reset gate* $(r_t)$ dan *update gate* $(z_t)$, yang secara adaptif mengatur aliran informasi pada unit tersembunyi sehingga model dapat menentukan informasi mana yang perlu dipertahankan atau diabaikan saat memproses data sekuensial. Alur perhitungan pada sel GRU didefinisikan melalui rangkaian Persamaan berikut (Cho dkk., 2014):

$$z_t^j = \sigma(W_z x_t + U_z h_{t-1})^j \tag{3}$$

$$r_t^j = \sigma(W_r x_t + U_r h_{t-1})^j \tag{4}$$

$$\tilde{h}_t^j = \tanh(W x_t + U(r_t \odot h_{t-1}))^j \tag{5}$$

$$h_t^j = (1 - z_t^j) h_{t-1}^j + z_t^j \tilde{h}_t^j \tag{6}$$

Pada Persamaan (3) hingga (6), $x_t$ merepresentasikan input pada waktu ke-$t$, sedangkan $h_{t-1}^j$ merupakan hidden state dari langkah waktu sebelumnya. Simbol $\sigma$ menunjukkan fungsi aktivasi sigmoid yang menghasilkan nilai pada rentang 0 hingga 1 sehingga dapat digunakan sebagai mekanisme pengatur (*gating mechanism*). Sementara itu, fungsi $\tanh$ merupakan fungsi aktivasi hiperbolik tangen yang menghasilkan nilai pada rentang -1 hingga 1 untuk membentuk *candidate hidden state* $(\tilde{h}_t^j)$.

Matriks $W_z$, $W_r$, dan $W$ serta $U_z$, $U_r$, dan $U$ merupakan parameter bobot (weight matrices) yang dipelajari selama proses pelatihan model, masing masing untuk menangani input saat ini $(x_t)$ dan *hidden state* sebelumnya $(h_{t-1}^j)$. Operator $\odot$ menyatakan perkalian elemen per elemen (*element-wise multiplication*), sedangkan superskrip $j$ menunjukkan unit ke-$j$ pada lapisan tersebut.

Berdasarkan Persamaan tersebut, *update gate* $(z_t)$ menentukan seberapa besar informasi dari *hidden state* sebelumnya yang akan dipertahankan pada langkah waktu berikutnya. Sementara itu, *reset gate* $(r_t)$ mengontrol seberapa banyak informasi masa lalu yang digunakan ketika menghitung *candidate hidden state*. Dengan mekanisme ini, GRU mampu menangkap dependensi jangka panjang dalam data sekuens secara lebih efisien. Dibandingkan dengan *Long Short-Term Memory* (LSTM), arsitektur GRU memiliki jumlah gerbang yang lebih sedikit sehingga parameter yang digunakan lebih sedikit dan proses pelatihan menjadi lebih efisien namun tetap mampu memberikan performa yang sebanding pada berbagai tugas pemodelan sekuens (Chung dkk., 2014).

#### Bidirectional Gated Recurrent Unit (BiGRU)

Berbeda dengan GRU standar yang hanya memproses informasi secara kronologis, BiGRU mengadopsi konsep pemrosesan dua arah seperti yang telah diimplementasikan oleh Yu dkk. (2019) dimana BiGRU bertujuan untuk menangkap konteks masa lalu dan masa depan secara simultan melalui dua lapisan tersembunyi (*forward* dan *backward*) yang bekerja terpisah. Proses penghitungan *hidden state* pada BiGRU dirumuskan sebagai Persamaan berikut (Yu dkk., 2019):

$$h_t^{fwd} = \text{GRU}(x_t, h_{t-1}^{fwd}) \tag{7}$$

$$h_t^{bwd} = \text{GRU}(x_t, h_{t+1}^{bwd}) \tag{8}$$

$$H_t = \sigma(h_t^{fwd} \oplus h_t^{bwd}) \tag{9}$$

Berdasarkan Persamaan (7) hingga (9), $x_t$ merupakan vektor masukan pada langkah waktu $t$. Simbol $\oplus$ melambangkan operasi konkatenasi yang menggabungkan *hidden state* dari lapisan maju $h_t^{fwd}$ dan lapisan mundur $h_t^{bwd}$. Hasil penggabungan yaitu $H_t$ memberikan representasi fitur sekuensial yang lebih kaya karena mengandung pemahaman konteks terhadap kata-kata yang mendahului maupun yang mengikutinya.

Kemampuan BiGRU sangat krusial karena memungkinkan anotasi setiap kata untuk merangkum tidak hanya kata-kata yang mendahului tetapi juga kata-kata yang mengikutinya sehingga informasi dari konteks masa depan dapat ditangkap secara simultan (Bahdanau dkk., 2016). Hal ini mencegah risiko hilangnya informasi penting yang sering kali baru muncul pada bagian akhir kalimat, terutama pada kalimat yang panjang.

### Mekanisme *Attention*

Mekanisme *attention* telah menjadi komponen krusial dalam model pemodelan urutan karena mampu menghubungkan ketergantungan antar elemen tanpa terbatasi oleh jarak dalam urutan input maupun output (Vaswani dkk., 2023). Melalui mekanisme ini, model dapat secara dinamis memberikan bobot kepentingan yang berbeda pada setiap bagian dari data masukan, sehingga fitur yang paling relevan dapat diberikan perhatian lebih besar.

#### *Self-Attention*

*Self-attention* atau sering disebut sebagai *scaled dot-product attention* memungkinkan model untuk menghitung hubungan antar elemen dalam suatu urutan. Dalam mekanisme ini, setiap input diproyeksikan menjadi tiga representasi vektor yaitu *Query* (Q), *Key* (K), dan *Value* (V). Secara matematis mekanisme *attention* dirumuskan menggunakan Persamaan berikut (Wang dkk., 2020):

$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V \tag{10}$$

Berdasarkan Persamaan (10), skor atensi diperoleh dari hasil perkalian titik (*dot-product*) antara $Q$ dan $K$ yang kemudian dinormalisasi dengan akar kuadrat dari dimensi kunci ($\sqrt{d_k}$) untuk menjaga stabilitas gradien. Fungsi *softmax* digunakan untuk menghasilkan bobot probabilitas yang menentukan seberapa besar kontribusi setiap elemen terhadap representasi akhir.

Mekanisme ini berbeda dengan *additive attention* yang menghitung fungsi kompatibilitas menggunakan jaringan *feed-forward* dengan satu lapisan tersembunyi. Meskipun keduanya memiliki kompleksitas teoretis yang serupa, *dot-product attention* lebih cepat serta lebih efisien dalam penggunaan memori karena dapat diimplementasikan menggunakan operasi perkalian matriks yang telah dioptimalkan (Vaswani dkk., 2023). Hal ini memungkinkan model untuk memahami hubungan antara kata sifat dan kata benda dalam satu kalimat refleksi anak meskipun keduanya terpisah jarak yang jauh.

#### *Cross-Modal Attention*

*Cross-modal attention* merupakan pengembangan dari konsep atensi yang digunakan khusus untuk menyelaraskan informasi dari dua modalitas yang berbeda, dalam hal ini adalah fitur visual dari gambar coretan dan fitur tekstual dari narasi anak. Mekanisme ini memiliki kemampuan untuk mempelajari relevansi yang mendalam (*fine-grained relevance*) di antara modalitas yang berbeda tersebut (Chen dkk., 2021). Berbeda dengan *self-attention*, pada mekanisme ini vektor *Query* biasanya berasal dari satu modalitas (misalnya teks) sementara *Key* dan *Value* berasal dari modalitas lainnya, seperti fitur pada level regional gambar (Zheng dkk., 2022).

[GAMBAR 2.7]

**Gambar 2.7 Cara Kerja Cross-Modal Attention (Zheng dkk., 2022)**

Penerapan *cross-modal attention* yang divisualisasikan pada Gambar 2.7 memungkinkan model untuk melakukan pencarian relasional antara dua domain data yang berbeda. Mekanisme ini mengevaluasi relevansi fitur visual dari gambar terhadap fitur semantik dari teks secara dinamis sehingga informasi yang saling mendukung dapat diberikan bobot lebih besar. Proses penyelarasan (*alignment*) ini sangat penting untuk mengatasi ambiguitas interpretasi misalnya sebuah coretan abstrak dapat dipahami maknanya secara lebih akurat berkat informasi kontekstual dari refleksi anak. Maka dari itu, *cross-modal attention* dapat berfungsi sebagai komponen inti yang mengoptimalkan kualitas fusi multimodal yang menghasilkan output fitur dengan kedalaman informasi jauh melampaui metode penggabungan fitur konvensional.

### *Multimodal Learning*

Berdasarkan taksonomi yang dikemukakan oleh Baltrušaitis dkk. (2018), *multimodal learning* bertujuan untuk membangun model yang mampu memproses dan menghubungkan informasi dari berbagai modalitas. Pendekatan ini dapat memberikan peluang dalam menangkap korelasi antar-modalitas supaya memperoleh pemahaman yang lebih mendalam terhadap informasi dunia nyata yang kompleks.

[GAMBAR 2.8]

**Gambar 2.8 Kerangka Kerja Multimodal Learning (Wei dkk., 2024)**

Gambar 2.8 memperlihatkan bahwa keberhasilan paradigma ini tidak hanya ditentukan oleh ketersediaan data tetapi pada strategi fusi yang mampu menyatukan karakter modalitas yang beragam. Kelebihannya, tahap fusi juga bisa dirancang secara fleksibel sehingga tidak bergantung pada satu strategi fusi tertentu melainkan mampu mengakomodasi berbagai metode penggabungan fitur dari yang sederhana hingga yang kompleks untuk menghasilkan representasi multimodal yang optimal (Wei dkk., 2024).

**Tabel 2.1 Strategi Fusi Multimodal Baltrušaitis dkk. (2018)**

| **Strategi Fusi** | **Deskripsi** | **Kelebihan** | **Kelemahan** |
|---|---|---|---|
| *Early Fusion* | Integrasi fitur setelah ekstraksi (konkatenasi) | Menangkap korelasi fitur tingkat rendah (low-level) | Sulit menangani data yang sangat heterogen |
| *Late Fusion* | Integrasi setelah keputusan unimodal dibuat | Fleksibilitas model dalam ketahan terhadap data hilang | Mengabaikan interaksi fitur tingkat rendah |
| *Hybrid Fusion* | Gabungan early fusion dan prediktor unimodal | Mengeksploitasi keuntungan kedua metode sebelumnya | Arsitektur lebih kompleks dan biaya komputasi tinggi |

Tabel 2.1 memberikan gambaran mengenai adanya *trade-off* antara kedalaman interaksi fitur dan efisiensi model dalam sistem multimodal. Pendekatan *early fusion* diunggulkan karena kemampuannya dalam menangkap hubungan antar-modalitas sejak dini secara mendalam, meski hal ini berdampak pada beban komputasi yang lebih berat akibat kalkulasi dimensi data yang kompleks. Di sisi lain, *late fusion* menawarkan proses eksekusi yang lebih ringan dan praktis karena integrasi hanya dilakukan pada tahap akhir keputusan. Namun strategi ini cukup berisiko dalam melewatkan detail hubungan antar-modalitas yang halus dan spesifik. Untuk menyeimbangkan kedua aspek tersebut, skema fusi hibrida (*hybrid fusion*) muncul sebagai alternatif untuk menjaga interaksi fitur tetap kuat sekaligus mempertahankan efisiensi sistem melalui integrasi bertahap.

#### *Weighted Logit Fusion*

Dalam konteks klasifikasi multimodal berbasis dua cabang (*dual-branch*), salah satu pendekatan *late fusion* pada level keputusan yang umum digunakan adalah *weighted logit fusion*. Teknik ini menggabungkan output *logits* dari masing-masing cabang modalitas dengan bobot tertentu sebelum dikenakan fungsi aktivasi akhir (misalnya *softmax*). Secara matematis *weighted logit fusion* dirumuskan sebagai Persamaan berikut (Ye, 2025):

$$logits_{final} = w_A \cdot logits_A + w_B \cdot logits_B \tag{11}$$

Pada Persamaan (11), $logits_A$ dan $logits_B$ adalah vektor *logits* dari masing-masing cabang klasifikasi sedangkan $w_A$ dan $w_B$ adalah parameter bobot yang menentukan kontribusi relatif setiap cabang terhadap keputusan akhir dengan syarat $w_A + w_B = 1$. Pendekatan ini memberikan fleksibilitas untuk mengatur prioritas modalitas yang dianggap lebih dominan dalam konteks tugas tertentu. Sebagai contoh, pada tugas klasifikasi emosi yang sangat bergantung pada informasi visual, bobot cabang visual dapat ditetapkan lebih besar dibandingkan cabang tekstual. Keunggulan *weighted logit fusion* dibandingkan dengan *concatenation* sederhana terletak pada kemampuannya untuk mempertahankan ruang keputusan masing-masing cabang secara independen, sehingga noise dari satu modalitas tidak langsung mendominasi keputusan akhir (Baltrušaitis dkk., 2018).

### *Image-Text Interaction Network* (ITIN)

*Image-Text Interaction Network* merupakan arsitektur jaringan saraf dalam berbasis multimodal yang dirancang khusus untuk mengeksplorasi hubungan antara wilayah afektif pada gambar dan kata-kata yang relevan dalam teks. Berbeda dengan metode multimodal konvensional yang hanya menggabungkan fitur global, ITIN berfokus pada penyelarasan (*alignment*) tingkat halus antara fragmen lokal dari kedua modalitas tersebut untuk mengeksplorasi interaksi lintas-modal pada tingkat yang lebih detail (Zhu dkk., 2022). Sebagai contoh, Zhu dkk. (2022) telah mengembangkan kerangka kerja ITIN yang terdiri dari beberapa komponen utama sebagai berikut:

a. Ekstraksi Fitur Regional dan Tekstual

ITIN menggunakan *Faster* R-CNN yang telah dilatih sebelumnya pada dataset Visual Genomes untuk mendeteksi wilayah gambar dan mengekstraksi representasi fiturnya. Pada modalitas teks, setiap kata disematkan menggunakan BERT-Base dan kemudian diproses melalui *Bidirectional Gated Recurrent Unit* (Bi-GRU) untuk merangkum informasi konteks dalam kalimat tersebut.

b. *Cross-modal Alignment Module*

Modul ini bertujuan untuk menyelaraskan wilayah gambar dan kata-kata dalam kalimat pada ruang penyematan atau *embedding space*. Berdasarkan mekanisme *cross-modal attention*, modul ini mengamati kata-kata dalam kalimat terhadap setiap wilayah gambar untuk menemukan informasi tekstual yang paling sesuai untuk setiap wilayah.

c. *Adaptive Cross-modal Gating Module*

Mengingat tidak semua pasangan wilayah-kata yang dipelajari selaras dengan sempurna, ITIN memperkenalkan *soft gate* untuk mengontrol intensitas fusi fitur secara adaptif. Gerbang ini akan memberikan nilai tinggi untuk memanfaatkan pasangan yang selaras dengan baik, atau nilai rendah untuk menyaring informasi negatif dari pasangan yang tidak selaras.

d. Integrasi Informasi Konteks

Selain interaksi lokal, ITIN juga mengintegrasikan fitur konteks individu dari masing-masing modalitas karena objek atau kata yang sama dapat membangkitkan emosi berbeda dalam konteks yang berbeda. Fitur konteks visual diekstraksi menggunakan ResNet18, sementara fitur konteks tekstual dihasilkan melalui rata-rata representasi kata dalam kalimat.

[GAMBAR 2.9]

**Gambar 2.9 Kerangka Kerja ITIN (Zhu dkk., 2022)**

Gambar 2.9 mengilustrasikan kerangka kerja menyeluruh dari arsitektur ITIN yang membagi proses pengolahan data menjadi beberapa tahapan sistematis. Proses dimulai dengan ekstraksi fitur secara simultan, di mana gambar diproses melalui Faster R-CNN dan teks melalui lapisan *Word Embedding* serta BiGRU. Komponen inti berupa *Cross-modal Alignment Module* dan *Cross-modal Gating Module* bekerja berurutan untuk menangkap interaksi antara fragmen lokal dan memutuskan seberapa banyak informasi interaktif yang harus diteruskan melalui nilai gerbang. Secara paralel jaringan juga mengekstraksi fitur konteks visual dan tekstual global untuk digabungkan dengan fitur penyelarasan lokal. Seluruh representasi fitur terintegrasi ini kemudian diumpankan ke dalam beberapa lapisan *multilayer perceptron* dan diakhiri dengan klasifikasi *softmax* untuk memprediksi label sentimen akhir, seperti positif, netral, atau negatif.

### *Valence-Arousal Regression*

Berbeda dengan pendekatan klasifikasi diskret yang terbatas pada label emosi kategorikal, regresi *Valence-Arousal* (VA) dirancang untuk memprediksi nilai dalam spektrum kontinu yang memungkinkan representasi emosi secara lebih bervariasi. Pendekatan dimensional ini menawarkan cara yang lebih bernuansa untuk membedakan berbagai emosi yang direpresentasikan dalam ruang numerik kontinu, di mana urutan teks dipetakan ke dalam koordinat dua dimensi VA (Mendes & Martins, 2023).

Secara teoretis, sebuah model regresi VA berbasis *transformer* umumnya terdiri dari sebuah *language encoder* primer yang dipadukan dengan *regression head*. Mekanisme kerja teoretis dari sistem regresi ini mencakup beberapa tahapan sistematis sebagai berikut:

a. Proses Tokenisasi

Merupakan tahap awal untuk mengubah masukan teks mentah menjadi representasi numerik dan pemetaan perhatian (*attention mask*) agar dapat diproses oleh arsitektur saraf.

b. Ekstraksi Fitur Kontekstual

Tahapan ini memanfaatkan lapisan *self-attention* untuk mengekstraksi informasi semantik dan hubungan antar kata dalam sebuah kalimat supaya menghasilkan ringkasan representasi yang lengkap.

c. Proyeksi Ruang Kontinu

Fitur semantik yang telah diekstraksi kemudian dipetakan melalui lapisan linier yang berfungsi mentransformasikan dimensi vektor tersembunyi ke dalam ruang dua dimensi.

d. Kuantifikasi Skor Dimensi

Tahap akhir menghasilkan keluaran berupa prediksi nilai numerik yang merepresentasikan intensitas emosi pada sumbu *Valence* dan *Arousal*, di mana standar skala yang umum digunakan merujuk pada konvensi dataset internasional seperti EmoBank.

Penggunaan regresi VA dalam pemodelan emosi memberikan keunggulan dalam menangkap hubungan rumit antara representasi teks dan intensitas perasaan, sehingga menghasilkan generalisasi yang lebih baik dibandingkan pendekatan kategorikal sederhana.

### Metrik Evaluasi

Evaluasi kinerja pemodelan secara empiris dapat diukur menggunakan beberapa metrik standar dalam bidang *machine learning* (Sokolova & Lapalme, 2009). Pada riset multimodal, evaluasi disesuaikan dengan jenis objektif fungsional dari masing-masing lapisan keluaran seperti klasifikasi, regresi, dan keandalan probabilitas.

#### Metrik Klasifikasi

**Tabel 2.2 Metrik Evaluasi Klasifikasi**

| **Metrik** | **Persamaan** | **Deskripsi** |
|---|---|---|
| *Accuracy* | $\frac{TP + TN}{TP + TN + FP + FN}$ | Persentase jumlah tebakan model yang tepat dari keseluruhan data uji |
| *Precision* | $\frac{TP}{TP + FP}$ | Ketepatan prediksi positif |
| *Recall* | $\frac{TP}{TP + FN}$ | Sensitivitas deteksi |
| F1-*Score* | $2 \cdot \frac{P \cdot R}{P + R}$ | Rata-rata harmonik *precision* dan *recall* |

Keterangan:
- TP (*True Positive*): Jumlah data yang sebenarnya positif dan diprediksi positif oleh model
- TN (*True Negative*): Jumlah data yang sebenarnya negatif dan diprediksi negatif oleh model
- FP (*False Positive*): Jumlah data yang sebenarnya negatif tetapi diprediksi positif oleh model
- FN (*False Negative*): Jumlah data yang sebenarnya positif tetapi diprediksi negatif oleh model
- P (*Precision*): Tingkat ketepatan model dalam memprediksi kelas positif
- R (*Recall*): Kemampuan model dalam menemukan seluruh data positif

Tabel 2.2 merupakan metrik klasifikasi yang dipilih untuk memberi gambaran yang berimbang dimana nilai dari *precision*, *recall*, dan F1-score akan diperlukan untuk membaca keseimbangan akurasi prediksi model pada tiap-tiap kelas emosi tanpa bergantung mutlak ke skala akurasi agregat (Sokolova & Lapalme, 2009). Secara keseluruhan, presisi gabungan mendeteksi kecenderungan apakah model memihak *false positive* maupun *false negative* dibandingkan tebakan aslinya.

Selain metrik evaluasi di atas, tugas klasifikasi emosi diskret juga memerlukan fungsi loss yang sesuai untuk mengoptimasi distribusi probabilitas kelas selama pelatihan. *Cross-Entropy Loss* merupakan fungsi loss standar untuk tugas klasifikasi yang mengukur ketidaksesuaian antara distribusi probabilitas prediksi model dan distribusi target sebenarnya. Secara sederhana *Cross-Entropy Loss* untuk klasifikasi multi-kelas atau *Categorical Cross-Entropy* didefinisikan sebagai Persamaan berikut (Zhu dkk., 2022):

$$L_{CE} = -\sum_{c=1}^{C} y_c \log(\hat{y}_c) \tag{12}$$

Persamaan (12) tersebut menghitung penalti berdasarkan seberapa jauh distribusi probabilitas prediksi menyimpang dari label target. Di mana $C$ adalah jumlah kelas dan $y_c$ adalah label kebenaran aktual (*ground truth*) biner yang bernilai 1 untuk kelas target dan 0 untuk kelas lainnya, serta $\hat{y}_c$ adalah probabilitas prediksi model untuk kelas $c$ yang diperoleh melalui fungsi *softmax* atas *logits*. Karena $y_c$ hanya bernilai 1 pada satu kelas target ($c^*$), formula ini secara efektif menghitung $-\log(\hat{y}_{c^*})$ sehingga memberikan penalti yang semakin besar ketika model memprediksi probabilitas rendah untuk kelas yang benar. *Categorical Cross-Entropy* sangat cocok jika digunakan dalam kasus klasifikasi gambar dan analisis sentimen. Berdasarkan penelitian Li (2025) keunggulan utama dari *Cross-Entropy Loss* ini adalah kemampuannya dalam mencapai tingkat konvergensi yang lebih cepat dibandingkan fungsi loss lainnya serta memberikan akurasi yang lebih tinggi dan kemampuan generalisasi yang lebih kuat pada berbagai skenario validasi maupun ketika dilakukan pengujian.

#### Metrik Regresi

Untuk komponen pemodelan nilai afektif kontinu seperti regresor *Valence* dan *Arousal*, parameter model mengandalkan perbandingan prediksi menggunakan pendekatan fungsi jarak. Indikator metrik yang digunakan mencakup jarak galat numerik absah atau *Mean Squared Error* (MSE) dan koefisien keselarasan atau *Concordance Correlation Coefficient* (CCC). Perhitungan Mean Squared Error dapat didefinisikan sebagai berikut (Al Qohar dkk., 2025):

$$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 \tag{13}$$

Persamaan (13) mendefinisikan perhitungan *Mean Squared Error* (MSE) yang mengukur rata-rata kuadrat selisih antara nilai aktual ($y_i$) dan nilai prediksi ($\hat{y}_i$) untuk mengevaluasi besarnya galat pada model regresi. Selanjutnya, pengukuran keselarasan antara dua variabel tersebut dilakukan melalui Persamaan berikut (Shoer & Erzin, 2025):

$$\rho_c = \frac{2\rho\sigma_x\sigma_y}{\sigma_x^2 + \sigma_y^2 + (\mu_x - \mu_y)^2} \tag{14}$$

Keterangan:
- $\rho_c$: *Concordance Correlation Coefficient* (rentang -1 hingga 1)
- $\rho$: Koefisien korelasi Pearson antara nilai prediksi dan nilai aktual
- $\sigma_x$: Standar deviasi dari distribusi nilai prediksi
- $\sigma_y$: Standar deviasi dari distribusi nilai aktual
- $\mu_x$: Rata-rata (*mean*) dari nilai prediksi
- $\mu_y$: Rata-rata (*mean*) dari nilai aktual

Persamaan (14) mendefinisikan *Concordance Correlation Coefficient* (CCC) yang menggabungkan aspek korelasi dan pergeseran nilai dalam satu metrik tunggal. Operasi pada pembilang $2\rho\sigma_x\sigma_y$ merepresentasikan kovarians yang disesuaikan, sementara penyebutnya menggabungkan jumlah varians kedua distribusi $(\sigma_x^2 + \sigma_y^2)$ dengan kuadrat selisih rata-rata $(\mu_x - \mu_y)^2$ sebagai komponen penalti untuk ketidakakuratan (bias). Kombinasi eksponensial di antara keduanya menegaskan optimasi fungsi agar mampu mendeteksi arah korelasi pergerakan variasi distribusinya. Persamaan ini merinci *Concordance Correlation Coefficient* (CCC) yang mengevaluasi derajat kesepakatan antara hasil prediksi model dengan referensi *ground truth* melalui integrasi komponen presisi dan akurasi dalam satu metrik tunggal (Hutson & Yu, 2021).

Selain MSE dan CCC, indikator metrik lainnya yang digunakan yaitu *Root Mean Squared Error* (RMSE) untuk memberikan gambaran galat dalam skala unit yang sama dengan data asli karena RMSE didefinisikan sebagai akar kuadrat dari MSE. RMSE didefinisikan sebagai akar kuadrat dari rata-rata selisih kuadrat antara nilai aktual ($y_i$) dan nilai prediksi ($\hat{y}_i$). Persamaan (15) berikut merinci perhitungan RMSE (Galvão dkk., 2021):

$$RMSE = \sqrt{MSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2} \tag{15}$$

Penggunaan RMSE sangat krusial dalam analisis afektif karena metrik ini memberikan penalti yang lebih besar terhadap *outlier* (galat yang besar) namun tetap menghasilkan nilai yang lebih intuitif untuk diinterpretasikan dibandingkan MSE.

#### Metrik Kalibrasi

Untuk melengkapi evaluasi performa model, kemampuan probabilitas prediksi klasifikasi diukur juga menggunakan skor *Expected Calibration Error* (ECE) (Guo dkk., 2017).

$$ECE = \sum_{m=1}^{M}\frac{|B_m|}{n}|acc(B_m) - conf(B_m)| \tag{16}$$

Persamaan (16) mendefinisikan perhitungan ECE melalui beberapa tahapan operasi yang sistematis (Guo dkk., 2017). Tahap pertama yaitu seluruh sampel data dikelompokkan ke dalam $M$ buah interval atau *bins* berdasarkan tingkat kepercayaan prediksinya. Tahap kedua adalah dilakukan penghitungan selisih absolut antara akurasi rata-rata $(acc(B_m))$ dan skor kepercayaan rata-rata $(conf(B_m))$ pada setiap interval tersebut untuk melihat kesenjangan kalibrasinya. Tahap terakhir adalah selisih tersebut dikalikan dengan bobot proporsional jumlah sampel dalam *bin* tersebut $\frac{|B_m|}{n}$ sebelum akhirnya dijumlahkan secara keseluruhan.

Berdasarkan pada Persamaan (16), perhitungan ECE berfokus pada pengukuran deviasi absolut antara rata-rata skor kepercayaan (*confidence score*) dengan akurasi aktual yang dihasilkan oleh model. Metrik ini sangat penting untuk memastikan seberapa yakin model dalam memprediksi suatu kelas emosi benar-benar merepresentasikan akurasi sebenarnya di dunia nyata.

### *Deployment* Model dan Antarmuka *Web*

Untuk menjembatani model *machine learning* yang telah dilatih dengan pengguna akhir secara interaktif, diperlukan sebuah antarmuka yang efisien. Pada pengembangan aplikasi *deep learning* modern, pendekatan *deployment* yang umum direalisasikan adalah menggunakan aplikasi berbasis web dengan arsitektur *client-server*. Berikut adalah komponen utama dalam menjembatani model dengan pengguna secara langsung:

a. *FastAPI*

*FastAPI* adalah kerangka kerja web (*web framework*) yang mutakhir dan berkinerja tinggi untuk membangun *Application Programming Interface* (API) dengan Python, berdasarkan standardisasi *type hints*. *FastAPI* dikembangkan di atas ASGI (*Asynchronous Server Gateway Interface*) melalui *server* Uvicorn. Konfigurasi asinkron ini menyediakan kecepatan interaksi *request-response* tingkat tinggi tanpa memblokir fungsi (*non-blocking*), menjadikannya kerangka pilihan yang ideal untuk *model serving* dalam pipeline kecerdasan buatan, terutama untuk pemrosesan inferensi fitur kompleks seperti multimodal.

b. *Templating Engine (Jinja2)*

Fungsionalitas visualisasi antarmuka dalam FastAPI direalisasikan untuk pengguna (*frontend*) melalui integrasi *Server-Side Rendering* (SSR) menggunakan *Jinja2*. *Jinja2* adalah *templating engine* Python yang memungkinkan injeksi langsung nilai variabel respons dari *backend server* misalnya skor prediksi model maupun nilai *Valence-Arousal* ke struktur statis dari dokumen HTML antarmuka. Pemanfaatan *engine* dinamis ini memastikan arsitektur website terpisah antara beban logika prediksi sentimen dan lapisan visual, meminimalisir redundansi dalam integrasi sistem web.

---

## 2.2 *State of the Art*

Berbagai peneliti telah memanfaatkan pendekatan *deep learning* untuk pengenalan emosi dan analisis sentimen multimodal khususnya dengan mengintegrasikan modalitas gambar, teks, audio, maupun sinyal fisiologis. Penelitian-penelitian tersebut menggali berbagai aspek mulai dari pengembangan dataset emosi dimensi *Valence-Arousal*, desain arsitektur jaringan interaksi image-text seperti DINN dan ITIN, strategi fusi multimodal, hingga analisis emosi pada gambar coretan anak menggunakan dataset KIDO. Perbedaan fokus penelitian, modalitas yang digunakan, serta metode yang diterapkan menunjukkan keragaman pendekatan dalam menyelesaikan permasalahan pengenalan emosi secara komputasional. Berikut Tabel 2.3 adalah ringkasan penelitian-penelitian terkait yang menjadi rujukan dalam penelitian ini.

**Tabel 2.3 *State of The Art***

**1. Zhu dkk. (2022)** — *Multimodal Sentiment Analysis With Image-Text Interaction Network*

- **Objek:** Analisis sentimen multimodal pada pasangan gambar-teks dari media sosial Twitter, dengan klasifikasi tiga kelas sentimen (positive, neutral, negative), menggunakan dataset MVSA-Single (4.511 pasangan) dan MVSA-Multiple (17.024 pasangan).
- **Algoritma:** *Image-Text Interaction Network (ITIN)* dengan tiga komponen utama yaitu (1) *Cross-modal Alignment Module* yang menggunakan Faster R-CNN (ResNet-101, pra-latih pada Visual Genome) untuk deteksi region gambar dan BERT-Base + Bidirectional GRU untuk encoding kata, dengan region-word affinity matrix untuk alignment lintas modalitas, (2) *Cross-modal Gating Module* berbasis soft gate untuk menyeleksi pasangan region-word yang relevan secara adaptif, dan (3) integrasi konteks visual (ResNet18) dan konteks tekstual (rata-rata word embedding) dengan parameter penyeimbang lambda (lambda = 0,2). Optimisasi menggunakan Adam dengan cross-entropy loss.
- **Hasil:** Pada MVSA-Single: akurasi 75,19% dan F1-score 74,97%. Pada MVSA-Multiple: akurasi 73,52% dan F1-score 73,49%. ITIN melampaui model baseline terbaik (MVAN) sebesar 2,21% akurasi pada MVSA-Single dan 1,16% pada MVSA-Multiple, membuktikan efektivitas alignment region-word tingkat halus disertai mekanisme gating adaptif.
- **Kekurangan:** Interaksi tingkat halus (fine-level) menunjukkan efek terbatas ketika teks tidak secara langsung mendeskripsikan region afektif gambar. Dalam kasus tersebut prediksi bergantung sepenuhnya pada representasi konteks individual. Arsitektur ITIN juga terfokus pada alignment lokal (region-word) tanpa eksplorasi hubungan global antar modalitas secara simultan.
- **Rekomendasi:** Diperlukan pengembangan mekanisme yang mampu menangkap mutual influences gambar dan teks pada level global maupun lokal secara bersamaan, sehingga interaksi lintas modalitas dapat dimanfaatkan secara lebih mendalam. Penelitian lanjutan juga perlu menginvestigasi prediksi intensitas emosi kontinu (*continuous emotion intensity*) untuk memberikan informasi sentimen yang lebih kaya.

**2. Huang dkk. (2025)** — *An Enhanced Valence-Arousal Multimodal Emotion Dataset for Emotion Recognition*

- **Objek:** Pengembangan dataset emosi multimodal baru (EVA-MED) yang mencakup sinyal EEG, ECG, dan Pulse Interval (PI) dari 64 partisipan untuk meningkatkan presisi pemodelan dimensi *Valence-Arousal* dengan mempertimbangkan perbedaan individual.
- **Algoritma:** Dua paradigma induksi emosi yaitu *video stimuli* afektif untuk valence (positif, netral, negatif), dan Mannheim Multicomponent Stress Test (MMST) untuk induksi arousal tinggi. Validasi performa menggunakan SVM, Decision Tree, Random Forest, XGBoost, MLP, dan *1D Convolutional Neural Network (1dCNN)*.
- **Hasil:** Model 1dCNN menunjukkan performa terbaik dengan akurasi 90,46% dan 93,44% untuk klasifikasi valence dan arousal berbasis EEG, serta 82,00% dan 86,65% untuk ECG. Dataset EVA-MED berhasil menyediakan cakupan emosional yang mendalam, meliputi rendah hingga tinggi arousal dan spektrum penuh valence, yang diperkuat oleh data kuesioner psikologis (kepribadian, kecemasan, depresi).
- **Kekurangan:** Paradigma MMST menggunakan stressor multi-modal yang berbeda secara signifikan dari kondisi baseline (video netral), sehingga berpotensi menimbulkan confounding effect. Selain itu, data PI dari perangkat wearable konsumen memiliki resolusi dan akurasi yang lebih terbatas dibandingkan peralatan laboratorium, sehingga fitur variabilitas detak jantung jangka panjang tidak dapat diekstraksi secara optimal.
- **Rekomendasi:** Diperlukan penggunaan material stimulus yang lebih seragam dan sebanding antar kondisi untuk meminimalkan confounding effect. Penelitian selanjutnya direkomendasikan untuk memperluas dataset mencakup populasi yang lebih beragam dari segi usia, latar belakang budaya, dan skenario dunia nyata, serta meningkatkan kemampuan pemrosesan real-time sistem pengenalan emosi.

**3. Almulla (2024)** — *A Multimodal Emotion Recognition System Using Deep Convolution Neural Networks*

- **Objek:** Pengembangan sistem pengenalan emosi multimodal yang mampu mengklasifikasikan tujuh emosi dasar (happy, angry, sad, afraid, disgust, surprise, neutral) dari tiga modalitas: audio, video (ekspresi wajah), dan teks, menggunakan deep convolutional neural networks dengan strategi decision-level fusion.
- **Algoritma:** Deep Convolutional Neural Networks (DCNN) dengan tiga modul paralel yaitu (1) ekstraksi fitur visual wajah menggunakan CNN berbasis TensorFlow dengan 64 landmark wajah, (2) ekstraksi fitur audio menggunakan *Mel-Frequency Cepstral Coefficient (MFCC)* dengan Conv2D dan Adam optimizer, dan (3) klasifikasi teks menggunakan Logistic Regression, SVM, Random Forest, SGD, MLP, Naive Bayes, dan Decision Tree. Fusi akhir menggunakan *decision-level fusion* berbasis bobot Mehrabian (video 55%, audio 38%, teks 7%). Dataset: FER-2013 (video), RAVDESS (audio), dan ETD (teks).
- **Hasil:** Sistem mencapai akurasi 100% untuk modalitas audio, 69% untuk video, dan 64% untuk teks. Setelah penerapan decision-level fusion, akurasi keseluruhan sistem meningkat menjadi 80%.
- **Kekurangan:** Pendekatan unimodal (pemrosesan setiap modalitas secara independen sebelum fusi) menyebabkan hubungan timbal balik antar modalitas tidak dapat ditangkap selama proses ekstraksi fitur. Model juga rentan terhadap kondisi ambigu, misalnya seseorang bernyanyi dengan ekspresi marah, sehingga prediksi emosi dapat tidak konsisten.
- **Rekomendasi:** Diperlukan eksplorasi mekanisme cross-modal interaction yang mampu menangkap ketergantungan antar modalitas secara simultan untuk meningkatkan akurasi fusi. Sistem perlu dikembangkan agar dapat menangani keragaman linguistik (berbagai bahasa dan aksen) serta diintegrasikan ke dalam aplikasi pemrosesan kerumunan besar secara real-time.

**4. Wang dkk. (2020)** — *Dynamic Interaction Networks for Image-Text Multimodal Learning*

- **Objek:** Pemodelan interaksi dinamis antara modalitas gambar dan teks pada empat tugas multimodal: Visual Question Answering (VQA), penilaian estetika gambar berbasis teks (text-IAA), klasifikasi burung (text-Bird), dan klasifikasi bunga (text-Flower), menggunakan dataset VQA, CUB, Oxford Flowers-102, dan AVA-review.
- **Algoritma:** *Dynamic Interaction Neural Network (DINN)* terdiri dari dua modul yaitu *Meta Network* yang menggunakan *Multimodal Transformer* dengan multi-dimensional spatial embeddings untuk menyatukan representasi gambar (ResNet-152) dan teks (Bidirectional LSTM dan GloVe) ke dalam ruang fitur bersama, kemudian menghasilkan parameter dinamis W(z) melalui dekomposisi low-rank. Kemudian modul *Main Network* yang menerapkan fungsi interaksi (We-IF, Se-IF, DANs, Co-Att) dengan parameter kontekstual dinamis tersebut. Seluruh modul dilatih secara end-to-end.
- **Hasil:** DINN dengan Co-Att mencapai akurasi 60,05% pada VQA (test-std), 97,9% pada text-Flower, 79,0% pada text-Bird, dan 90,4% pada text-IAA. Secara rata-rata, DINN meningkatkan performa lebih dari 2% dibandingkan model interaksi statis.
- **Kekurangan:** Model DINN memiliki kompleksitas komputasi lebih tinggi dan rentan terhadap overfitting ketika jumlah layer attention pada multi-head attention mechanism ditingkatkan. Arsitektur ini belum diuji secara langsung pada domain pengenalan emosi.
- **Rekomendasi:** Eksplorasi arsitektur DINN ke domain multimodal lain seperti audio-visual emotion recognition perlu dilakukan. Integrasi model bahasa pra-latih seperti BERT ke dalam Meta Network direkomendasikan untuk meningkatkan kemampuan representasi teks.

**5. Çiftçi dkk. (2025)** — *Emotion Analysis of Children's Drawings*

- **Objek:** Analisis emosi komputasional pada gambar coretan anak menggunakan dataset KIDO yang baru diperkenalkan: 10.860 gambar pindaian beserta refleksi tertulis dari 5.430 siswa sekolah dasar dan menengah (usia 6-14 tahun) di Sanliurfa, Turki, mencakup dua kelas emosi (happy/sad) beserta metadata gender dan tingkat pendidikan.
- **Algoritma:** Klasifikasi gambar menggunakan transfer learning berbasis CNN (VGG19, ResNet101, DenseNet121, EfficientNet, ConvNeXt) dan Vision Transformer (ViT, DeiT, CaiT, Swin, BEiT) dengan optimasi hyperparameter Optuna (10-fold cross-validation). Klasifikasi teks menggunakan model transformer pra-latih (BERT, RoBERTa, DistilBERT, ALBERT). Generasi gambar menggunakan Deep Convolutional Generative Adversarial Network (DCGAN).
- **Hasil:** DenseNet121 mencapai F1-score terbaik 79,03% untuk klasifikasi emosi dari gambar, kemudian ConvNeXt terbaik untuk klasifikasi tingkat pendidikan (F1 84,28%) dan gender (F1 77,45%). Untuk teks, ALBERT mencapai F1-score 97,47% pada klasifikasi emosi.
- **Kekurangan:** Analisis terbatas pada dua emosi dasar (happy/sad) sehingga tidak merepresentasikan spektrum emosi penuh. Dataset dikumpulkan eksklusif dari sekolah perkotaan Sanliurfa sehingga generalisabilitas ke konteks budaya lain terbatas.
- **Rekomendasi:** Diperlukan teknik preprocessing lanjutan (normalisasi warna, filter background, koreksi pencahayaan scanner) untuk meningkatkan kualitas visual. Yang terpenting, pengembangan pendekatan multimodal fusion yang menggabungkan analisis gambar dan teks secara simultan berpotensi menghasilkan klasifikasi emosi yang lebih akurat dan konteks-sadar.

**6. John & Kawanishi (2022)** — *Audio and Video-based Emotion Recognition using Multimodal Transformers*

- **Objek:** Pengenalan emosi audio-visual untuk interaksi manusia-robot menggunakan tiga dataset publik: RAVDESS, CREMA-D, dan SAVEE yang kemudian diuji melalui tiga skema eksperimen yaitu individual dataset, speaker-dependent, dan speaker-independent.
- **Algoritma:** *Multimodal Transformers* arsitektur deep learning dengan tiga cabang transformer yaitu *audio self-attention*, *video self-attention*, dan *audio-video cross-attention*. Optimisasi menggunakan Adam (lr=0,001), categorical cross-entropy loss, 50 epoch, batch size 6, TensorFlow 2.
- **Hasil:** Pada eksperimen individual dataset, model mencapai akurasi 93,59% (RAVDESS), 72,45% (CREMA-D), dan 99,17% (SAVEE). Studi ablasi mengonfirmasi bahwa kombinasi audio/video self-attention dan cross-attention memberikan performa terbaik.
- **Kekurangan:** Performa speaker-independent turun signifikan (51,01%) akibat variasi ekspresi wajah dan ucapan antar aktor yang berbeda. Model hanya memproses modalitas audio dan video tanpa mempertimbangkan modalitas teks.
- **Rekomendasi:** Diperlukan pengembangan strategi normalisasi atau adaptasi speaker agar performa speaker-independent meningkat. Integrasi modalitas tambahan seperti teks dan sinyal fisiologis ke dalam arsitektur berpotensi meningkatkan ketangguhan sistem.

**7. Yang dkk. (2021)** — *Image-Text Multimodal Emotion Classification via Multi-View Attentional Network*

- **Objek:** Klasifikasi emosi berbasis multimodal yang memanfaatkan pasangan data gambar dan teks dari media sosial. Memperkenalkan dataset baru bernama TumEmo yang dikumpulkan dari platform Tumblr dengan lebih dari 190.000 pasangan gambar dan teks yang diberi label emosi seperti angry, bored, calm, fear, happy, love, dan sad.
- **Algoritma:** Multi-View Attentional Network (MVAN) dengan tiga tahap utama yaitu feature mapping, interactive learning, dan feature fusion. Fitur teks diekstraksi menggunakan GloVe, sedangkan fitur gambar diekstraksi dari dua perspektif yaitu object view dan scene view. Mekanisme attention memory network untuk memodelkan interaksi antara modalitas teks dan gambar.
- **Hasil:** Model MVAN mampu mencapai performa yang lebih baik dibandingkan berbagai metode baseline pada dataset MVSA-Single, MVSA-Multiple, dan TumEmo.
- **Kekurangan:** Pendekatan yang diusulkan memiliki kompleksitas arsitektur yang relatif tinggi karena melibatkan beberapa modul attention dan proses fusi multimodal yang mendalam. Model hanya memanfaatkan dua modalitas yaitu gambar dan teks.
- **Rekomendasi:** Penelitian selanjutnya disarankan untuk mengembangkan model multimodal dengan integrasi modalitas tambahan. Penggunaan model bahasa pra-latih berbasis transformer seperti BERT dapat meningkatkan kualitas representasi teks.

**8. Ham dkk. (2022)** — *A Negative Emotion Recognition System with Internet of Things-Based Multimodal Biosignal Data*

- **Objek:** Pengembangan sistem pengenalan emosi negatif berbasis data biosinyal multimodal yang dikumpulkan melalui perangkat Internet of Things (IoT) termasuk electroencephalogram (EEG), detak jantung, galvanic skin response (GSR), dan suhu kulit.
- **Algoritma:** Sistem terdiri dari perangkat pengumpulan data biosinyal, aplikasi Android berbasis IoT, server IoT yang kompatibel dengan standar oneM2M, serta modul klasifikasi emosi. Pendekatan multimodal digunakan agar sistem dapat menangkap pola emosional secara lebih akurat.
- **Hasil:** Integrasi berbagai biosinyal dalam kerangka multimodal mampu meningkatkan performa sistem dalam mengenali emosi negatif.
- **Kekurangan:** Sistem masih memerlukan perangkat khusus seperti EEG headset dan smartband sehingga implementasinya relatif mahal dan kurang praktis untuk penggunaan skala besar.
- **Rekomendasi:** Penelitian selanjutnya disarankan untuk mengembangkan metode klasifikasi yang lebih robust terhadap noise pada data biosinyal serta mengurangi ketergantungan pada perangkat khusus yang mahal.

**9. Liang dkk. (2021)** — *Deep Metric Network via Heterogeneous Semantics for Image Sentiment Analysis*

- **Objek:** Analisis sentimen gambar dengan memanfaatkan informasi semantik dari berbagai sumber untuk meningkatkan akurasi klasifikasi emosi pada gambar. Memanfaatkan kombinasi fitur visual dan informasi semantik dari caption gambar.
- **Algoritma:** Deep Metric Network via Heterogeneous Semantics (DMN-HS). Fitur visual gambar diekstraksi menggunakan CNN, sementara informasi semantik tambahan diperoleh melalui proses image captioning yang menghasilkan deskripsi tekstual dari gambar. Informasi visual dan semantik digabungkan dalam kerangka heterogeneous semantics melalui metric learning.
- **Hasil:** Metode DMN-HS mampu meningkatkan performa klasifikasi sentimen gambar dibandingkan metode konvensional yang hanya menggunakan fitur visual.
- **Kekurangan:** Metode ini masih bergantung pada kualitas hasil image captioning untuk menghasilkan informasi semantik yang relevan.
- **Rekomendasi:** Penelitian selanjutnya disarankan untuk mengintegrasikan model bahasa pra-latih berbasis transformer serta eksplorasi metode multimodal yang menggabungkan lebih banyak sumber informasi.

**10. Pinto dkk. (2019)** — *Biosignal-Based Multimodal Emotion Recognition in a Valence-Arousal Affective Framework Applied to Immersive Video Visualization*

- **Objek:** Pengenalan emosi multimodal berbasis biosignal (ECG, EDA, BVP, Respirasi) dari 23 partisipan menggunakan framework *Valence-Arousal* dengan visualisasi video VR immersive.
- **Algoritma:** SVM (LIBSVM), fitur fisiologis statistik per biosignal, preprocessing filter (FIR/Butterworth), segmentasi BioSPPy, nested 4-fold CV, kernel RBF γ=0.01.
- **Hasil:** Akurasi fusi multimodal mencapai 69,13% untuk arousal dan 67,75% untuk valence (video terfilter), dan 58,11%/57,12% untuk seluruh video.
- **Kekurangan:** Dataset kecil hanya 18 partisipan valid, beberapa video gagal menginduksi emosi target, EDA rentan terhadap artefak gerak, dan klasifikasi two-class terlalu menyederhanakan kontinum emosi.
- **Rekomendasi:** Penambahan jumlah partisipan dan diversifikasi stimulus, eksplorasi deep learning (CNN-LSTM/Transformer) untuk ekstraksi fitur temporal otomatis, serta mempertimbangkan faktor individual dalam model.

Berdasarkan Tabel 2.3 yang berisikan rangkuman berbagai penelitian terdahulu, menunjukkan bahwa pendekatan deep learning multimodal telah banyak dikembangkan untuk pengenalan dan klasifikasi emosi dari berbagai modalitas. Pinto dkk. (2019) dan Huang dkk. (2025) membuktikan efektivitas framework Valence-Arousal dua dimensi dalam merepresentasikan emosi secara kontinu, meskipun masing-masing masih terbatas pada modalitas biosignal dan sinyal fisiologis. Yang dkk. (2021) dan Zhu dkk. (2022) menunjukkan bahwa fusi gambar-teks melalui mekanisme attention mampu meningkatkan akurasi analisis sentimen dan klasifikasi emosi multimodal secara signifikan dibandingkan pendekatan unimodal. Wang dkk. (2020), John & Kawanishi (2022), Almulla (2024), serta Zhang dkk. (2025) mengonfirmasi pentingnya pemodelan interaksi lintas modalitas yang dalam untuk rekognisi emosi atau sentimen dari berbagai sumber data.

Namun demikian, sebagian besar penelitian tersebut masih menghadapi keterbatasan berupa ketergantungan pada modalitas audio dan video yang tidak tersedia pada data coretan anak, kurangnya eksplorasi pada domain ekspresi visual anak usia dini yang bersifat abstrak dan tidak terstruktur, serta belum adanya integrasi representasi Valence-Arousal kontinu dengan mekanisme interaksi gambar-teks secara terpadu untuk analisis emosi berbasis gambar diam. Kesenjangan tersebut menunjukkan perlunya pendekatan baru yang secara khusus dirancang untuk memahami ekspresi emosi anak melalui modalitas coretan dan teks.

Mengacu pada temuan tersebut, penelitian ini mengusulkan pengembangan Image-Text Interaction Network (ITIN) yang mengintegrasikan representasi Valence-Arousal ke dalam mekanisme cross-modal interaction dengan menggunakan two-stage attention dan adaptive gating antara fitur visual coretan anak dan fitur semantik teks emosi. Pendekatan ini bertujuan untuk menghasilkan model klasifikasi emosi yang akurat, dapat diinterpretasikan secara psikologis melalui dimensi Valence-Arousal, dan mampu menangkap nuansa emosi yang unik pada ekspresi visual non-verbal anak usia dini. 

---

## 2.3 Matrik Penelitian

**Tabel 2.4 Matriks Penelitian**

| **No** | **Penulis** | **CNN** | **Transformer** | **ITIN\*** | **Lainnya** | **Manual** | **Otomatis** | **VA Space** | **Diskret** | **Gambar** | **Teks** | **Audio** | **Biosignal** | **Akurasi** | **F1** | **CCC** | **Integrasi VA** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Zhu dkk. (2022) | ✓ | - | - | - | ✓ | - | - | ✓ | ✓ | ✓ | - | - | ✓ | ✓ | - | - |
| 2 | Huang dkk. (2025) | ✓ | - | - | - | ✓ | - | ✓ | - | - | - | - | ✓ | ✓ | - | - | ✓ |
| 3 | Almulla (2024) | ✓ | - | - | - | ✓ | - | - | ✓ | ✓ | ✓ | ✓ | - | ✓ | - | - | - |
| 4 | Wang dkk. (2020) | - | ✓ | ✓ | - | ✓ | - | - | ✓ | ✓ | ✓ | - | - | ✓ | - | - | - |
| 5 | Çiftçi dkk. (2025) | ✓ | ✓ | - | - | ✓ | - | - | ✓ | ✓ | ✓ | - | - | ✓ | ✓ | - | - |
| 6 | John & Kawanishi (2022) | - | ✓ | - | - | ✓ | - | - | ✓ | ✓ | - | ✓ | - | ✓ | - | - | - |
| 7 | Yang dkk. (2021) | ✓ | - | - | - | ✓ | - | - | ✓ | ✓ | ✓ | - | - | ✓ | ✓ | - | - |
| 8 | Ham dkk. (2022) | - | - | - | ✓ | - | ✓ | - | ✓ | - | - | - | ✓ | ✓ | - | - | - |
| 9 | Liang dkk. (2021) | ✓ | - | - | - | ✓ | - | - | ✓ | ✓ | ✓ | - | - | ✓ | - | - | - |
| 10 | Pinto dkk. (2019) | - | - | - | ✓ | ✓ | - | ✓ | - | - | - | - | ✓ | ✓ | - | - | ✓ |
| | **Usulan Penelitian** | **✓** | **✓** | **✓** | **-** | **-** | **✓** | **✓** | **✓** | **✓** | **✓** | **-** | **-** | **✓** | **✓** | **✓** | **✓** |

*\*ITIN = Image-Text Interaction Network (Usulan Penelitian)*

Berdasarkan Tabel 2.4, mayoritas penelitian terdahulu seperti yang dilakukan oleh Zhu dkk. (2022), Almulla (2024), Yang dkk. (2021), Liang dkk. (2021), dan Huang dkk. (2025) menggunakan pendekatan berbasis CNN untuk mengekstraksi fitur dari modalitas gambar maupun sinyal fisiologis dengan anotasi dilakukan secara manual menggunakan dataset yang telah tersedia. Sementara penelitian yang dilakukan oleh Wang dkk. (2020) dan John & Kawanishi (2022) menggunakan pendekatan Transformer dengan hasil unggul dalam menangkap konteks global antarmodalitas namun memiliki keterbatasan komputasi yang lebih berat. Zhang dkk. (2025) mengombinasikan CNN dan Transformer sekaligus dalam arsitektur fusi dua tahap untuk segmentasi semantik multimodal dan membuktikan bahwa pendekatan two-stage attention mampu menghasilkan pemahaman fitur yang lebih kaya dibandingkan fusi satu tahap meskipun penelitian tersebut belum menyentuh domain analisis emosi maupun representasi Valence-Arousal. Adapun penelitian Ciftci dkk. (2025) mengombinasikan CNN dan Transformer sekaligus untuk analisis emosi pada gambar coretan anak tapi masih terbatas pada klasifikasi emosi diskret dan belum mengintegrasikan representasi Valence-Arousal.

Dari sisi anotasi, seluruh penelitian terdahulu mengandalkan anotasi manual kecuali Ham dkk. (2022) yang mengumpulkan data biosignal secara otomatis melalui perangkat IoT. Terkait representasi emosi hanya Huang dkk. (2025) dan Pinto dkk. (2019) saja yang menggunakan kerangka Valence-Arousal (VA Space), sementara penelitian lainnya termasuk Zhang dkk. (2025) menggunakan representasi label kategori atau metrik tugas spesifik yang tidak berkaitan langsung dengan intensitas emosi. Dari sisi evaluasi, metrik CCC (Concordance Correlation Coefficient) yang relevan untuk regresi kontinu Valence-Arousal belum digunakan oleh satu pun penelitian terdahulu dan belum ada penelitian yang secara sekaligus mengintegrasikan tiga metrik dari akurasi, F1, dan CCC ke dalam satu model.

Dari penelitian terdahulu ini, terdapat kesenjangan dalam mengintegrasikan kemampuan interaksi gambar-teks yang mendalam dengan representasi emosi kontinu berbasis Valence-Arousal khususnya untuk domain ekspresi visual anak yang bersifat non-verbal dan abstrak. Selain itu, penggunaan anotasi otomatis untuk dataset coretan anak belum pernah dieksplorasi. Maka dari itu, penelitian ini mengusulkan arsitektur Image-Text Interaction Network (ITIN) yang dikombinasikan dengan integrasi fitur dimensi kontinu Valence-Arousal  dan mekanisme two-stage attention serta adaptive gating yang bertujuan menghasilkan model klasifikasi emosi yang akurat secara psikologis, mampu beroperasi pada data multimodal gambar-teks, dan dievaluasi secara menyeluruh menggunakan metrik akurasi, F1, dan CCC.

---

## Daftar Pustaka

Al Saadi, N. (2025). Children's Drawings: An Expression of the Psychological States Experienced by the Child. *Open Journal of Social Sciences*, *13*(10), 705-717. https://doi.org/10.4236/jss.2025.1310040

Almulla, M. A. (2025). A multimodal emotion recognition system using deep convolution neural networks. *Journal of Engineering Research*, *13*(2), 721–729. https://doi.org/10.1016/j.jer.2024.03.021

Anderson, P., He, X., Buehler, C., Teney, D., Johnson, M., Gould, S., & Zhang, L. (2018). Bottom-up and top-down attention for image captioning and visual question answering. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 6077–6086. https://doi.org/10.1109/CVPR.2018.00636

Bahdanau, D., Cho, K., & Bengio, Y. (2016). Neural machine translation by jointly learning to align and translate. *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1409.0473

Baltrušaitis, T., Ahuja, C., & Morency, L. P. (2018). Multimodal machine learning: A survey and taxonomy. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 41(2), 423-443. https://doi.org/10.1109/TPAMI.2018.2798607

Bautista, J. L., & Shin, H. S. (2025). Speech emotion recognition model based on joint modeling of discrete and dimensional emotion representation. *Applied Sciences*, *15*(2), 623. https://doi.org/10.3390/app15020623

Boateng, G., Santhanam, P., Fleisch, E., Lüscher, J., Pauly, T., Scholz, U., Bodenmann, G., & Kowatsch, T. (2022). "Are you okay, honey?": Recognizing emotions among couples managing diabetes in daily life using multimodal real-world smartwatch data. arXiv. https://doi.org/10.48550/arXiv.2208.08909

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. In *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 2, Short Papers (pp. 578–585)*. Association for Computational Linguistics. https://aclanthology.org/E17-2092/

Burkitt, E., Barrett, M., & Davis, A. (2007). Effects of different emotion terms on the size and colour of children's drawings. *International Journal of Art Therapy, 14*(2), 74–84. https://doi.org/10.1080/17454830701529567

Chen, Y., Yuan, J., Zhao, L., Luo, R., Davis, L., & Metaxas, D. N. (2021). More Than Just Attention: Learning Cross-Modal Attentions with Contrastive Constraints. arXiv preprint arXiv:2105.09597. https://doi.org/10.48550/arXiv.2105.09597

Cherney, I. D., Seiwert, C. S., Tara, M. D., & Flichtbeil, J. D. (2006). Children's drawings: A mirror to their minds. *Educational Psychology*, *26*(1), 127–142. https://doi.org/10.1080/01443410500344167

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734). Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1179

Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014). Empirical evaluation of gated recurrent neural networks on sequence modeling. arXiv. https://doi.org/10.48550/arXiv.1412.3555

Çiftçi, S., Karci, H., Karaca, N., Söylemez, B., & Koçakoğlu, H. (2025). Emotion analysis of children's drawings. *IEEE Access*, 13, 159730–159748. https://doi.org/10.1109/ACCESS.2025.3606359

Crawford, E., Gross, J., Patterson, T., & Hayne, H. (2012). Does children's colour use reflect the emotional content of their drawings? *Infant and Child Development, 21*(2), 198–215. https://doi.org/10.1002/icd.742

Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics*, 4171–4186. https://doi.org/10.18653/v1/N19-1423

Ekman, P. (1992). An argument for basic emotions. *Cognition & Emotion*, *6*(3-4), 169-200. https://doi.org/10.1080/02699939208411068

Fahmi, M. I., & Nababan, A. A. (2025). A comparative study of BERT and RoBERTa for sentiment analysis on Twitter data related to mental health. *Mathematical Modelling of Engineering Problems, 12*(9), 3289–3295. https://doi.org/10.18280/mmep.120931

Guo, C., Pleiss, G., Sun, S., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning*, *70*, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html

Ham, S-M., Lee, H-M., Lim, J-H., & Seo, J. (2023). A Negative Emotion Recognition System with Internet of Things-Based Multimodal Biosignal Data. *Electronics*, 12(20), 4321. https://doi.org/10.3390/electronics12204321

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778. https://doi.org/10.1109/CVPR.2016.90

Huang, X., Zhu, S., Wang, Z., et al. (2025). An enhanced valence-arousal multimodal emotion dataset for emotion recognition. *Scientific Data*, *12*, 1944. https://doi.org/10.1038/s41597-025-06214-y

Huang, Z., Low, C., Teng, M., Zhang, H., Ho, D. E., Krass, M. S., & Grabmair, M. (2021). Context-aware legal citation recommendation using deep learning. In *Proceedings of the Eighteenth International Conference on Artificial Intelligence and Law (ICAIL '21)* (pp. 79–88). ACM. https://doi.org/10.1145/3462757.3466066

Hutson, A. D., & Yu, H. (2021). A robust permutation test for the concordance correlation coefficient. *Pharmaceutical statistics*, *20*(4), 696–709. https://doi.org/10.1002/pst.2101

John, V., & Kawanishi, Y. (2022). Audio and video-based emotion recognition using multimodal transformers. *Proceedings of the 2022 26th International Conference on Pattern Recognition (ICPR)*, 2582–2588. https://doi.org/10.1109/ICPR56361.2022.9956730

Karim, M. A., Rafiuddin, S. M., Razin, M. J. I., & Alam, T. (2022). Isolated Bangla handwritten character classification using transfer learning. In *Proceedings of the International Conference on Computing Advancements (ICCA '22)* (pp. 1–7). ACM. https://doi.org/10.1145/3542954.3542957

Lee, T.-G., & Yoo, J.-H. (2025). Interpretable autism screening via object-based analysis of child-drawn sketches. *IEEE Access, 13*, 211138–211148. https://doi.org/10.1109/ACCESS.2025.3642950

Li, B. (2025). Speech emotion recognition based on CNN-Transformer with different loss function. *Journal of Computer and Communications*, *13*(3), 103–115. https://doi.org/10.4236/jcc.2025.133008

Liang, Y., Maeda, K., Ogawa, T., & Haseyama, M. (2021). Deep metric network via heterogeneous semantics for image sentiment analysis. *Proceedings of the 2021 IEEE International Conference on Image Processing (ICIP)*, 1039–1043. https://doi.org/10.1109/ICIP42928.2021.9506701

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv. https://doi.org/10.48550/arXiv.1907.11692

Mahadevkar, S., Patil, S., & Kotecha, K. (2024). Enhancement of handwritten text recognition using AI-based hybrid approach. *MethodsX*, *12*, 102654. https://doi.org/10.1016/j.mex.2024.102654

Mendes, G. A., & Martins, B. (2023). Quantifying valence and arousal in text with multilingual pre-trained transformers. In J. Kamps dkk. (Eds.), *Advances in Information Retrieval (ECIR 2023)* (Lecture Notes in Computer Science, Vol. 13980). Springer. https://doi.org/10.1007/978-3-031-28244-7_6

Moula, Z., Walshe, N., & Lee, E. (2021). Making nature explicit in children's drawings of wellbeing and happy spaces. *Child Indicators Research*, *14*(4), 1653–1675. https://doi.org/10.1007/s12187-021-09811-6

Pinto, J., Fred, A., & Silva, H. P. (2019). Biosignal-Based Multimodal Emotion Recognition in a Valence-Arousal Affective Framework Applied to Immersive Video Visualization. *2019 41st Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC)*, 3577-3583. https://doi.org/10.1109/EMBC.2019.8856950

Scherer, K. R. (2005). What are emotions? And how can they be measured? *Social Science Information*, 44(4), 695–729. https://doi.org/10.1177/0539018405058216

Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management*, *45*(4), 427–437. https://doi.org/10.1016/j.ipm.2009.03.002

Sun, C., Qiu, X., Xu, Y., & Huang, X. (2019). How to fine-tune BERT for text classification? In M. Sun, X. Huang, H. Ji, Z. Liu, & Y. Liu (Eds.), *Chinese computational linguistics (CCL 2019)* (Lecture Notes in Computer Science, Vol. 11856, pp. 194–206). Springer. https://doi.org/10.1007/978-3-030-32381-3_16

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2023). Attention is all you need. arXiv. https://doi.org/10.48550/arXiv.1706.03762

Wang, W., Liu, P., Yang, S., & Zhang, W. (2020). Dynamic interaction networks for image-text multimodal learning. *Neurocomputing*, *379*, 262–272. https://doi.org/10.1016/j.neucom.2019.10.103

Wei, Y., Li, S., Feng, R., & Hu, D. (2024). Diagnosing and re-learning for balanced multimodal learning. arXiv. https://doi.org/10.48550/arXiv.2407.09705

Yang, X., Feng, S., Wang, D., & Zhang, Y. (2021). Image-text multimodal emotion classification via multi-view attentional network. *IEEE Transactions on Multimedia*, *23*, 4014–4026. https://doi.org/10.1109/TMM.2020.3035277

Yu, Q., Zhao, H., & Wang, Z. (2019). Attention-based bidirectional gated recurrent unit neural networks for sentiment analysis. *Proceedings of the 2nd International Conference on Artificial Intelligence and Pattern Recognition*, 116–119. https://doi.org/10.1145/3357254.3357262

Zheng, F., Li, W., Wang, X., Wang, L., Zhang, X., & Zhang, H. (2022). A Cross-Attention Mechanism Based on Regional-Level Semantic Features of Images for Cross-Modal Text-Image Retrieval in Remote Sensing. *Applied Sciences*, *12*(23), 12221. https://doi.org/10.3390/app122312221

Zhu, T., Li, L., Yang, J., Zhao, S., Liu, H., & Qian, J. (2022). Multimodal Sentiment Analysis With Image-Text Interaction Network. *IEEE Transactions on Multimedia*, 25, 3375–3387. https://doi.org/10.1109/TMM.2022.3160060

---

**[Halaman selanjutnya: BAB 3 - Metodologi Penelitian]**
