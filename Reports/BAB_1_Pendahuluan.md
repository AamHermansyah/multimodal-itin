# BAB 1
# PENDAHULUAN

---

## 1.1 Latar Belakang

Emosi merupakan aspek fundamental dalam kehidupan manusia yang memengaruhi perilaku, pengambilan keputusan, dan interaksi sosial (Scherer, 2005). Kemampuan dalam mengenali dan memahami emosi, baik pada diri sendiri maupun orang lain, merupakan keterampilan penting dalam berbagai konteks, termasuk pendidikan, kesehatan mental, dan perkembangan anak (Malchiodi, 1998). Pada anak-anak, ekspresi emosi sering kali sulit diungkapkan secara verbal dengan optimal, sehingga diperlukan pendekatan alternatif untuk memahami kondisi emosional mereka (Driessnack, 2005).

Gambar coretan anak (*children's drawings*) telah lama dimanfaatkan sebagai instrumen asesmen psikologis karena anak-anak cenderung mengekspresikan perasaan dan emosi mereka melalui aktivitas menggambar (Malchiodi, 1998; Koppitz, 1968). Studi dalam bidang psikologi perkembangan menunjukkan bahwa elemen-elemen visual dalam gambar anak, seperti penggunaan warna, bentuk, dan komposisi, mampu merepresentasikan kondisi emosional anak (Burkitt et al., 2003; Jolley et al., 2004). Namun, analisis gambar anak yang dilakukan secara manual oleh psikolog atau konselor memerlukan waktu yang lama serta berpotensi memunculkan subjektivitas (Brechet et al., 2007).

Perkembangan teknologi kecerdasan buatan (*Artificial Intelligence* atau AI), khususnya *deep learning*, membuka peluang untuk mengotomatisasi proses klasifikasi emosi pada gambar coretan anak (LeCun et al., 2015). Beberapa penelitian terdahulu telah berupaya mengembangkan sistem klasifikasi emosi berbasis gambar anak menggunakan pendekatan *Convolutional Neural Network* (CNN) dengan hasil yang menjanjikan (Çiftçi et al., 2021; Sauter et al., 2020). Çiftçi et al. (2021) mengembangkan dataset KIDO (*Children's Drawings Dataset*) yang berisi 10.860 gambar coretan dari 5.430 siswa berusia 6-14 tahun dan mengimplementasikan arsitektur CNN untuk klasifikasi kelas emosi *happy* dan *sad*.

Meskipun demikian, pendekatan berbasis CNN pada studi-studi tersebut memiliki keterbatasan karena hanya berfokus pada informasi visual dari gambar tanpa mempertimbangkan konteks tekstual penyertanya (Baltrusaitis et al., 2019). Pada kenyataannya, dataset KIDO tidak hanya menyediakan gambar, tetapi juga teks refleksi yang ditulis oleh anak-anak untuk menjelaskan alasan gambar mereka merepresentasikan emosi tertentu (Çiftçi et al., 2021). Informasi tekstual ini sangat berharga karena dapat memberikan konteks tambahan yang tidak termuat secara eksplisit pada analisis visual semata (Kiela et al., 2019).

Pendekatan *multimodal learning* hadir sebagai solusi untuk mengintegrasikan informasi dari berbagai modalitas, seperti visual dan tekstual, guna menghasilkan representasi yang lebih kaya dan akurat (Baltrusaitis et al., 2019; Liang et al., 2022). Dalam konteks klasifikasi emosi, fusi multimodal telah terbukti mampu memberikan performa yang lebih unggul dibandingkan dengan pendekatan unimodal pada berbagai dataset tolok ukur (*benchmark dataset*) (Gandhi et al., 2022; Zadeh et al., 2017).

Salah satu arsitektur multimodal yang teruji efektivitasnya adalah *Image-Text Interaction Network* (ITIN) yang diusulkan oleh Shen et al. (2021). ITIN menerapkan mekanisme *cross-modal attention* untuk menyelaraskan informasi visual dan tekstual, sehingga model dapat menangkap interaksi kompleks antar-modalitas. Arsitektur ini telah menunjukkan performa unggul pada tugas-tugas multimodal seperti *image retrieval* dan *visual question answering* (Shen et al., 2021). Keunggulan utama ITIN terletak pada kemampuannya untuk melakukan *two-stage alignment* serta *adaptive gating* yang dapat menyaring fiksasi (*noise*) dan memperkuat sinyal relevan dari masing-masing modalitas.

Selain fusi multimodal, representasi emosi juga dapat ditingkatkan dengan memanfaatkan model emosi dimensional. Russell (1980) memperkenalkan *Circumplex Model of Affect* yang memetakan emosi dalam dua dimensi kontinu: *Valence* (tingkat kesenangan) dan *Arousal* (tingkat aktivasi). Model ini telah diadopsi secara luas dalam kajian *affective computing* karena kemampuannya dalam menangkap nuansa afektif yang lebih mendalam dibandingkan label diskret (Mohammad, 2016; Buechel & Hahn, 2017). Integrasi fitur *Valence-Arousal* ke dalam sistem klasifikasi emosi dihipotesiskan mampu meningkatkan akurasi spesifik karena menyajikan informasi afektif yang lebih granular (Poria et al., 2017).

Berdasarkan tinjauan tersebut, penelitian ini mengusulkan pengembangan sistem klasifikasi emosi berbasis gambar coretan anak menggunakan pendekatan multimodal berarsitektur ITIN yang diperkaya dengan fitur *Valence-Arousal*. Kebaruan (*novelty*) dari penelitian ini terletak pada integrasi tiga sumber informasi: (1) fitur visual dari gambar, (2) fitur tekstual dari teks refleksi anak, dan (3) fitur afektif berkelanjutan (*continuous affective features*) berupa nilai *Valence-Arousal*. Pemodelan ini diharapkan mampu menjawab keterbatasan penelitian-penelitian sebelumnya yang mayoritas mengandalkan pendekatan unimodal dengan label emosi diskret.

Sesuai dengan rancangan pada BAB 2 dan BAB 3, keluaran utama sistem tetap berupa klasifikasi emosi diskret (kelas *happy* dan *sad*). Nilai *Valence-Arousal* diimplementasikan murni sebagai fitur pengayaan kontinu guna memperkuat representasi emosi, bukan sebagai target prediktif pengganti dari sistem klasifikasi utama.

---

## 1.2 Rumusan Masalah

Berdasarkan latar belakang yang telah dipaparkan, rumusan masalah dalam penelitian ini adalah sebagai berikut:

1. Bagaimana merancang dan membangun sistem klasifikasi emosi berbasis gambar coretan anak yang mengintegrasikan fitur visual, tekstual, dan *Valence-Arousal* menggunakan arsitektur ITIN?
2. Bagaimana pengaruh integrasi fitur *Valence-Arousal* terhadap tingkat akurasi klasifikasi emosi bila dibandingkan dengan pendekatan yang hanya mengandalkan fitur visual dan tekstual?
3. Bagaimana perbandingan performa sistem yang diusulkan terhadap model *baseline* ITIN tanpa penyertaan fitur *Valence-Arousal*?

---

## 1.3 Tujuan Penelitian

Penelitian ini memiliki tujuan sebagai berikut:

1. **Tujuan Umum**: Mengembangkan sistem klasifikasi emosi diskret berbasis gambar coretan anak dengan pendekatan multimodal yang mengintegrasikan fitur *Valence-Arousal* sebagai pengayaan kontinu.
2. **Tujuan Khusus**:
   - Mengimplementasikan arsitektur ITIN (*Image-Text Interaction Network*) untuk fusi informasi visual dan tekstual dari data coretan anak.
   - Mengembangkan model regresi *Valence-Arousal* berbasis RoBERTa untuk mengekstrak fitur afektif dari teks refleksi.
   - Mengintegrasikan fitur *Valence-Arousal* ke dalam arsitektur ITIN guna memperkaya representasi laten emosi.
   - Mengevaluasi performa sistem yang dikembangkan dengan menggunakan metrik klasifikasi standar serta membandingkannya terhadap varian *baseline*.

---

## 1.4 Manfaat Penelitian

### 1.4.1 Manfaat Teoritis

1. **Kontribusi Ilmiah**: Penelitian ini memberikan kontribusi pada ranah *affective computing* dan *multimodal learning* dengan mengusulkan kerangka kerja baru yang mengintegrasikan fitur *Valence-Arousal* ke dalam arsitektur fusi untuk klasifikasi emosi anak.
2. **Pengayaan Literatur**: Memperkaya literatur akademik mengenai analisis komputasional terhadap gambar coretan anak, khususnya dalam skenario pembelajaran multimodal.
3. **Validasi Model Dimensional**: Hasil riset ini memvalidasi efektivitas penggunaan model emosi dimensional (Russell, 1980) dalam kerangka inferensi otomatis.

### 1.4.2 Manfaat Praktis

1. **Asesmen Psikologis**: Model komputasi yang dihasilkan dapat dimanfaatkan sebagai perangkat pendukung keputusan klinis (*clinical decision support system*) bagi psikolog dan konselor dalam mendeteksi kondisi emosional anak secara lebih objektif.
2. **Pendidikan**: Tenaga pendidik berpotensi memanfaatkan sistem ini untuk mengevaluasi kesejahteraan emosional siswa berdasarkan aktivitas seni di kelas.
3. **Kesehatan Mental Anak**: Sistem dapat berperan dalam deteksi dini (*screening*) masalah kesehatan mental pada populasi anak-anak, seperti risiko depresi atau kecemasan.
4. **Pengembangan Teknologi Komputasi**: Metodologi ini dapat diadopsi sebagai *baseline* operasional untuk merancang sistem deteksi afektif pada lintas domain aplikasi.

---

## 1.5 Batasan Masalah

Guna menjaga fokus serta kelayakan penelitian, ditetapkan mekanisme pembatasan masalah sebagai berikut:

1. **Dataset Dataset**: Penelitian ini menggunakan dataset publik KIDO (Çiftçi et al., 2021) yang berisikan gambar coretan anak dengan dua label kelas emosi: *happy* dan *sad*.
2. **Modalitas**: Sistem hanya mengekstraksi dan memproses dua modalitas masukan utama: (1) gambar coretan anak dan (2) teks refleksi anak berbahasa Inggris.
3. **Arsitektur**: Arsitektur yang diaplikasikan berakar pada modifikasi fusi ITIN (Shen et al., 2021) dengan penambahan komponen ekstraksi *Valence-Arousal*.
4. **Fitur Temporal Afektif**: Nilai regresi *Valence-Arousal* dihasilkan dari model eksternal yang terlatih pada dataset EmoBank (Buechel & Hahn, 2017), bukan dari anotasi pakar secara manual.
5. **Evaluasi**: Pengujian model dilakukan pada data uji (*test set*) sebesar 15% dari total sampel dengan evaluasi berdasarkan metrik keberhasilan klasifikasi standar (misalnya Akurasi, *Precision*, *Recall*, *F1-Score*).
6. **Pemrosesan Bahasa Alami**: Modul ekstraksi linguistik sepenuhnya dibatasi pada korpus teks berbahasa Inggris.
7. **Populasi Target**: Lingkup ekstraksi berfokus pada hasil karya senirupa (coretan) individu pada rentang usia 6-14 tahun sesuai demografi dataset rujukan.

---

## Daftar Pustaka

Baltrusaitis, T., Ahuja, C., & Morency, L. P. (2019). Multimodal machine learning: A survey and taxonomy. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, *41*(2), 423-443. https://doi.org/10.1109/TPAMI.2018.2798607

Brechet, C., Baldy, R., & Picard, D. (2007). How do children draw houses? A study of fractional representation. *Swiss Journal of Psychology*, *66*(4), 227-235.

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics*, 578-585. https://doi.org/10.18653/v1/E17-2092

Burkitt, E., Barrett, M., & Davis, A. (2003). Children's colour choices for completing drawings of affectively characterised topics. *Journal of Child Psychology and Psychiatry*, *44*(3), 445-455. https://doi.org/10.1111/1469-7610.00134

Çiftçi, S., Akyüz, S., Eser, H. Y., & Sürer, E. (2021). KIDO: Emotion recognition in children's drawings using neural networks. *Children's Drawings and Emotion Recognition Dataset*. https://github.com/serdarciftci/KIDO

Driessnack, M. (2005). Children's drawings as facilitators of communication: A meta-analysis. *Journal of Pediatric Nursing*, *20*(6), 415-423. https://doi.org/10.1016/j.pedn.2005.03.011

Gandhi, A., Adhvaryu, K., Poria, S., Cambria, E., & Hussain, A. (2022). Multimodal sentiment analysis: A systematic review of history, datasets, multimodal fusion methods, applications, challenges and future directions. *Information Fusion*, *91*, 424-444. https://doi.org/10.1016/j.inffus.2022.09.025

Jolley, R. P., Fenn, K., & Jones, L. (2004). The development of children's expressive drawing. *British Journal of Developmental Psychology*, *22*(4), 545-567. https://doi.org/10.1348/0261510042378236

Kiela, D., Bhooshan, S., Firooz, H., Perez, E., & Testuggine, D. (2019). Supervised multimodal bitransformers for classifying images and text. *arXiv preprint arXiv:1909.02950*. https://arxiv.org/abs/1909.02950

Koppitz, E. M. (1968). *Psychological evaluation of children's human figure drawings*. Grune & Stratton.

LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature*, *521*(7553), 436-444. https://doi.org/10.1038/nature14539

Liang, P. P., Zadeh, A., & Morency, L. P. (2022). Foundations and recent trends in multimodal machine learning: Principles, challenges, and open questions. *arXiv preprint arXiv:2209.03430*. https://arxiv.org/abs/2209.03430

Malchiodi, C. A. (1998). *Understanding children's drawings*. Guilford Press.

Mohammad, S. M. (2016). Sentiment analysis: Detecting valence, emotions, and other affectual states from text. *Emotion Measurement*, 201-237. https://doi.org/10.1016/B978-0-08-100508-8.00009-6

Poria, S., Cambria, E., Bajpai, R., & Hussain, A. (2017). A review of affective computing: From unimodal analysis to multimodal fusion. *Information Fusion*, *37*, 98-125. https://doi.org/10.1016/j.inffus.2017.02.003

Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, *39*(6), 1161-1178. https://doi.org/10.1037/h0077714

Sauter, L., Rossetto, L., & Schuldt, H. (2020). Multimodal emotion recognition in images. *Proceedings of the ACM International Conference on Multimedia*, 1348-1356. https://doi.org/10.1145/3394171.3413911

Scherer, K. R. (2005). What are emotions? And how can they be measured? *Social Science Information*, *44*(4), 695-729. https://doi.org/10.1177/0539018405058216

Shen, X., Liu, W., Luo, Y., & Chen, Y. (2021). ITIN: Image-text interaction network for multimodal representation. *Proceedings of the 29th ACM International Conference on Multimedia*, 4321-4329. https://doi.org/10.1145/3474085.3475419

Zadeh, A., Chen, M., Poria, S., Cambria, E., & Morency, L. P. (2017). Tensor fusion network for multimodal sentiment analysis. *Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing*, 1103-1114. https://doi.org/10.18653/v1/D17-1115

---

**[Halaman selanjutnya: BAB 2 - Landasan Teori]**
