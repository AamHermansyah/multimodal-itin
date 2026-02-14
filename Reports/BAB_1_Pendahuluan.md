# BAB 1
# PENDAHULUAN

---

## 1.1 Latar Belakang

Emosi merupakan aspek fundamental dalam kehidupan manusia yang memengaruhi perilaku, pengambilan keputusan, dan interaksi sosial (Scherer, 2005). Kemampuan untuk mengenali dan memahami emosi, baik pada diri sendiri maupun orang lain, menjadi keterampilan penting dalam berbagai konteks, termasuk pendidikan, kesehatan mental, dan pengembangan anak (Malchiodi, 1998). Pada anak-anak, ekspresi emosi seringkali tidak dapat diungkapkan secara verbal dengan baik, sehingga diperlukan pendekatan alternatif untuk memahami kondisi emosional mereka (Driessnack, 2005).

Gambar coretan anak (*children's drawings*) telah lama digunakan sebagai alat asesmen psikologis karena anak-anak cenderung mengekspresikan perasaan dan emosi mereka melalui aktivitas menggambar (Malchiodi, 1998; Koppitz, 1968). Penelitian dalam bidang psikologi perkembangan menunjukkan bahwa elemen-elemen visual dalam gambar anak, seperti penggunaan warna, bentuk, dan komposisi, dapat merepresentasikan kondisi emosional anak (Burkitt et al., 2003; Jolley et al., 2004). Namun, analisis gambar anak secara manual oleh psikolog atau konselor membutuhkan waktu yang lama dan subjektivitas yang tinggi (Brechet et al., 2007).

Perkembangan teknologi *Artificial Intelligence* (AI), khususnya *deep learning*, membuka peluang untuk mengotomatisasi proses klasifikasi emosi pada gambar coretan anak (LeCun et al., 2015). Beberapa penelitian sebelumnya telah mencoba mengembangkan sistem klasifikasi emosi berbasis gambar anak menggunakan pendekatan *Convolutional Neural Network* (CNN) dengan hasil yang menjanjikan (Çiftçi et al., 2021; Sauter et al., 2020). Çiftçi et al. (2021) mengembangkan dataset KIDO (*Children's Drawings Dataset*) yang berisi 10.860 gambar coretan dari 5.430 siswa berusia 6-14 tahun dan menerapkan arsitektur CNN untuk klasifikasi emosi *happy* dan *sad*.

Namun, pendekatan berbasis CNN pada penelitian-penelitian tersebut memiliki keterbatasan karena hanya memanfaatkan informasi visual dari gambar tanpa mempertimbangkan konteks tekstual yang menyertai gambar (Baltrusaitis et al., 2019). Pada kenyataannya, dataset KIDO menyediakan tidak hanya gambar, tetapi juga teks refleksi yang ditulis anak-anak untuk menjelaskan mengapa gambar mereka merepresentasikan emosi tertentu (Çiftçi et al., 2021). Informasi tekstual ini sangat berharga karena dapat memberikan konteks yang tidak dapat ditangkap hanya dari analisis visual semata (Kiela et al., 2019).

Pendekatan **multimodal learning** muncul sebagai solusi untuk mengintegrasikan informasi dari berbagai modalitas (visual dan tekstual) guna menghasilkan representasi yang lebih kaya dan akurat (Baltrusaitis et al., 2019; Liang et al., 2022). Dalam konteks klasifikasi emosi, pendekatan multimodal telah terbukti memberikan performa yang lebih baik dibandingkan pendekatan unimodal pada berbagai dataset benchmark (Gandhi et al., 2022; Zadeh et al., 2017).

Salah satu arsitektur multimodal yang efektif adalah **ITIN (Image-Text Interaction Network)** yang dikembangkan oleh Shen et al. (2021). ITIN menggunakan mekanisme *cross-modal attention* untuk menyelaraskan informasi visual dan tekstual, memungkinkan model untuk menangkap interaksi kompleks antar modalitas. Arsitektur ini telah menunjukkan performa unggul pada tugas-tugas multimodal seperti *image retrieval* dan *visual question answering* (Shen et al., 2021). Keunggulan ITIN terletak pada kemampuannya untuk melakukan *two-stage alignment* dan *adaptive gating* yang dapat memfilter noise dan memperkuat sinyal relevan dari setiap modalitas.

Selain pendekatan multimodal, representasi emosi juga dapat diperkaya dengan menggunakan model emosi dimensional. **Russell (1980)** mengusulkan *Circumplex Model of Affect* yang merepresentasikan emosi dalam dua dimensi kontinu: **Valence** (tingkat kesenangan) dan **Arousal** (tingkat aktivasi). Model ini telah diadopsi secara luas dalam penelitian *affective computing* karena mampu menangkap nuansa emosi yang tidak dapat direpresentasikan oleh label diskret (Mohammad, 2016; Buechel & Hahn, 2017). Integrasi fitur Valence-Arousal ke dalam sistem klasifikasi emosi berpotensi meningkatkan akurasi karena menyediakan informasi afektif yang lebih granular (Poria et al., 2017).

Berdasarkan uraian di atas, penelitian ini mengusulkan pengembangan sistem klasifikasi emosi berbasis gambar coretan anak dengan pendekatan multimodal menggunakan arsitektur ITIN yang diperkaya dengan fitur Valence-Arousal. Kebaruan penelitian ini terletak pada integrasi tiga sumber informasi: (1) fitur visual dari gambar, (2) fitur tekstual dari teks refleksi anak, dan (3) fitur afektif dari nilai Valence-Arousal. Pendekatan ini diharapkan dapat mengatasi keterbatasan penelitian sebelumnya yang hanya menggunakan pendekatan unimodal dengan label emosi diskret.

Sesuai dengan rancangan pada BAB II dan BAB III, keluaran utama sistem tetap berupa klasifikasi emosi diskret (kelas *happy* dan *sad*). Nilai Valence-Arousal digunakan sebagai fitur pengayaan kontinu untuk memperkuat representasi emosi, bukan sebagai pengganti target klasifikasi utama.

---

## 1.2 Rumusan Masalah

Berdasarkan latar belakang yang telah diuraikan, rumusan masalah dalam penelitian ini adalah:

1. Bagaimana mengembangkan sistem klasifikasi emosi berbasis gambar coretan anak yang mengintegrasikan fitur visual, tekstual, dan Valence-Arousal menggunakan arsitektur ITIN?

2. Apakah integrasi fitur Valence-Arousal dapat meningkatkan akurasi klasifikasi emosi dibandingkan dengan pendekatan yang hanya menggunakan fitur visual dan tekstual?

3. Bagaimana performa sistem yang dikembangkan dibandingkan dengan baseline ITIN tanpa fitur Valence-Arousal?

---

## 1.3 Tujuan Penelitian

Tujuan penelitian ini adalah:

1. **Tujuan Umum**: Mengembangkan sistem klasifikasi emosi diskret berbasis gambar coretan anak dengan pendekatan multimodal yang mengintegrasikan fitur Valence-Arousal sebagai pengayaan kontinu.

2. **Tujuan Khusus**:
   - Mengimplementasikan arsitektur ITIN (Image-Text Interaction Network) untuk fusi informasi visual dan tekstual dari gambar coretan anak.
   - Mengembangkan model regresi Valence-Arousal berbasis RoBERTa untuk mengekstrak fitur afektif dari teks refleksi anak.
   - Mengintegrasikan fitur Valence-Arousal ke dalam arsitektur ITIN untuk memperkaya representasi emosi.
   - Mengevaluasi performa sistem yang dikembangkan menggunakan metrik klasifikasi standar dan membandingkannya dengan baseline.

---

## 1.4 Manfaat Penelitian

### 1.4.1 Manfaat Teoritis

1. **Kontribusi Ilmiah**: Penelitian ini berkontribusi pada bidang *affective computing* dan *multimodal learning* dengan mengusulkan pendekatan baru yang mengintegrasikan fitur Valence-Arousal ke dalam arsitektur multimodal untuk klasifikasi emosi pada gambar anak.

2. **Pengayaan Literatur**: Hasil penelitian dapat memperkaya literatur tentang klasifikasi emosi berbasis gambar coretan anak, khususnya dalam konteks pendekatan multimodal.

3. **Validasi Model Dimensional**: Penelitian ini dapat memvalidasi efektivitas model emosi dimensional (Russell, 1980) dalam konteks klasifikasi otomatis.

### 1.4.2 Manfaat Praktis

1. **Asesmen Psikologis**: Sistem yang dikembangkan dapat digunakan sebagai alat bantu dalam asesmen psikologis anak, membantu psikolog dan konselor untuk mendeteksi kondisi emosional anak secara lebih efisien.

2. **Pendidikan**: Guru dan pendidik dapat memanfaatkan sistem untuk memahami kondisi emosional siswa melalui aktivitas menggambar di kelas.

3. **Kesehatan Mental Anak**: Sistem dapat digunakan untuk *screening* awal kondisi kesehatan mental anak, terutama untuk mendeteksi tanda-tanda depresi atau kecemasan.

4. **Pengembangan Teknologi**: Penelitian ini menyediakan *baseline* dan metodologi yang dapat diadopsi untuk pengembangan sistem klasifikasi emosi pada domain serupa.

---

## 1.5 Batasan Masalah

Untuk menjaga fokus dan kelayakan penelitian, ditetapkan batasan-batasan sebagai berikut:

1. **Dataset**: Penelitian ini menggunakan dataset KIDO (Çiftçi et al., 2021) yang berisi gambar coretan anak dengan dua kelas emosi: *happy* dan *sad*.

2. **Modalitas**: Sistem hanya memproses dua modalitas input: (1) gambar coretan anak dan (2) teks refleksi berbahasa Inggris.

3. **Arsitektur**: Arsitektur yang digunakan adalah modifikasi ITIN (Shen et al., 2021) dengan penambahan komponen Valence-Arousal.

4. **Fitur VA**: Nilai Valence-Arousal diperoleh dari model regresi yang dilatih pada dataset EmoBank (Buechel & Hahn, 2017), bukan dari anotasi manual.

5. **Evaluasi**: Evaluasi dilakukan pada set uji yang telah ditentukan sebelumnya (15% dari total data) dengan metrik standar klasifikasi.

6. **Bahasa**: Pemrosesan teks terbatas pada bahasa Inggris sesuai dengan bahasa yang digunakan dalam dataset.

7. **Rentang Usia**: Penelitian ini fokus pada gambar coretan dari anak-anak berusia 6-14 tahun sesuai dengan karakteristik dataset KIDO.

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
