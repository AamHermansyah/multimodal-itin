# BAB 1
# PENDAHULUAN

---

## 1.1 Latar Belakang

Emosi merupakan elemen fundamental dalam psikologi manusia yang mendasari perilaku, pengambilan keputusan, dan interaksi sosial sehari-hari (Scherer, 2005). Dalam penelitian komputasi afektif, pemodelan emosi kini telah berkembang dari awalnya hanya label diskret menuju model dimensional seperti Valence-Arousal yang memetakan emosi dalam rentang kontinu kesenangan dan aktivasi (Russell, 1980). Penggunaan dimensi Valence-Arousal dinilai lebih mampu dalam menangkap nuansa emosional yang lebih rumit dan mendalam, yang sering kali tidak dapat diwakili secara akurat hanya melalui kategori emosi sederhana (Mohammad, 2016). Hal ini menjadi sangat penting terutama ketika saat berhadapan dengan ekspresi anak-anak yang memiliki kompleksitas afektif tinggi namun keterbatasan dalam komunikasi verbal secara langsung (Driessnack, 2005).

Anak-anak sering menggunakan aktivitas proyeksi diri seperti menggambar coretan visual untuk mengekspresikan kondisi internal dan representasi mental mereka (Jolley, 2010). Coretan ini dipengaruhi oleh persepsi, ingatan, dan pengalaman sosial anak, sehingga sangat membantu psikolog memahami kesejahteraan emosional mereka (Malchiodi, 1998). Beberapa penelitian menunjukkan bahwa anak-anak dapat menggambarkan emosi dasar mereka dengan isyarat grafis pada gambar figur manusia, dan kemampuan ini berkembang seiring usia (Brechet dkk., 2007). Namun, interpretasi manual oleh profesional seringkali memakan waktu yang lama, membutuhkan keterampilan khusus, dan rentan terhadap bias dan subjektivitas pengamat (Khlaif dkk., 2025; Fabris dkk., 2023). Tantangan utama dalam analisis otomatis adalah bagaimana mengekstraksi informasi laten dari elemen visual yang bersifat abstrak secara objektif dan efisien.

Upaya penelitian telah dilakukan oleh Ciftci dkk. (2025) yang memperkenalkan dataset KIDO mencakup 10.860 gambar coretan pindaian dari 5.430 siswa di negara Turki. Penelitian tersebut menunjukkan bahwa kecerdasan buatan mampu mendeteksi emosi anak dengan tingkat keberhasilan yang sangat baik, di mana penggunaan arsitektur CNN seperti DenseNet121 mampu mencapai skor F1 hingga 79,03% pada data gambar, serta model ALBERT berbasis transformer yang mencapai akurasi klasifikasi teks sebesar 97,47%. Namun, penelitian ini memiliki kekurangan utama yakni pendekatannya yang masih bersifat unimodal, di mana pengolahan gambar dan teks refleksi dilakukan secara independen sehingga hubungan timbal balik antar modalitas belum tereksplorasi. Keterbatasan ini menyebabkan sistem belum dapat menangkap konteks emosional secara utuh melalui sinkronisasi fitur visual-tekstual.

Di sisi lain, Zhu dkk. (2022) mengembangkan model multimodal Image-Text Interaction Network (ITIN) yang berfokus pada proses penyelarasan antara wilayah afektif pada citra dan representasi kata dalam teks melalui mekanisme interaksi lintas-modal, seperti cross-modal alignment dan adaptive cross-modal gating. Penelitian tersebut berhasil membuktikan efektivitas ITIN dalam menangkap interaksi lintas modalitas, di mana pada pengujian menggunakan dataset MVSA-Single, model ini mampu mencapai tingkat akurasi sebesar 75,19% dan skor F1 sebesar 74,97%, yang mengungguli metode state-of-the-art lainnya seperti MVAN. Keunggulan utama dari arsitektur ini terletak pada kemampuannya untuk menyelaraskan fragmen lokal dari modalitas yang berbeda secara otomatis sehingga dapat menyaring informasi yang tidak relevan. Namun, model ITIN yang dikembangkan masih memiliki kekurangan karena hanya terbatas pada klasifikasi sentimen diskret dan belum mengimplementasikan multimodal continuous emotion intensity secara langsung. Keterbatasan ini menyebabkan dimensi intensitas emosi yang lebih granular belum terwakili secara optimal dalam proses fusi modalitas.

Dalam implementasi sistem ITIN, penggunaan model ResNet sebagai pengekstraksi fitur visual memiliki keunggulan dalam melatih jaringan yang sangat dalam tanpa mengalami masalah degradasi gradien berkat shortcut connections, sehingga efektif untuk ekstraksi fitur tekstur pada gambar (He dkk., 2016). Namun, ResNet memiliki kekurangan yaitu kesulitan dalam menangkap hubungan spasial global dan dependensi jarak jauh antar elemen gambar jika dibandingkan dengan model berbasis transformer (Dosovitskiy dkk., 2021). Untuk pengolahan teks, model BERT memiliki kelebihan dalam menangkap konteks dua arah secara simultan yang menghasilkan akurasi klasifikasi teks yang sangat tinggi (Devlin dkk., 2019). Akan tetapi, BERT memiliki kekurangan berupa kebutuhan sumber daya komputasi yang sangat besar serta keterbatasan pada panjang urutan teks yang dapat diproses secara efisien dalam satu waktu (Poria dkk., 2017).

Kelemahan pada ResNet dalam menangkap hubungan spasial global dapat diatasi melalui penggabungan fitur global yang mengekstraksi konteks citra secara menyeluruh (Dosovitskiy dkk., 2021). Selain itu, efisiensi ekstraksi fitur lokal dapat ditingkatkan melalui teknik pendeteksian wilayah berbasis tinta (*ink-based region detection*) yang secara spesifik memisahkan area goresan dari latar belakang polos, sebagai alternatif yang lebih efisien dari metode pengenalan objek *bottom-up* konvensional (Anderson dkk., 2018) yang kurang cocok untuk gambar coretan abstrak anak. Sementara itu, keterbatasan model berbasis transformer dalam menangkap konteks urutan teks secara mendalam dapat diperkuat dengan penggunaan Bidirectional Gated Recurrent Unit (BiGRU) untuk merangkum informasi kontekstual yang lebih kaya (Poria dkk., 2017). Masalah penyelarasan antara elemen visual dan tekstual diatasi melalui mekanisme fusi lintas modal yang memanfaatkan *cross-modal attention* untuk menangkap korespondensi antara region gambar dan kata dalam teks. Selanjutnya, *adaptive cross-modal gating* digunakan untuk menggabungkan fitur secara adaptif sehingga dapat menyaring pasangan region–kata yang tidak selaras serta memperkuat interaksi informasi antar modalitas (Zhu dkk., 2022).

Arsitektur ITIN yang menggabungkan kedua modalitas tersebut memiliki kelebihan berupa kemampuan melakukan adaptive gating untuk menyaring informasi yang tidak selaras antara gambar dan teks, sehingga memperkuat sinyal relevan selama proses klasifikasi (Zhu dkk., 2022). Meski demikian, ITIN memiliki kekurangan yaitu performanya sangat bergantung pada kualitas deteksi wilayah objek (region proposals) di awal proses, dimana jika teks tidak mendeskripsikan elemen visual secara eksplisit, maka efektivitas penyelarasan akan menurun (Anderson dkk., 2018). Selain itu, kompleksitas model ini jauh lebih tinggi dibandingkan model fusi sederhana (Gandhi dkk., 2023).

Integrasi Valence-Arousal ke dalam kerangka Image-Text Interaction Network (ITIN) menjadi sangat penting karena model ITIN pada dasarnya dirancang untuk menyelaraskan fitur modalitas yang berbeda secara adaptif, namun masih sering terbatas pada label emosi yang kaku. Dengan menyatukan dimensi kontinu ini, sistem dapat menangkap kedalaman sentimen yang lebih luas, sehingga menjawab kebutuhan akan analisis yang lebih sensitif terhadap konteks emosional anak. Penggunaan model dimensional Valence-Arousal memiliki kelebihan utama dalam menyediakan representasi matematis yang mampu membedakan emosi dengan tingkat intensitas yang bervariasi meskipun berada dalam kategori yang sama (Lee dkk., 2022). Namun, model ini juga memiliki kekurangan berupa tingkat kompleksitas yang tinggi dalam proses anotasi data dan interpretasi fitur jika dibandingkan dengan kategori diskret (Buechel & Hahn, 2017).

Berdasarkan kesenjangan tersebut, penelitian ini mengusulkan sebuah model klasifikasi emosi pada coretan anak dengan mengintegrasikan fitur afektif kontinu Valence-Arousal ke dalam multimodal ITIN. Kebaruan dari penelitian ini terletak pada penggabungan tiga sumber informasi utama, yakni fitur visual dari gambar, fitur tekstual dari refleksi anak, dan nilai Valence-Arousal sebagai fitur pengayaan. Pendekatan ini diharapkan dapat menghasilkan sistem pendeteksi emosi yang lebih robust, akurat, dan mampu menangkap intensitas perasaan anak secara lebih objektif untuk membantu praktisi pendidikan maupun kesehatan mental.

---

## 1.2 Rumusan Masalah

Berdasarkan latar belakang tersebut, rumusan masalah dalam penelitian ini adalah:
1. Bagaimana mengembangkan arsitektur klasifikasi emosi coretan anak berbasis ITIN dengan integrasi Valence-Arousal guna mengatasi subjektivitas interpretasi manual dan keterbatasan model emosi diskret?
2. Bagaimana pengaruh integrasi fitur afektif kontinu Valence-Arousal terhadap peningkatan akurasi dan pemahaman nuansa emosional dibandingkan dengan model multimodal standar?
3. Sejauh mana model yang diusulkan mampu menyelaraskan interaksi antara elemen visual pada gambar coretan dan teks refleksi anak untuk menentukan label emosi yang tepat?

---

## 1.3 Tujuan Penelitian

Berdasarkan rumusan masalah yang telah diuraikan, tujuan dari penelitian ini yaitu sebagai berikut:
1. Membangun model klasifikasi emosi multimodal yang mengintegrasikan fitur Valence-Arousal pada arsitektur ITIN untuk mengolah data gambar dan teks coretan anak.
2. Mengevaluasi performa sistem dalam mengklasifikasikan emosi menjadi kelas happy dan sad dengan tingkat akurasi yang lebih optimal melalui pengayaan fitur afektif kontinu.
3. Membuktikan efektivitas mekanisme cross-modal interaction dalam menyelaraskan pesan emosional antara gambar dan tulisan refleksi anak pada dataset KIDO.

---

## 1.4 Manfaat Penelitian

Adapun manfaat dari penelitian ini yaitu:
1. Memberikan kontribusi teoritis pada ranah affective computing mengenai pentingnya pemodelan emosi dimensional dalam memperkuat sistem inferensi multimodal.
2. Menghasilkan purwarupa sistem pendeteksi dini (screening) masalah kesehatan mental anak yang lebih objektif melalui analisis coretan visual.
3. Memberikan referensi teknis bagi pengembang kecerdasan buatan dalam merancang sistem yang mampu memahami intensitas afeksi pada lintas domain aplikasi.

---

## 1.5 Batasan Masalah

Untuk menjaga fokus dan kelayakan penelitian, ditetapkan batasan-batasan sebagai berikut:
1. Penelitian ini menggunakan dataset publik KIDO dengan fokus pada dua kategori emosi utama saja, yaitu happy dan sad.
2. Modalitas masukan terbatas pada gambar pindaian coretan tangan anak dan transkripsi teks refleksi dalam bahasa Inggris.
3. Fitur Valence-Arousal diekstrak menggunakan model eksternal yang telah dilatih pada korpus emosi standar (seperti EmoBank).
4. Evaluasi performa model dilakukan menggunakan metrik standar berupa akurasi, presisi, recall, dan skor F1 pada subset data uji sebesar 15%.
5. Populasi target dan sampel data yang mendasari hasil validasi hanya mempresentasikan individu pembuat coretan yang berada direntang populasi uji anak usia 6-14 tahun sesuai rekam jejak bawaan dataset. 

---

## Daftar Pustaka

Anderson, P., He, X., Buehler, C., Teney, D., Johnson, M., Gould, S., & Zhang, L. (2018). Bottom-up and top-down attention for image captioning and visual question answering. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 6077–6086. https://doi.org/10.1109/CVPR.2018.00636

Brechet, C., Picard, D., & Baldy, R. (2007). Expression of the emotions in the drawing of a man by the child from 5 to 11 years of age [Article in French]. *Canadian Journal of Experimental Psychology/Revue canadienne de psychologie expérimentale*, 61(2), 142–153. https://doi.org/10.1037/cjep2007015

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. In *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 2, Short Papers* (pp. 578–585). Association for Computational Linguistics. https://aclanthology.org/E17-2092/

Çiftçi, S., Karci, H., Karaca, N., Söylemez, B., & Koçakoğlu, H. (2025). Emotion analysis of children’s drawings. *IEEE Access*, 13, 159730–159748. https://doi.org/10.1109/ACCESS.2025.3606359

Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics*, 4171–4186. https://doi.org/10.18653/v1/N19-1423

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16×16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations (ICLR)*. https://research.google/pubs/an-image-is-worth-16x16-words-transformers-for-image-recognition-at-scale/

Driessnack, M. (2005). Children's drawings as facilitators of communication: A meta-analysis. *Journal of Pediatric Nursing*, 20(6), 415–423. https://doi.org/10.1016/j.pedn.2005.03.011

Fabris, M. A., Lange-Küttner, C., Shiakou, M., & Longobardi, C. (2023). Editorial: Children's drawings: evidence-based research and practice. *Frontiers in Psychology*, 14, 1250556. https://doi.org/10.3389/fpsyg.2023.1250556

Gandhi, A., Adhvaryu, K., Poria, S., Cambria, E., & Hussain, A. (2023). Multimodal sentiment analysis: A systematic review of history, datasets, multimodal fusion methods, applications, challenges and future directions. *Information Fusion*, 91, 424–444. https://doi.org/10.1016/j.inffus.2022.09.025

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778. https://doi.org/10.1109/CVPR.2016.90

Jolley, R. P. (2010). *Children and pictures: Drawing and understanding*. Wiley-Blackwell.

Khlaif, A. I., Naceur, M. S., & Kherallahr, M. (2025). AI-driven classification of children’s drawings for pediatric psychological evaluation: An ensemble deep learning approach. *Journal of Robotics and Control*, 6(1), 124–139. https://doi.org/10.18196/jrc.v6i1.23302

Lee, L.-H., Li, J.-H., & Yu, L.-C. (2022). Chinese EmoBank: Building valence-arousal resources for dimensional sentiment analysis. *ACM Transactions on Asian and Low-Resource Language Information Processing*, 21(4), Article 65, 1–18. https://doi.org/10.1145/3489141

Malchiodi, C. A. (1998). *Understanding children's drawings*. Guilford Press.

Mohammad, S. M. (2016). Sentiment analysis: Detecting valence, emotions, and other affectual states from text. In *Emotion Measurement* (pp. 201–237). Elsevier. https://doi.org/10.1016/B978-0-08-100508-8.00009-6

Poria, S., Cambria, E., Bajpai, R., & Hussain, A. (2017). A review of affective computing: From unimodal analysis to multimodal fusion. *Information Fusion*, 37, 98–125. https://doi.org/10.1016/j.inffus.2017.02.003

Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, 39(6), 1161–1178. https://doi.org/10.1037/h0077714

Scherer, K. R. (2005). What are emotions? And how can they be measured? *Social Science Information*, 44(4), 695–729. https://doi.org/10.1177/0539018405058216

Zhu, T., Li, L., Yang, J., Zhao, S., Liu, H., & Qian, J. (2022). Multimodal Sentiment Analysis With Image-Text Interaction Network. *IEEE Transactions on Multimedia*, 25, 3375–3387. https://doi.org/10.1109/TMM.2022.3160060

---

**[Halaman selanjutnya: BAB 2 - Landasan Teori]**
