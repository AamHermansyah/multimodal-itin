# BAB 1
# PENDAHULUAN

---

## 1.1 Latar Belakang

Emosi merupakan sekumpulan perubahan yang saling terkait dan tersinkronisasi pada kondisi sebagian besar atau seluruh subsistem organisme, yang muncul sebagai respons terhadap evaluasi peristiwa stimulus yang relevan bagi kepentingan utama individu (Scherer, 2005). Dalam penelitian komputasi afektif pemodelan emosi kini telah berkembang dari awalnya hanya label diskret menuju model dimensional seperti *Valence-Arousal* yang memetakan emosi dalam rentang kontinu kesenangan dan aktivasi (Boateng dkk., 2022). Penggunaan dimensi VA dinilai lebih mampu dalam memetakan kondisi emosional, karena semua emosi dapat dipahami melalui berbagai tingkatan valensi (tingkat kesenangan) dan *arousal* (tingkat aktivasi) yang bervariasi (Pinto dkk., 2019). Hal ini menjadi sangat penting terutama ketika saat berhadapan dengan ekspresi anak-anak yang memiliki kompleksitas afektif tinggi namun keterbatasan dalam komunikasi verbal secara langsung.

Saat ini terdapat minat yang semakin besar pada anak-anak terhadap penggunaan menggambar yang dijadikan sebagai sarana untuk memfasilitasi komunikasinya dalam mengekspresikan kondisi internal dan representasi mental mereka, di mana gambar tersebut dipandang sebagai pintu yang mengundang akses lebih dalam menuju dunia anak (Driessnack, 2005). Melalui coretan gambar juga anak tidak sekadar merepresentasikan salinan realistis dari dunia luar melainkan menggambarkan apa yang mereka rasakan, pikirkan, dan ketahui tentang realitas di sekitarnya (Quaglia dkk., 2015). Beberapa penelitian telah menunjukkan bahwa anak-anak dapat menggambarkan emosi dasar mereka dengan isyarat grafis pada gambar figur manusia dan kemampuan ini berkembang menjadi lebih kompleks seiring usia (Brechet dkk., 2007). Sayangnya, analisis gambar secara tradisional oleh profesional seringkali bersifat subjektif dan memakan waktu yang lama, sehingga penerapan kecerdasan buatan untuk melakukan interpretasi menjadi alternatif yang menjanjikan (Khlaif dkk., 2025). Terlepas dari itu, terdapat tantangan utama dalam analisis otomatis yaitu bagaimana mengekstraksi informasi penting dari elemen visual yang bersifat abstrak secara objektif dan efisien.

Upaya penelitian telah dilakukan oleh Çiftçi dkk. (2025) yang memperkenalkan dataset KIDO mencakup 10.860 gambar coretan pindaian dari 5.430 siswa di negara Turki. Penelitian tersebut menunjukkan bahwa kecerdasan buatan mampu mendeteksi emosi anak dengan tingkat keberhasilan yang sangat baik, di mana penggunaan arsitektur CNN seperti DenseNet121 mampu mencapai skor F1 hingga 79,03% pada data gambar, serta model ALBERT berbasis transformer yang mencapai akurasi klasifikasi teks sebesar 97,47%. Namun, penelitian ini masih memiliki kekurangan yakni pendekatannya yang masih bersifat unimodal di mana pengolahan gambar dan teks refleksi dilakukan secara independen sehingga hubungan timbal balik antar modalitas belum tereksplorasi. Keterbatasan ini menyebabkan sistem belum dapat menangkap konteks emosional secara utuh melalui sinkronisasi fitur visual-tekstual.

Di sisi lain, Zhu dkk. (2022) telah mengembangkan model multimodal bernama *Image-Text Interaction Network* (ITIN) yang berfokus pada proses penyelarasan antara wilayah afektif pada citra dan representasi kata dalam teks melalui mekanisme interaksi lintas-modal seperti *cross-modal alignment* dan *adaptive cross-modal gating*. Penelitian tersebut berhasil membuktikan efektivitas ITIN dalam menangkap interaksi lintas modalitas di mana pada pengujian menggunakan dataset MVSA-Single, model ini mampu mencapai tingkat akurasi sebesar 75,19% dan skor F1 sebesar 74,97%, yang mengungguli metode *state-of-the-art* lainnya seperti MVAN. Keunggulan utama dari arsitektur ini terletak pada kemampuannya untuk menyelaraskan fragmen lokal dari modalitas yang berbeda secara otomatis sehingga dapat menyaring informasi yang tidak relevan. Namun, model ITIN yang dikembangkan ini juga masih memiliki kekurangan karena hanya terbatas pada klasifikasi sentimen diskret dan belum mengimplementasikan multimodal untuk intensitas emosi lanjutan secara langsung. Keterbatasan ini menyebabkan dimensi intensitas emosi yang lebih granular belum terwakili secara optimal dalam proses fusi modalitas.

Meskipun arsitektur ITIN telah menunjukkan keunggulan dalam menangkap interaksi lintas modalitas melalui cross-modal alignment dan adaptive cross-modal gating, mekanisme cross-modal attention yang digunakan masih bersifat single-stage di mana proses penyelarasan fitur visual dan tekstual hanya dilakukan pada satu tahap interaksi tanpa adanya pemurnian fitur secara bertahap sebelum fusi akhir. Akibatnya, fitur dari masing-masing modalitas yang masuk ke dalam modul interaksi belum melalui proses penguatan representasi yang cukup sehingga noise intramodal yang belum tersaring berpotensi mengganggu kualitas penyelarasan lintas modal dan melemahkan sinyal afektif yang relevan. Pendekatan two-stage attention yang diusulkan oleh Zhang dkk. (2025) dalam arsitektur TAG-fusion dapat mengatasi keterbatasan ini di mana interaksi antarmodalitas tidak dilakukan sekaligus dalam satu tahap melainkan dipisah menjadi tahap penguatan fitur intramodal terlebih dahulu sebelum dilanjutkan dengan tahap interaksi lintas modal yang lebih mendalam.

Dalam implementasi arsitektur ITIN, penggunaan model ResNet sebagai pengekstraksi fitur visual memiliki keunggulan dalam melatih jaringan yang sangat dalam tanpa mengalami masalah degradasi gradien berkat *skip connections*, sehingga efektif untuk ekstraksi fitur tekstur pada gambar (He dkk., 2016). Namun, arsitektur CNN seperti ResNet memiliki keterbatasan dalam menangkap hubungan spasial global dan dependensi jarak jauh karena bias induktif yang bersifat lokal (Dosovitskiy dkk., 2021). Sementara itu, penggunaan model BERT sebagai pengolahan teks memiliki kelebihan dalam menangkap konteks dua arah secara simultan yang menghasilkan akurasi klasifikasi teks yang sangat tinggi (Devlin dkk., 2019). Akan tetapi, BERT memiliki kekurangan berupa kebutuhan sumber daya komputasi yang sangat besar serta keterbatasan dalam memproses urutan teks yang panjang secara efisien, karena mekanisme *self-attention* pada *Transformer* memiliki kompleksitas komputasi kuadratik terhadap panjang urutan input (Zhao dkk., 2022).

Keterbatasan ResNet dalam menangkap hubungan spasial global dapat diatasi melalui penggunaan mekanisme *attention* yang memungkinkan model untuk mengintegrasikan informasi dari seluruh konteks citra secara menyeluruh (Dosovitskiy dkk., 2021). Selain itu, efisiensi ekstraksi fitur lokal dapat ditingkatkan melalui deteksi wilayah berbasis *bounding box* yang memfokuskan model pada elemen visual yang relevan, sehingga informasi pada gambar dapat ditangkap secara lebih objektif (Anderson dkk., 2018). Di sisi lain, keterbatasan model berbasis transformer dalam menangkap konteks urutan teks secara mendalam dapat diperkuat dengan penggunaan *Bidirectional Gated Recurrent Unit* (BiGRU) untuk merangkum informasi kontekstual yang lebih kaya, karena mampu menangkap dependensi dua arah dari urutan teks sehingga meningkatkan pemodelan konteks (Han dkk., 2022).

Arsitektur ITIN yang menggabungkan kedua modalitas tersebut memiliki kelebihan berupa kemampuan melakukan *Cross-Modal Attention* dan *Adaptive Gating* untuk menyaring informasi yang tidak selaras antara gambar dan teks sehingga memperkuat sinyal relevan selama proses klasifikasi (Bin Saeed & Cha, 2025; Zhu dkk., 2022). Meskipun demikian, sistem ini memiliki keterbatasan karena performanya sangat bergantung pada kualitas deteksi wilayah objek (*region proposals*) dimana efektivitas penyelarasan emosional akan menurun jika konteks tekstual tidak secara spesifik merujuk pada fitur visual yang berhasil diidentifikasi oleh detektor objek di awal proses (Anderson dkk., 2018).

Integrasi VA ke dalam kerangka multimodal *Image-Text Interaction Network* (ITIN) menjadi sangat penting karena model ini pada dasarnya dirancang untuk menyelaraskan fitur modalitas yang berbeda secara adaptif namun masih sering terbatas pada label emosi yang kaku. Dengan menyatukan dimensi kontinu ini, model ITIN mampu menangkap kedalaman sentimen yang lebih luas sehingga menjawab kebutuhan akan analisis yang lebih sensitif terhadap konteks emosional anak. Penggunaan model dimensional VA memiliki kelebihan utama dalam menyediakan analisis sentimen yang lebih mendalam dengan merepresentasikan kondisi afektif sebagai nilai numerik kontinu dalam ruang koordinat yang memungkinkan pembedaan emosi secara lebih presisi dibandingkan pendekatan kategori diskrit (Lee dkk., 2022).

Berdasarkan kesenjangan tersebut, penelitian ini mengusulkan sebuah pengembangan model multimodal untuk klasifikasi emosi pada coretan anak dengan mengintegrasikan fitur afektif kontinu *Valence-Arousal* (VA) ke dalam arsitektur ITIN. Kebaruan dari penelitian ini terletak pada penggabungan tiga sumber informasi utamanya yaitu fitur visual dari gambar, fitur tekstual dari refleksi anak, dan nilai VA sebagai fitur pengayaan. Pendekatan ini diharapkan dapat menghasilkan sistem pendeteksi emosi yang lebih robust, akurat, dan mampu menangkap intensitas perasaan anak secara lebih objektif untuk membantu praktisi pendidikan maupun kesehatan mental.

---

## 1.2 Rumusan Masalah

Berdasarkan latar belakang tersebut, rumusan masalah dalam penelitian ini adalah sebagai berikut:
1. Bagaimana mengembangkan arsitektur klasifikasi emosi coretan anak berbasis *Image-Text Interaction Network* dengan integrasi *Valence-Arousal* dalam mengatasi subjektivitas interpretasi manual dan keterbatasan model emosi diskret?
2. Bagaimana pengaruh integrasi fitur afektif kontinu *Valence-Arousal* terhadap peningkatan akurasi dan pemahaman nuansa emosional dibandingkan dengan model multimodal standar?
3. Sejauh mana model yang diusulkan mampu menyelaraskan interaksi antara elemen visual pada gambar coretan dan teks refleksi anak untuk menentukan label emosi yang tepat?

---

## 1.3 Tujuan Penelitian

Berdasarkan rumusan masalah yang telah diuraikan, tujuan dari penelitian ini adalah sebagai berikut:
1. Membangun model klasifikasi emosi multimodal yang mengintegrasikan fitur *Valence-Arousal* pada arsitektur ITIN untuk mengolah data gambar dan teks coretan anak.
2. Mengevaluasi performa model dalam mengklasifikasikan emosi menjadi kelas *happy* dan *sad* dengan tingkat akurasi yang lebih optimal melalui pengayaan fitur afektif kontinu.
3. Membuktikan efektivitas mekanisme *cross-modal interaction* dalam menyelaraskan pesan emosional antara gambar dan tulisan refleksi anak pada dataset KIDO.

---

## 1.4 Manfaat Penelitian

Penelitian ini memberikan sejumlah manfaat dalam ranah keilmuan dan berikut merupakan manfaat secara teoritis yaitu:
1. Memberikan kontribusi teoritis pada ranah *affective computing* mengenai pentingnya pemodelan emosi dimensional dalam memperkuat sistem inferensi multimodal.
2. Menghasilkan sistem pendeteksi dini (*screening*) masalah kesehatan mental anak yang lebih objektif melalui analisis coretan visual.
3. Memberikan referensi teknis bagi pengembang kecerdasan buatan dalam merancang sistem yang mampu memahami intensitas afeksi pada lintas domain aplikasi.

Adapun manfaat secara praktis dari penelitian ini dijabarkan dalam beberapa poin sebagai berikut:
1. Menyediakan sebuah purwarupa (berupa Web API) alat bantu skrining awal (*assistive tool*) pendeteksi kondisi emosional yang objektif dan non-intrusif berbasis aktivitas menggambar untuk anak-anak usia sekolah dasar (SD) hingga menengah pertama (SMP).
2. Memfasilitasi praktisi pendidikan di lingkungan keseharian anak—seperti Guru Bimbingan Konseling (BK), Wali Kelas, dan Orang Tua—dengan informasi afektif yang kaya (prediksi kelas, nilai VA, dan deskripsi emosi) sebagai jembatan untuk membuka komunikasi empatik dengan anak yang kesulitan berekspresi secara verbal.

---

## 1.5 Batasan Masalah

Untuk menjaga fokus dan kelayakan penelitian, ditetapkan batasan-batasan sebagai berikut:
1. Penelitian ini menggunakan dataset publik KIDO (Çiftçi dkk., 2025) dengan fokus pada dua kategori emosi utama saja, yaitu happy dan sad.
2. Modalitas masukan terbatas pada gambar pindaian coretan tangan anak dan transkripsi teks refleksi dalam bahasa Inggris.
3. Fitur *Valence-Arousal* diekstrak menggunakan model eksternal yang telah dilatih pada korpus emosi standar yaitu EmoBank (Buechel & Hahn, 2017).
4. Evaluasi performa model dilakukan menggunakan metrik standar berupa akurasi, presisi, recall, dan skor F1 pada subset data uji sebesar 15% (Çiftçi dkk., 2025).
5. Populasi target dan sampel data yang mendasari hasil validasi hanya mempresentasikan individu pembuat coretan yang berada direntang populasi uji anak usia 6-14 tahun sesuai rekam jejak bawaan dataset (Çiftçi dkk., 2025).
6. Penelitian ini tidak mempertimbangkan spektrum warna sebagai fitur analisis emosi karena ekstraksi fitur visual dilakukan melalui pendekatan berbasis region (Zhu dkk., 2022).

---

## Daftar Pustaka

Anderson, P., He, X., Buehler, C., Teney, D., Johnson, M., Gould, S., & Zhang, L. (2018). Bottom-up and top-down attention for image captioning and visual question answering. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 6077–6086. https://doi.org/10.1109/CVPR.2018.00636

Bin Saeed, Q., & Cha, Y. (2025). Multi-modal deep-attention-BiLSTM based early detection of mental health issues using social media posts. *Scientific Reports, 15*(1), 35152. https://doi.org/10.1038/s41598-025-19141-0

Boateng, G., Santhanam, P., Fleisch, E., Lüscher, J., Pauly, T., Scholz, U., Bodenmann, G., & Kowatsch, T. (2022). "Are you okay, honey?": Recognizing emotions among couples managing diabetes in daily life using multimodal real-world smartwatch data. arXiv. https://doi.org/10.48550/arXiv.2208.08909

Brechet, C., Picard, D., & Baldy, R. (2007). Expression des émotions dans le dessin d'un homme chez l'enfant de 5 à 11 ans. *Canadian Journal of Experimental Psychology / Revue canadienne de psychologie expérimentale, 61*(2), 142–153. https://doi.org/10.1037/cjep2007015

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. In *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 2, Short Papers (pp. 578–585)*. Association for Computational Linguistics. https://aclanthology.org/E17-2092/

Çiftçi, S., Karci, H., Karaca, N., Söylemez, B., & Koçakoğlu, H. (2025). Emotion analysis of children's drawings. *IEEE Access*, 13, 159730–159748. https://doi.org/10.1109/ACCESS.2025.3606359

Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics*, 4171–4186. https://doi.org/10.18653/v1/N19-1423

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). *An image is worth 16×16 words: Transformers for image recognition at scale*. arXiv. https://doi.org/10.48550/arXiv.2010.11929

Driessnack, M. (2005). Children's drawings as facilitators of communication: A meta-analysis. *Journal of Pediatric Nursing*, 20(6), 415–423. https://doi.org/10.1016/j.pedn.2005.03.011

Han, D., Tohti, T., & Hamdulla, A. (2022). Attention-Based Transformer-BiGRU for Question Classification. *Information*, *13*(5), 214. https://doi.org/10.3390/info13050214

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778. https://doi.org/10.1109/CVPR.2016.90

Khlaif, A. I., Naceur, M. S., & Kherallahr, M. (2025). AI-driven classification of children's drawings for pediatric psychological evaluation: An ensemble deep learning approach. *Journal of Robotics and Control*, 6(1), 124–139. https://doi.org/10.18196/jrc.v6i1.23302

Lee, L.-H., Li, J.-H., & Yu, L.-C. (2022). Chinese EmoBank: Building valence-arousal resources for dimensional sentiment analysis. *ACM Transactions on Asian and Low-Resource Language Information Processing*, 21(4), Article 65, 1–18. https://doi.org/10.1145/3489141

Pinto, J., Fred, A., & Silva, H. P. (2019). Biosignal-Based Multimodal Emotion Recognition in a Valence-Arousal Affective Framework Applied to Immersive Video Visualization. *2019 41st Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC)*, 3577-3583. https://doi.org/10.1109/EMBC.2019.8856950

Quaglia, R., Longobardi, C., Iotti, N. O., & Prino, L. E. (2015). A new theory on children's drawings: Analyzing the role of emotion and movement in graphical development. *Infant Behavior and Development, 39*, 81–91. https://doi.org/10.1016/j.infbeh.2015.02.009

Scherer, K. R. (2005). What are emotions? And how can they be measured? *Social Science Information*, 44(4), 695–729. https://doi.org/10.1177/0539018405058216

Zhao, J., Wang, Y., Bao, J., Wu, Y., & He, X. (2022). Fine- and coarse-granularity hybrid self-attention for efficient BERT. *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)*, 4811–4820. https://doi.org/10.18653/v1/2022.acl-long.330

Zhu, T., Li, L., Yang, J., Zhao, S., Liu, H., & Qian, J. (2022). Multimodal Sentiment Analysis With Image-Text Interaction Network. *IEEE Transactions on Multimedia*, 25, 3375–3387. https://doi.org/10.1109/TMM.2022.3160060

---

**[Halaman selanjutnya: BAB 2 - Landasan Teori]**
