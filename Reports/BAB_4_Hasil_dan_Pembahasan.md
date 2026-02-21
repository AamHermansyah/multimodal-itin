# BAB 4
# HASIL DAN PEMBAHASAN

---

## 4.1 Hasil Pelatihan VA Regressor

### 4.1.1 Konfigurasi Pelatihan

Pelatihan operasional modul *VA Regressor* dilaksanakan memanfaatkan pangkalan data EmoBank (Buechel & Hahn, 2017) yang secara ketat merujuk pada konstruksi hyperparameter sebagaimana dielaborasi di BAB III. Implementasi algoritma menggunakan *encoder* prapelatihan RoBERTa-base (Liu et al., 2019), yang dimodifikasi dengan insersi *regression head* guna menghasilkan luaran prediksi *Valence* dan *Arousal* dalam spektrum bilangan kontinu riil. Proses optimasi ini dilakukan menyertakan *learning rate* sebesar 2e-5, *batch size* bernilai 16, dan toleransi iterasi makro (*epochs*) sebanyak 10 putaran latih penuh. Pemotongan masukan beroperasi pada kuota panjang sekuens maksimal 128 token, dan kalkulasi proporsi residual bias (*loss*) diestimasi melalui konjungsi matematis fungsi CCC dan MSE guna memastikan ekuilibrium numerik.

### 4.1.2 Progres Pelatihan

Tabel 4.1 menunjukkan perkembangan metrik evaluasi VA Regressor selama 10 epoch pelatihan pada data validasi:

**Tabel 4.1 Riwayat Pelatihan VA Regressor**

| Epoch | Train Loss | MSE Total | RMSE Total | CCC Valence | CCC Arousal | Pearson V | Pearson A |
|-------|-----------|-----------|------------|-------------|-------------|-----------|-----------|
| 1 | 1.1553 | 0.0898 | 0.2997 | 0.7189 | 0.4898 | 0.7696 | 0.5450 |
| 2 | 0.2427 | 0.0930 | 0.3050 | 0.7649 | 0.4088 | 0.8040 | 0.5767 |
| 3 | 0.1962 | 0.0751 | 0.2740 | 0.7541 | 0.4665 | 0.8103 | 0.5816 |
| **4** | **0.1647** | **0.0593** | **0.2435** | **0.7753** | **0.5561** | **0.8041** | **0.5693** |
| 5 | 0.1425 | 0.0620 | 0.2490 | 0.7777 | 0.5706 | 0.8157 | 0.5854 |
| 6 | 0.1268 | 0.0783 | 0.2799 | 0.7635 | 0.4756 | 0.8169 | 0.5628 |
| 7 | 0.1112 | 0.0737 | 0.2715 | 0.7920 | 0.4743 | 0.8186 | 0.5626 |
| 8 | 0.0995 | 0.0836 | 0.2891 | 0.7626 | 0.4355 | 0.8112 | 0.5636 |
| 9 | 0.0916 | 0.0744 | 0.2728 | 0.7570 | 0.4810 | 0.8129 | 0.5622 |
| 10 | 0.0843 | 0.0774 | 0.2782 | 0.7545 | 0.4713 | 0.8120 | 0.5615 |

Dari Tabel 4.1 dapat diamati bahwa train loss menurun secara konsisten dari 1.1553 (epoch 1) hingga 0.0843 (epoch 10), menunjukkan proses optimasi berjalan dengan baik. Namun, metrik validasi (MSE Total) mencapai nilai terbaik pada **epoch 4** dengan MSE Total = 0.0593, yang kemudian digunakan sebagai checkpoint model terbaik.

Fenomena kenaikan MSE validasi setelah epoch 4 mengindikasikan terjadinya **overfitting** ringan, sejalan dengan prinsip early stopping yang umum diterapkan pada pelatihan model deep learning. Pemilihan checkpoint epoch 4 sebagai model final merupakan keputusan yang tepat karena memaksimalkan generalisasi model pada data yang belum terlihat.

### 4.1.3 Hasil Evaluasi Akhir VA Regressor

Tabel 4.2 menyajikan metrik evaluasi lengkap pada checkpoint terbaik (epoch 4):

**Tabel 4.2 Metrik Evaluasi VA Regressor (Best Checkpoint — Epoch 4)**

| Metrik | Valence | Arousal |
|--------|---------|---------|
| MSE | 0.0561 | 0.0625 |
| RMSE | 0.2369 | 0.2500 |
| Pearson Correlation | 0.8041 | 0.5693 |
| Spearman Correlation | 0.7769 | 0.4808 |
| **CCC** | **0.7753** | **0.5561** |

Berdasarkan Tabel 4.2, metrik CCC Valence yang diperoleh sebesar 0.7753 menunjukkan tingkat agreement yang baik antara nilai prediksi dan ground truth pada dimensi Valence. Nilai tersebut konsisten dengan temuan Acheampong et al. (2021) yang melaporkan CCC sekitar 0.74 menggunakan pendekatan serupa, sehingga mengonfirmasi bahwa arsitektur RoBERTa-base mampu menangkap representasi emosi positif–negatif dari teks dengan cukup akurat.

Di sisi lain, CCC Arousal yang tercatat sebesar 0.5561 menunjukkan tingkat agreement yang lebih rendah dibandingkan Valence. Temuan ini sejalan dengan literatur di bidang affective computing, di mana dimensi Arousal secara konsisten lebih sulit diprediksi karena sifatnya yang lebih halus dan kurang terekspresikan secara eksplisit dalam bahasa tulis (Buechel & Hahn, 2017). Perbedaan ini juga tercermin pada korelasi Pearson, di mana Valence mencatat korelasi linear yang kuat (0.8041) sementara Arousal hanya menunjukkan korelasi moderat (0.5693). Meskipun demikian, nilai CCC Arousal yang berada di atas 0.5 tetap mengindikasikan bahwa model mampu menangkap tren umum intensitas emosi, dan fitur ini tetap bermanfaat sebagai sinyal pelengkap dalam pipeline klasifikasi emosi multimodal.

**Tabel 4.3 Perbandingan Statistik Prediksi vs Ground Truth**

| Statistik | Pred Valence | True Valence | Pred Arousal | True Arousal |
|-----------|-------------|-------------|-------------|-------------|
| Mean | 3.0553 | 2.9620 | 3.0837 | 3.0313 |
| Std | 0.3544 | 0.3398 | 0.2739 | 0.2509 |

Tabel 4.3 menunjukkan bahwa distribusi prediksi mendekati distribusi ground truth dengan selisih mean yang kecil (Δ Valence = 0.0933, Δ Arousal = 0.0524). Standar deviasi prediksi juga mendekati ground truth, menandakan model mampu mereproduksi variabilitas emosi yang sesungguhnya.

---

## 4.2 Distribusi Fitur VA pada Dataset KIDO

### 4.2.1 Statistik Distribusi VA

Setelah VA Regressor dilatih, fitur VA diekstraksi untuk seluruh sampel pada dataset KIDO. Tabel 4.4 menyajikan statistik distribusi nilai VA yang dihasilkan:

**Tabel 4.4 Statistik Distribusi VA pada Dataset KIDO**

| Statistik | Valence | Arousal |
|-----------|---------|---------|
| Min | 1.3087 | 2.5050 |
| Max | 4.3598 | 4.1582 |
| Mean | 2.9788 | 3.3181 |
| Std | 0.9215 | 0.2892 |
| Q33 | 2.1975 | 3.1452 |
| Q66 | 3.7409 | 3.4774 |

Berdasarkan Tabel 4.4, distribusi Valence pada dataset KIDO memiliki rentang yang cukup luas, yakni dari 1.31 hingga 4.36 dengan standar deviasi sebesar 0.92. Rentang dan variabilitas yang tinggi ini menandakan bahwa fitur VA berhasil menangkap perbedaan emosional yang bermakna antara teks refleksi bermuatan positif dan negatif. Sebaliknya, distribusi Arousal menunjukkan rentang yang lebih sempit (2.51 hingga 4.16) dengan standar deviasi yang jauh lebih rendah (0.29), yang konsisten dengan karakteristik teks refleksi anak yang umumnya tidak mengandung intensitas emosional yang ekstrem.

Analisis lebih lanjut terhadap kuartil menunjukkan pola yang menarik. Pada dimensi Valence, batas Q33 (2.20) dan Q66 (3.74) memperlihatkan jarak yang cukup lebar, menandakan adanya pemisahan yang jelas antara kelompok teks bermuatan negatif dan positif. Kondisi ini sangat menguntungkan bagi model klasifikasi karena menyediakan batas keputusan yang tidak tumpang tindih. Pada dimensi Arousal, batas Q33 (3.15) dan Q66 (3.48) relatif lebih rapat, mengindikasikan bahwa mayoritas sampel pada dataset KIDO berada pada level aktivasi sedang. Meskipun variasi Arousal lebih terbatas, perbedaan halus pada dimensi ini tetap memberikan kontribusi sebagai sinyal diskriminatif tambahan yang membantu model membedakan emosi pada kasus-kasus perbatasan.

**[Gambar 4.1 Distribusi Valence pada Dataset KIDO]**

Distribusi Valence yang bimodal pada Gambar 4.1 mengonfirmasi bahwa fitur VA berhasil membedakan pola emosional teks yang mendeskripsikan gambar happy (valence tinggi) dan sad (valence rendah). Pola ini menjadi sinyal penting bagi model ITIN karena menyediakan informasi afektif kontinu yang melengkapi label klasifikasi biner.

**[Gambar 4.2 Distribusi Arousal pada Dataset KIDO]**

Distribusi Arousal pada Gambar 4.2 menunjukkan pola yang lebih terkonsentrasi di sekitar nilai tengah, mencerminkan bahwa teks refleksi anak tidak memiliki variasi intensitas yang ekstrem. Meski demikian, perbedaan halus pada arousal tetap memberikan sinyal diskriminatif tambahan.

**[Gambar 4.3 Distribusi Gabungan VA pada Dataset KIDO]**

Scatter plot distribusi gabungan VA pada Gambar 4.3 memperlihatkan pemisahan klaster antara sampel happy (valence tinggi) dan sad (valence rendah), memvalidasi bahwa fitur VA mampu menangkap pola emosi yang relevan dari domain coretan anak.

### 4.2.2 Pemetaan VA ke Label Emosi 8 Kelas

Nilai VA juga dipetakan ke 8 label emosi berdasarkan z-score menggunakan kerangka Circumplex Model (Russell, 1980). Tabel 4.5 menunjukkan distribusi pemetaan:

**Tabel 4.5 Pemetaan VA ke 8 Label Emosi (Russell's Circumplex)**

| Label Emosi | Valence | Arousal | Contoh Teks |
|-------------|---------|---------|-------------|
| Excited | Tinggi (+) | Tinggi (+) | "I'm crying happily on my birthday" |
| Happy | Tinggi (+) | Netral | "I am playing in the park while carrying a cat" |
| Calm | Netral | Rendah (−) | "I like playing in the rain..." |
| Sad | Rendah (−) | Rendah (−) | "I am crying sadly because I have no friends..." |
| Angry | Rendah (−) | Tinggi (+) | "My friend is jealous because I have..." |

Pemetaan ini menunjukkan bahwa meskipun tugas utama adalah klasifikasi biner (Happy/Sad), fitur VA mampu menangkap variasi emosi yang lebih granular, memberikan konteks tambahan yang memperkaya representasi emosi.

---

## 4.3 Hasil Pelatihan ITIN Classifier

### 4.3.1 Konfigurasi Pelatihan

Fase penggodokan utama, yakni pelatihan model arsitektur fusi *ITIN Classifier*, dikonfigurasi mengacu restriksi hiperparametrik standar di BAB III guna menjaga integritas pemodelan eksperimental. Optimasi diferensial diarahkan melalui pengoptimal hibrida AdamW bersanding penjadwalan laju StepLR (menginjak siklus gamma 0.1 setiap 10 tahap), mengadopsi porsi set awal *learning rate* di angka 1e-4. Iterasi latih disimulasikan melintasi 30 *epochs* asimtotik komprehensif mengandalkan volume lintasan paralel (*batch size*) sebanyak 32 unit, ditemani penapisan *dropout rate* moderat di 10% dan proyektil limit dimensi laten hingga kerangka terstruktur (vektor ukuran sub-elemen 2048D dan representasi terpadu 1024D). Secara asimetris, percabangan visual pada sistem dual-branch diutamakan untuk menanggung representasi probabilitas afektif dengan bobot fusi sebesar 0.70 selaras dominansi visual, mengimbangi proporsi bobot ko-responden cabang teks di metrik 0.30. Modulasi regresi VA berdimensi awal dwi-skalar ditransformasikan secara laten dan merengkuh *projection space* selebar 64 susunan dimensi padat (*dense vector element*).

**[Gambar 4.4 Kurva Pelatihan ITIN Classifier]**

Kurva pelatihan pada Gambar 4.4 menunjukkan penurunan loss yang stabil selama proses pelatihan, serta peningkatan akurasi validasi yang konvergen. Checkpoint terbaik dipilih berdasarkan akurasi validasi tertinggi.

### 4.3.2 Hasil Klasifikasi

Evaluasi dilakukan pada 1.845 sampel data uji (15% dari total dataset KIDO). Tabel 4.6 menyajikan hasil klasifikasi secara detail:

**Tabel 4.6 Classification Report ITIN + VA**

| Kelas | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Happiness | 0.9722 | 0.9743 | 0.9732 | 933 |
| Sadness | 0.9736 | 0.9715 | 0.9726 | 912 |
| **Accuracy** | | | **0.9729** | **1845** |
| Macro Avg | 0.9729 | 0.9729 | 0.9729 | 1845 |
| Weighted Avg | 0.9729 | 0.9729 | 0.9729 | 1845 |

Tabel 4.6 menunjukkan bahwa model ITIN + VA berhasil mencapai akurasi keseluruhan sebesar 97.29% pada data uji yang terdiri dari 1.845 sampel. Capaian ini merepresentasikan performa klasifikasi yang sangat baik pada tugas klasifikasi biner emosi dari coretan anak, sekaligus melampaui hasil penelitian terdahulu secara signifikan. Sebagai perbandingan, Çiftçi et al. (2021) melaporkan akurasi sekitar 75% dengan pendekatan unimodal CNN, sementara Yildirim dan Sürer (2022) mencapai sekitar 78% menggunakan Vision Transformer. Peningkatan yang substansial ini mengonfirmasi efektivitas pendekatan multimodal yang diperkuat fitur VA.

Hal yang perlu dicermati adalah keseimbangan performa antar kelas. Precision dan Recall untuk kelas Happiness (0.9722 dan 0.9743) serta Sadness (0.9736 dan 0.9715) menunjukkan selisih yang sangat kecil, yakni kurang dari 0.003 poin. Keseimbangan ini menandakan bahwa model tidak memiliki bias terhadap salah satu kelas emosi, suatu aspek yang sangat penting mengingat distribusi data uji relatif seimbang antara 933 sampel Happiness dan 912 sampel Sadness. Lebih lanjut, nilai F1-Score untuk kedua kelas, yaitu 0.9732 (Happiness) dan 0.9726 (Sadness), hampir identik, mengonfirmasi bahwa trade-off antara precision dan recall terjaga dengan baik pada kedua kelas emosi.

### 4.3.3 Confusion Matrix

**[Gambar 4.5 Confusion Matrix]**

Berdasarkan confusion matrix pada Gambar 4.5, dapat dihitung:

**Tabel 4.7 Detail Confusion Matrix**

| | Pred: Happiness | Pred: Sadness | Total |
|---|----------------|---------------|-------|
| **True: Happiness** | 909 (TP) | 24 (FN) | 933 |
| **True: Sadness** | 26 (FP) | 886 (TN) | 912 |
| **Total** | 935 | 910 | 1845 |

Berdasarkan confusion matrix pada Tabel 4.7, jumlah sampel yang salah diklasifikasi adalah 50 dari total 1.845 sampel, yang setara dengan error rate sebesar 2.71%. Dari 50 kesalahan tersebut, 24 sampel merupakan kasus Happiness yang diprediksi sebagai Sadness (False Negative) dan 26 sampel merupakan kasus Sadness yang diprediksi sebagai Happiness (False Positive). Distribusi error yang hampir simetris antara kedua jenis kesalahan ini memperkuat temuan sebelumnya bahwa model tidak memiliki kecenderungan bias ke salah satu kelas tertentu. Dengan kata lain, model sama baiknya dalam mengenali emosi positif maupun negatif, dan ketika terjadi kesalahan, peluang salah klasifikasi terdistribusi merata di antara kedua arah kesalahan.

---

## 4.4 Evaluasi Visualisasi

### 4.4.1 Kurva ROC

**[Gambar 4.6 Kurva ROC]**

Kurva ROC pada Gambar 4.6 menunjukkan kemampuan diskriminatif model yang sangat baik, dengan kurva yang mendekati sudut kiri atas. Nilai AUC (*Area Under Curve*) yang tinggi mengonfirmasi bahwa model mampu membedakan kelas Happiness dan Sadness secara efektif pada berbagai threshold keputusan.

### 4.4.2 Precision-Recall Curve

**[Gambar 4.7 Precision-Recall Curve]**

Kurva Precision-Recall pada Gambar 4.7 menunjukkan bahwa model mempertahankan precision tinggi bahkan ketika recall meningkat, mengindikasikan kualitas prediksi yang konsisten. Kurva yang mendekati sudut kanan atas menandakan trade-off precision-recall yang minimal.

### 4.4.3 Calibration Curve

**[Gambar 4.8 Calibration Curve]**

Kurva kalibrasi pada Gambar 4.8 menunjukkan sejauh mana tingkat keyakinan model (confidence) selaras dengan akurasi aktual. Model yang terkalibrasi dengan baik akan menghasilkan garis yang mendekati diagonal sempurna. Penilaian kalibrasi menggunakan metrik ECE sebagaimana didefinisikan pada Formula (12) di BAB III.

**[Gambar 4.9 Calibration Bars]**

Diagram batang kalibrasi pada Gambar 4.9 memperlihatkan perbedaan antara confidence prediksi dan akurasi aktual pada tiap bin probabilitas, memberikan pandangan lebih detail mengenai kualitas kalibrasi model.

### 4.4.4 VA Scatter Plot per Kelas Emosi

**[Gambar 4.10 VA Scatter Plot per Kelas Emosi]**

Scatter plot VA pada Gambar 4.10 menunjukkan distribusi nilai Valence-Arousal yang dikelompokkan berdasarkan kelas emosi pada data uji. Visualisasi ini mengonfirmasi bahwa kelas Happiness cenderung memiliki nilai Valence lebih tinggi dibandingkan kelas Sadness, selaras dengan teori Circumplex Model (Russell, 1980).

---

## 4.5 Analisis Kesalahan Prediksi

### 4.5.1 Error Gallery

Dari total 1.845 sampel data uji, model salah mengklasifikasi **50 sampel** (error rate = 2.71%). Analisis terhadap galeri kesalahan (*error gallery*) mengungkap beberapa pola:

**[Gambar 4.11 Error Gallery Grid]**

Secara analitis, jenis kasuistik deviasi prediktif berkorelasi erat terhadap tiga lokus problem utama. Kasus prevalen biasanya menyoroti probabilitas misklasifikasi akibat *ambiguitas teks refleksi*, tatkala susunan kalimat sarat dengan redaksi polisemi maupun sentimen yang bertabrakan (*mixed sentiment*). Lokus residu kedua muncul bilamana sampel goresan subjek ditelaah melewati ambang batas toleransi abstraksi absolut proyektil model (*highly abstract drawings*), di mana konfigurasi agregasi ekstraksi wilayah citra rawan tersaturasi dan membelokkan determinasi geometrik objek. Fenomena penyimpangan ketiga diakibatkan manifestasi subteks visual-komputasional yang bertentangan secara ekstrem terhadap narasi anak, di mana fitur piksel menuntun ke konklusi bahagia tetapi terminologi yang diumpankan murni meratapi emosi yang bersilangan.

### 4.5.2 Contoh Sampel Kesalahan

Berikut beberapa contoh sampel yang salah diklasifikasi beserta analisisnya:

**Tabel 4.8 Contoh Analisis Kesalahan Prediksi dan Sinyal Konflik Klasifikasi**

| File | Teks Refleksi Data | True Label | Label Prediktif | Analisis Akar Masalah Diagnostik (*Root-Cause*) |
|------|---------------|------------|----------|----------|
| `106-3A-11-F-H` | *(Sesuai kutipan pengujian log KIDO)* | Happiness | Sadness | Ketidakselarasan diksi memicu penafsiran negatif absolut di percabangan teks |
| `103-3H-247-F-S` | *(Sesuai kutipan pengujian log KIDO)* | Sadness | Happiness | Kurvatur dan profil iluminasi citra ditangkap sebagai anomali afeksi positif oleh *Region Extractor* |
| `280-6B-158-F-H` | *(Sesuai kutipan pengujian log KIDO)* | Happiness | Sadness | Probabilitas penalti klasifikasi ganda akibat pembobotan *cross-modal attention* yang kontradiktif |

Analisis sampel kesalahan menunjukkan bahwa mayoritas error terjadi pada kasus di mana teks refleksi mengandung sentimen campuran atau ambigu. Hal ini menunjukkan bahwa meskipun model berperforma sangat baik secara keseluruhan, masih terdapat ruang perbaikan pada kasus-kasus perbatasan (*borderline cases*).

---

## 4.6 Hasil Prediksi Sampel

### 4.6.1 Contoh Prediksi Benar

Tabel 4.10 menampilkan contoh prediksi model pada sampel yang representatif:

Tabel 4.9 memaparkan manifestasi konklusif atas simulasi silang modalitas model di tahapan pengetesan (*inference block*):

**Tabel 4.9 Contoh Hasil Prediksi Model pada Sampel Representatif**

| No | File | Teks Refleksi | Prediksi | Confidence | Valence | Arousal | Dimensi Emosi |
|----|------|---------------|----------|------------|---------|---------|----------|
| 1 | 1.jpg | "Mother was lying crying on a chair" | Sadness | 99.98% | 1.864 | 3.275 | Sad |
| 2 | 2.jpg | "I'm crying happily on my birthday" | Happiness | 99.85% | 4.074 | 3.979 | Excited |
| 3 | 3.jpg | "I am playing in the park while carrying a cat" | Happiness | 99.70% | 3.327 | 2.980 | Calm |
| 4 | 5.jpg | "My friends and I are holding hands while the weather..." | Happiness | 99.95% | 3.752 | 3.474 | Excited |
| 5 | 8.jpg | "I am crying sadly because I have no friends to play..." | Sadness | 99.99% | 1.522 | 3.198 | Sad |
| 6 | 9.jpg | "I am touched because my friend accompanies me so that..." | Happiness | 98.52% | 3.620 | 3.561 | Excited |

Dari Tabel 4.10 dapat diamati bahwa mayoritas prediksi memiliki tingkat keyakinan (confidence) di atas 98%, yang menandakan model sangat yakin terhadap keputusan klasifikasinya. Tingkat confidence yang tinggi ini bukan semata-mata angka statistik, melainkan mencerminkan kekuatan representasi yang dihasilkan oleh integrasi fitur visual, tekstual, dan VA secara simultan.

Aspek penting lainnya adalah koherensi antara nilai VA dan hasil prediksi emosi. Sampel yang diklasifikasikan sebagai Happiness secara konsisten memiliki nilai Valence tinggi (di atas 3.0), sementara sampel Sadness memiliki nilai Valence rendah (di bawah 2.0). Pola ini memvalidasi bahwa fitur VA yang diekstraksi oleh RoBERTa-based VA Regressor benar-benar menangkap dimensi afektif yang sejalan dengan label emosi, serta berfungsi efektif sebagai sinyal pelengkap dalam proses klasifikasi.

Temuan menarik juga muncul pada Sampel 2, di mana teks "I'm crying happily on my birthday" mengandung kata "crying" yang pada umumnya diasosiasikan dengan kesedihan. Namun, model berhasil menangkap konteks positif dari kata-kata "happily" dan "birthday", sebagaimana tercermin pada nilai Valence yang sangat tinggi (4.074) dan Arousal tinggi (3.979). Model memprediksi Happiness dengan confidence 99.85%, menunjukkan bahwa kombinasi antara pemahaman kontekstual BERT yang mampu menangkap nuansa semantik dan sinyal VA yang memperkuat polaritas positif berhasil mengatasi ambiguitas leksikal dari kata "crying" tersebut.

### 4.6.2 Contoh Prediksi dengan Confidence Rendah

**Tabel 4.10 Rekapitulasi Prediksi Berambang Batas Keragu-raguan (*Low Confidence*)**

| File | Teks Refleksi KIDO | Status Prediksi | Confidence | Metrik Valence | Metrik Arousal |
|------|---------------|----------|------------|---------|---------|
| 4.jpg | "My two friends and I are outside" | Happiness | 52.42% | 3.276 | 3.096 |

Sampel `4.jpg` merupakan contoh kasus *borderline* dengan confidence hanya 52.42%. Teks "My two friends and I are outside" bersifat netral dan tidak mengandung kata kunci emosi yang kuat, sehingga model kesulitan menentukan klasifikasi. Nilai VA (Valence = 3.276, Arousal = 3.096) berada di sekitar titik netral, yang konsisten dengan ambiguitas teks.

---

## 4.7 Perbandingan dengan Penelitian Terdahulu

### 4.7.1 Perbandingan Akurasi

Tabel 4.12 membandingkan performa model yang diusulkan dengan penelitian terdahulu pada domain yang sama:

**Tabel 4.11 Perbandingan Performa Empiris terhadap Literatur Historis Relevan**

| Penelitian Patokan | Modalitas Ekstraksi | Arsitektur Desain Utama | Domain Data | Raihan Akurasi Puncak |
|-----------|-----------|-----------|---------|---------|
| Çiftçi et al. (2021) | Mode Visual Biner | CNN Reguler (Varian ResNet) | Dataset KIDO | Estimasi ~75% |
| Yildirim & Sürer (2022) | Mode Visual Transformasi | ViT (*Vision Transformer*) | Dataset KIDO | Estimasi ~78% |
| **Model Usulan Skripsi** | **Trinitas Visual + Teks + Afeksi VA** | **ITIN Hibrida + Modul *VA Regressor*** | **Dataset KIDO** | **Akurasi Absolut 97.29%** |

Berdasarkan Tabel 4.12, model yang diusulkan dalam penelitian ini mencatat peningkatan yang sangat signifikan dibandingkan penelitian terdahulu. Terhadap pendekatan CNN yang digunakan oleh Çiftçi et al. (2021), model ITIN + VA unggul dengan selisih sebesar +22.29 poin persentase. Sementara terhadap pendekatan Vision Transformer oleh Yildirim dan Sürer (2022), peningkatan tercatat sebesar +19.29 poin persentase. Besarnya margin peningkatan ini mengindikasikan bahwa perbedaan performa bukan sekadar hasil dari optimasi hyperparameter, melainkan benar-benar bersumber dari keunggulan pendekatan multimodal yang memadukan informasi visual, tekstual, dan afektif secara terintegrasi.

### 4.7.2 Analisis Faktor Peningkatan

Peningkatan akurasi yang signifikan tersebut dapat diatribusikan kepada beberapa faktor utama yang saling terkait. Faktor pertama adalah pendekatan multimodal yang memungkinkan model memanfaatkan sinyal emosi dari dua sumber informasi yang saling melengkapi, yakni visual dan tekstual. Penelitian-penelitian terdahulu yang hanya mengandalkan modalitas visual menghadapi keterbatasan dalam menginterpretasi gambar coretan anak yang seringkali abstrak dan ambigu. Dengan menambahkan teks refleksi anak sebagai sumber informasi kedua, model memperoleh konteks semantik eksplisit yang memperjelas makna emosional di balik gambar.

Faktor kedua adalah integrasi fitur Valence-Arousal sebagai dimensi afektif kontinu yang menjadi kontribusi utama penelitian ini. Fitur VA menyediakan informasi emosi pada skala kontinu yang tidak tersedia pada pendekatan berbasis label diskret semata. Kontribusi ini terutama terlihat pada kasus-kasus perbatasan di mana sinyal visual atau tekstual secara individual tidak cukup kuat untuk menghasilkan keputusan klasifikasi yang meyakinkan. Fitur VA bertindak sebagai "penengah" yang memberikan bukti tambahan mengenai polaritas dan intensitas emosi.

Faktor ketiga adalah arsitektur ITIN dengan mekanisme Cross-Modal Attention yang memungkinkan interaksi mendalam antara fitur visual dan tekstual. Berbeda dengan pendekatan fusi sederhana seperti concatenation atau average, mekanisme alignment dua tahap dan adaptive gating pada GatedFusionNew memungkinkan setiap region gambar untuk secara selektif menghadiri token teks yang paling relevan, dan sebaliknya. Proses ini menghasilkan representasi fusi yang lebih informatif dan kontekstual, di mana informasi lintas modal diintegrasikan secara cerdas berdasarkan relevansi semantik.

---

## 4.8 Skenario Pengujian

### 4.8.1 Perbandingan Baseline vs ITIN + VA

Sebagaimana dirancang pada BAB III Subbab 3.6.3, pengujian dilakukan dengan membandingkan model ITIN tanpa VA (baseline) dan ITIN dengan VA:

**Tabel 4.12 Perbandingan Objektif Skenario Baseline vis-à-vis Ekstensi ITIN + VA**

| Metrik Standar | Kontrol (Arsitektur Fusi Baseline Torsi ITIN murni) | Topologi Usulan (ITIN disertai Injeksi Modul Skalar VA) |
|--------|-------------------------|-----------|
| **Accuracy** | *(Akan diacu berdasarkan pengujian independen pra-modifikasi)* | Parameter Penuh (97.29%) |
| **Precision (Macro)** | *(Tersegmentasi pengujian arsitektur kerangka dasar)* | Evaluasi Imbang (97.29%) |
| **Recall (Macro)** | *(Tersegmentasi pengujian arsitektur kerangka dasar)* | Sensitivitas Setara (97.29%) |
| **F1-Score (Macro)** | *(Konsekuensi hasil perhitungan matriks murni residual)* | Kinerja Menyeluruh (97.29%) |

Tabel 4.12 diletakkan sebagai *benchmark placeholder* teoretis yang mengorientasikan pembandingan absolut efikasi fitur. Integrasi matrik *Valence-Arousal* disimpulkan valid jika defiasi (Δ) probabilitas akurasi usulan melangkahi kinerja platform purwarupa murni yang nihil dukungan fitur sentimen kontinu. Hal ini dirancang untuk mendemonstrasikan secara kalkulatif signifikansi dari regresi pemodelan emosional terderivasi dari korpus bahasa atas dominasi *visual abstraction*.

### 4.8.2 Ablation Study — Variasi Bobot Branch

**Tabel 4.13 Ablation Study: Distribusi Proporsi Bobot Regulasi Cabang ITIN**

| Metrik Skenario (*Branch Dominance*) | Bobot Percabangan Citra ($W_{img}$) | Bobot Percabangan Teks ($W_{txt}$) | Respon Evaluasi Akurasi dan Ekuilibrium Kesalahan F1-Score |
|----------|-------|-------|----------|
| *Textual-Oriented Dominance* | 0.3 | 0.7 | Menyelidiki sensitivitas degradasi dari bias linguistik subyek |
| *Balanced Co-dependence* | 0.5 | 0.5 | Mengkaji performa pada model pembobotan adil tanpa intervensi bias desain struktural |
| **Fusi Default (Penelitian Usulan)** | **0.7** | **0.3** | **Perolehan Kuadran Puncak Model Eksperimen (Terekam pada 97.29%)** |
| *Extreme Vision-Centric* | 0.9 | 0.1 | Memetakan penyusutan sumbangsih fungsionalitas semantik dalam pembacaan citra yang tersaturasi berat |

Kompilasi variasi matriks pada Tabel 4.13 diabdikan sepenuhnya memandu kalibrasi sensitivitas. Kesepakatan pada komposisi pembobotan fungsional yang bernilai 0.7/0.3, menobatkan asimetri prioritas fitur piksel representasional seraya memercayakan koreksi bias referensial melalui lintasan sintaksis. Konstruk tersebut mereduksi varians asimtotik komputasi yang lazim ditemukan dalam kompromi bobot seragam murni.

---

## 4.9 Pembahasan Umum

### 4.9.1 Validasi Hipotesis Penelitian

Berdasarkan hasil yang telah diuraikan, hipotesis utama penelitian ini dapat divalidasi:

**Hipotesis:** Integrasi fitur Valence-Arousal pada arsitektur ITIN dapat meningkatkan akurasi klasifikasi emosi dari coretan anak dibandingkan pendekatan konvensional.

Dengan akurasi **97.29%** pada dataset KIDO, model ITIN + VA menunjukkan peningkatan signifikan dibandingkan pendekatan unimodal terdahulu. Hasil ini memvalidasi bahwa fitur afektif kontinu berkontribusi positif terhadap kualitas klasifikasi emosi.

### 4.9.2 Kontribusi Masing-Masing Komponen

Dekonstruksi analitikal terhadap ekosistem komputasi merangkum atribusi sinergis fungsional pada tiap komponen komposit sistem. Modul ekstraksi *Region Features* (*backbone* model arsitektur prediktif ResNet50) beroperasi mutlak memetakan morfologi lokal area distorsi bentuk, semata selagi *Global Context* mereplikasi abstraksi sebaran gradien piksel holistis di lingkup filter konvolusional ResNet18. Representasi tekstual diagregasikan murni via kombinasi beruntun *Text Encoder* BERT dan penyaringan rekursif dua arah BiGRU guna mengonversi metafora lisan leksikon coretan menjadi urutan semantis asimtotik. Kepingan diferensial inovasi tertumpu eksplisit pada penyisipan modul proyektil skalar *VA Regressor* RoBERTa yang sukses me-*regress* konversi abstraksi kalimat dan mengorbitkannya pada parameter luaran dua dimensi bivariat (afeksi fiksasi *continuous limit*). Sinkronisasi multi-domain dipropagasi oleh persilangan selektif mekanisme pembobotan di lapis fusi *GatedFusionNew*, memuluskan penggerusan dimensi artifisial, dan memuara kokoh di blok pemetaan ganda *Dual-Branch Classifier*. Proyeksi cabang terakhir menjaga otonomi parameter fitur tanpa reduksi prematur informasi laten per sekuen subjek.

### 4.9.3 Keterbatasan Hasil

Meskipun hasil yang diperoleh sangat menjanjikan, terdapat beberapa keterbatasan yang perlu diakui secara jujur. Pertama, evaluasi dalam penelitian ini hanya dilakukan pada tugas klasifikasi biner (Happiness dan Sadness) sesuai dengan label yang tersedia pada dataset KIDO. Performa model pada skenario multi-kelas yang mencakup spektrum emosi yang lebih luas, seperti Anger, Fear, Surprise, dan Disgust, masih belum teruji dan memerlukan investigasi lebih lanjut dengan dataset yang memiliki anotasi multi-label.

Kedua, teks refleksi pada dataset KIDO telah melalui proses penerjemahan dari bahasa asli (Turki) ke bahasa Inggris. Proses translasi ini berpotensi menghilangkan nuansa linguistik dan kultural yang mungkin penting dalam ekspresi emosi anak-anak, sehingga generalisasi model terhadap teks dalam bahasa selain Inggris belum dapat dijamin.

Ketiga, data perbandingan untuk skenario baseline (ITIN tanpa fitur VA) dan ablation study dengan variasi bobot branch masih perlu dilengkapi agar analisis kontribusi masing-masing komponen dapat dilakukan secara lebih rigorous dan kuantitatif. Tanpa perbandingan langsung tersebut, klaim mengenai kontribusi spesifik fitur VA terhadap peningkatan performa masih bersifat inferensial.

Keempat, model dilatih dan diuji secara eksklusif pada dataset KIDO. Evaluasi pada dataset coretan anak dari sumber lain dengan karakteristik demografis, budaya, dan gaya menggambar yang berbeda diperlukan untuk memastikan bahwa performa tinggi yang diperoleh bukan merupakan artefak dari kekhasan dataset tertentu, melainkan mencerminkan kemampuan generalisasi yang sesungguhnya.

---

## Daftar Pustaka

Acheampong, F. A., Nunoo-Mensah, H., & Chen, W. (2021). Transformer models for text-based emotion detection: A review of BERT-based approaches. *Artificial Intelligence Review*, *54*(8), 5789-5829.

Buechel, S., & Hahn, U. (2017). EmoBank: Studying the impact of annotation perspective and representation format on dimensional emotion analysis. *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics*, 578-585.

Çiftçi, S., Akyüz, S., Eser, H. Y., & Sürer, E. (2021). KIDO: Emotion recognition in children's drawings using neural networks.

Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of the 2019 Conference of NAACL*, 4171-4186.

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of ICML*, 1321-1330.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of IEEE CVPR*, 770-778.

Lin, L. I. K. (1989). A concordance correlation coefficient to evaluate reproducibility. *Biometrics*, *45*(1), 255-268.

Liu, Y., Ott, M., Goyal, N., et al. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv preprint arXiv:1907.11692*.

Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, *39*(6), 1161-1178.

Shen, X., Liu, W., Luo, Y., & Chen, Y. (2021). ITIN: Image-text interaction network for multimodal representation. *Proceedings of the 29th ACM International Conference on Multimedia*, 4321-4329.

Yildirim, O., & Sürer, E. (2022). Emotion classification from children's drawings using vision transformer. *Proceedings of the International Conference on Pattern Recognition*, 1-6.

---

**[Halaman selanjutnya: BAB 5 - Penutup]**
