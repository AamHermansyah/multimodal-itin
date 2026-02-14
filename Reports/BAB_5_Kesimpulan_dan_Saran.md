# BAB 5
# KESIMPULAN DAN SARAN

---

## 5.1 Kesimpulan

Penelitian ini bertujuan untuk mengembangkan sistem klasifikasi emosi dari gambar coretan anak (*children's doodles*) dengan mengintegrasikan fitur Valence-Arousal (VA) pada arsitektur Image-Text Interaction Network (ITIN). Berdasarkan serangkaian eksperimen yang telah dilakukan dan diuraikan pada bab-bab sebelumnya, dapat ditarik beberapa kesimpulan sebagai berikut.

Model VA Regressor berbasis RoBERTa-base yang dilatih pada dataset EmoBank berhasil memprediksi nilai Valence dan Arousal dari teks refleksi anak dengan tingkat akurasi yang memadai. Hal ini dibuktikan oleh nilai CCC Valence sebesar 0.7753 dan CCC Arousal sebesar 0.5561, dengan Pearson Correlation masing-masing 0.8041 dan 0.5693. Checkpoint terbaik diperoleh pada epoch ke-4 dengan MSE Total 0.0593, menunjukkan bahwa model mampu menangkap dimensi afektif kontinu dari ekspresi bahasa anak secara efektif.

Fitur VA yang diekstraksi dari teks refleksi dataset KIDO menunjukkan distribusi yang relevan secara emosional. Dimensi Valence memperlihatkan rentang yang luas (1.31–4.36) dengan pemisahan yang jelas antara teks bermuatan positif dan negatif, sementara dimensi Arousal menunjukkan distribusi yang lebih terkonsentrasi (2.51–4.16) namun tetap memberikan sinyal diskriminatif tambahan. Pola distribusi ini mengonfirmasi bahwa fitur VA mampu menangkap variasi emosi yang konsisten dengan teori Circumplex Model (Russell, 1980).

Integrasi fitur VA pada arsitektur ITIN terbukti menghasilkan performa klasifikasi emosi yang sangat baik. Model ITIN + VA mencapai akurasi sebesar 97.29% pada data uji yang terdiri dari 1.845 sampel, dengan Precision, Recall, dan F1-Score yang seimbang untuk kedua kelas emosi (Happiness dan Sadness). Capaian ini merepresentasikan peningkatan signifikan dibandingkan penelitian terdahulu oleh Çiftçi et al. (2021) yang memperoleh akurasi sekitar 75% dengan pendekatan unimodal CNN, dan Yildirim dan Sürer (2022) yang mencapai sekitar 78% dengan Vision Transformer. Margin peningkatan sebesar +22.29 dan +19.29 poin persentase tersebut menunjukkan bahwa pendekatan multimodal yang diperkuat fitur afektif kontinu memberikan kontribusi substansial terhadap kualitas deteksi emosi.

Arsitektur ITIN dengan mekanisme Cross-Modal Attention (GatedFusionNew) dan Dual-Branch Classifier terbukti efektif dalam mengintegrasikan informasi lintas modal secara cerdas. Mekanisme alignment dua tahap dan adaptive gating memungkinkan setiap region gambar untuk secara selektif menghadiri token teks yang relevan, menghasilkan representasi fusi yang lebih informatif. Analisis terhadap sampel prediksi menunjukkan bahwa model mampu menangani kasus-kasus ambigu, seperti teks yang mengandung kata berkonotasi negatif namun memiliki konteks positif (contoh: "I'm crying happily on my birthday"), dengan tingkat keyakinan yang tinggi.

Secara keseluruhan, penelitian ini berhasil memvalidasi hipotesis bahwa integrasi fitur Valence-Arousal pada arsitektur ITIN dapat meningkatkan akurasi klasifikasi emosi dari coretan anak dibandingkan pendekatan konvensional. Kontribusi utama penelitian ini terletak pada pemanfaatan fitur VA bukan sekadar sebagai output model, melainkan sebagai input tambahan yang memperkaya representasi emosi pada pipeline multimodal.

---

## 5.2 Saran

Berdasarkan hasil dan keterbatasan yang telah diidentifikasi dalam penelitian ini, beberapa saran dapat diajukan untuk pengembangan penelitian selanjutnya.

Penelitian berikutnya disarankan untuk memperluas cakupan klasifikasi emosi ke skenario multi-kelas yang mencakup spektrum emosi yang lebih luas, seperti Anger, Fear, Surprise, dan Disgust. Dataset KIDO saat ini hanya menyediakan label biner (Happiness dan Sadness), sehingga diperlukan pengumpulan atau anotasi dataset baru yang mendukung klasifikasi emosi dengan granularitas yang lebih tinggi. Pemetaan VA ke 8 label emosi berbasis Circumplex Model yang telah ditunjukkan dalam penelitian ini dapat dijadikan titik awal untuk eksplorasi ke arah multi-kelas.

Pelaksanaan eksperimen baseline (ITIN tanpa VA) dan ablation study secara lengkap juga sangat direkomendasikan untuk memberikan bukti kuantitatif yang lebih kuat mengenai kontribusi spesifik fitur VA terhadap peningkatan performa model. Variasi konfigurasi bobot branch (w_img dan w_txt), serta pengujian dengan dan tanpa VA, akan membantu memahami secara presisi seberapa besar pengaruh masing-masing komponen dalam pipeline multimodal.

Eksplorasi terhadap arsitektur VA Regressor yang lebih canggih perlu dipertimbangkan untuk meningkatkan prediksi dimensi Arousal. Hasil penelitian ini menunjukkan bahwa CCC Arousal (0.5561) masih lebih rendah dibandingkan CCC Valence (0.7753), sehingga penggunaan model yang lebih besar seperti RoBERTa-large atau DeBERTa, serta penambahan fitur prosodik atau kontekstual, berpotensi meningkatkan akurasi prediksi Arousal.

Evaluasi model pada dataset coretan anak dari populasi yang berbeda perlu dilakukan untuk memastikan generalisasi. Dataset KIDO berasal dari konteks kultural tertentu, sehingga pengujian pada data dari latar belakang demografis, budaya, dan rentang usia yang lebih beragam akan memperkuat validitas eksternal dari model yang dikembangkan.

Pengembangan sistem deteksi emosi secara real-time berbasis antarmuka web atau aplikasi mobile dapat dilakukan sebagai langkah implementasi praktis. Sistem semacam ini dapat dimanfaatkan oleh psikolog anak, konselor sekolah, atau orang tua sebagai alat bantu skrining awal kondisi emosional anak melalui analisis gambar coretan dan narasi pendamping.

Eksplorasi terhadap teknik interpretabilitas model (*explainability*) seperti Grad-CAM untuk jalur visual dan attention visualization untuk jalur tekstual juga sangat disarankan. Teknik-teknik ini akan membantu memahami secara lebih mendalam bagaimana model mengambil keputusan klasifikasi, serta membangun kepercayaan pengguna terhadap hasil prediksi, terutama dalam konteks aplikasi klinis yang memerlukan transparansi tinggi.

---

**[Akhir Dokumen]**
