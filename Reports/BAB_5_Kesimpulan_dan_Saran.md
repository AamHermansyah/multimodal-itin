# BAB 5 KESIMPULAN DAN SARAN

---

## 5.1 Kesimpulan

Penelitian ini berhasil mengembangkan arsitektur multimodal *Image-Text Interaction Network* terintegrasi fitur afektif kontinu *Valence-Arousal* untuk klasifikasi emosi gambar coretan dan teks anak. Subjektivitas manual dieliminasi melalui *pipeline* otomatis yang memetakan nilai VA menjadi delapan label emosi deskriptif guna memperkaya konteks afektif. Validasi empiris pada *test set* KIDO membuktikan keunggulan model dengan capaian akurasi 97,06%, F1 Macro 0,9706, AUC 0,9956, dan ECE 0,0262. Angka ini menegaskan bahwa arsitektur yang diusulkan sangat efektif memprediksi emosi anak secara presisi.

Integrasi fitur afektif *Valence* dan *Arousal* terbukti mendongkrak kapasitas diskriminatif sistem secara kuantitatif dan kualitatif. Berdasarkan *ablation study*, sinergisitas fitur VA bersama komponen multimodal mampu menurunkan *error rate* relatif hingga 15,8%. Secara kualitatif, fitur dimensional ini memberdayakan model untuk mendiferensiasi intensitas emosi—misalnya membedakan kesedihan mendalam (*Depressed*) dari kesedihan yang tegang (*Tense*)—sebuah pemahaman nuansa afektif yang mustahil dicapai oleh model klasifikasi biner konvensional.

Mekanisme interaksi lintas-modal melalui *two-stage cross-attention* terbukti andal menyelaraskan elemen abstrak gambar coretan dengan semantik teks refleksi anak. Arsitektur ini sukses mengeksploitasi *Valence* sebagai panduan atensi, sembari mempertahankan jalur visual independen pada *dual-branch classifier*. Dari 1.632 sampel uji, tersisa 48 kesalahan prediksi (2,94%), yang mayoritas dipicu oleh teks anak bersinyal ambigu atau berupa *coping mechanism*. Fakta ini mengonfirmasi model telah menyelaraskan adaptasi kedua modalitas secara optimal.

Secara keseluruhan, fusi arsitektur *Image-Text Interaction Network* dan fitur *Valence-Arousal* terbukti menghasilkan sistem kecerdasan buatan multimodal yang menyeluruh. Keberhasilan penyelarasan visual-tekstual ini menjawab seluruh tujuan penelitian secara memuaskan. Sebagai luaran praktis, model ini berpotensi besar menjadi alat skrining dini yang alami dan tanpa paksaan berbasis aktivitas menggambar. Sistem ini siap memfasilitasi Guru BK, Wali Kelas, dan Orang Tua dengan data afektif objektif, sehingga pendampingan emosional pada anak usia sekolah dapat dilakukan lebih cepat dan tanggap.

---

## 5.2 Saran

Berdasarkan temuan dan keterbatasan yang teridentifikasi, terdapat tiga saran perbaikan untuk pengembangan sistem lanjutan. Saran ini dirancang murni sebagai penyempurnaan operasional terhadap arsitektur yang telah dibangun.

Pertama, proses ekstraksi wilayah (*region*) berbasis tinta saat ini masih menggunakan ukuran konvolusi yang kaku. Hal ini kurang optimal karena goresan anak memiliki variasi ketebalan ekstrem. Solusinya adalah mengimplementasikan perhitungan ketebalan goresan secara dinamis berbasis estimasi jarak piksel (*distance transform*). Dengan pendekatan adaptif ini, filter pemrosesan gambar dapat menyesuaikan diri secara otomatis untuk setiap coretan, sehingga ekstraksi fitur visual menjadi jauh lebih proporsional.

Kedua, model regresi *Valence-Arousal* yang digunakan masih dilatih dengan dataset teks formal orang dewasa. Ini berisiko memicu pergeseran makna (*domain shift*) saat menganalisis teks anak-anak yang kosakatanya sederhana dan tata bahasanya tidak baku. Untuk mengatasinya, disarankan melakukan pelatihan ulang spesifik (*fine-tuning*) menggunakan sampel teks refleksi anak yang telah dianotasi oleh ahli psikologi. Penyesuaian bertahap ini akan meningkatkan kepekaan bahasa model terhadap gaya komunikasi khas anak usia sekolah.

Ketiga, sistem ini belum memiliki modul transparansi prediksi (*explainability*) sehingga pengguna tidak mengetahui kata atau bagian gambar mana yang mendasari prediksi model. Solusinya adalah dengan mengintegrasikan visualisasi peta panas (*heatmap*) pada antarmuka web untuk menyoroti area coretan terpenting, serta penandaan bobot atensi untuk memblok kata-kata kunci pada teks. Visualisasi ini krusial agar hasil deteksi dapat diinterpretasikan secara masuk akal, sehingga meningkatkan kepercayaan para pendidik maupun psikolog.
