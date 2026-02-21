# BAB 5
# KESIMPULAN DAN SARAN

---

## 5.1 Kesimpulan

Berdasarkan serangkaian proses perancangan, implementasi, prapelatihan regresi, hingga evaluasi komprehensif pada arsitektur hibrida *Image-Text Interaction Network* (ITIN) berbasis inklusi fitur *Valence-Arousal* (VA) untuk sentimen klasifikasi coretan anak, dapat dideduksikan beberapa kesimpulan krusial sebagai berikut:

1. **Validasi Model Estimasi Afektif**: Eksekusi *VA Regressor* bermesin *encoder* RoBERTa-base yang dikalibrasi pada korpus *benchmark* EmoBank terbukti cakap meramalkan kuantifikasi afeksi laten dari literal teks (*CCC Valence* mencapai 0.7753, *MSE Total* 0.0561). Hasil pengujian memastikan instrumen gramatikal bahasa anak diproyeksikan secara presisi menuju matriks emosi dimensional yang stabil.
2. **Superioritas Fusi Dual-Modalitas ITIN+VA**: Pengayaan kerangka hierarki *deep learning* ITIN via sumbangsih matriks polaritas kontinu VA memvalidasi hipotesis performansi utama, sukses menorehkan angka akurasi absolut sebesar 97.29% pada leksikon uji dataset KIDO. Kalkulasi performa ini mendokumentasikan margin lonjakan evaluasi komputatif yang masif (sebesar ~20-22% keutamaan relatif) manakala dikonfrontasikan dengan arsitektur unimodal generik.
3. **Resiliensi Mekanis Pengurai Resolusi Konflik**: Manifestasi algoritme penapisan *Cross-Modal Attention* parsial dalam gerbang *GatedFusionNew* memvalidasi fungsionalitasnya dalam mengebiri disorientasi probabilitas akibat redudansi informasi antar piksel abstrak dan kalimat ganda. Analisis heuristik kesalahan menggarisbawahi reduksi distorsi misklasifikasi pada sampel perbatasan (*borderline cases*), ditekan kuat oleh penyelarasan dwi-modal yang dikontekstualisasikan matrik skalar afeksi berimbang.

---

## 5.2 Saran

Menindaklanjuti kapabilitas komputasional cetak biru arsitektur pendeteksian sentimen saat ini serta merefleksikan aneka limitasi observasional selama proses prapenelitian, beberapa urgensi bagi pengembangan riset keilmuan lanjutan dimandatkan sebagai berikut:

1. **Perluasan Spektrum Komparasi Multikelas**: Rekayasa taksonomi emosi (*emotion taxonomy engineering*) diamanatkan berevolusi melompat melampaui kerangka biner polar (*Happy/Sad*) guna mengakomodir klasifikasi resolusi skala tinggi (misal: *Anger, Fear, Surprise, Disgust*). Desain tersebut menuntut inisiasi *crowdsourcing* perakitan anotasi silang-demografi untuk mensubsitusi limitasi label KIDO saat ini.
2. **Eskalasi Resolusi Modul Dimensi *Arousal***: Penemuan inkonsistensi rasio simpangan parametrik *Arousal* (CCC 0.5561) merekomendasikan komparasi utilisasi basis *encoder* bahasa bermassa parameter mega-dimensi (layaknya generasi *DeBERTa* atau iterasi *RoBERTa-large*). Sokongan injeksi aturan deteksi sintaksis leksikal murni terfokus anak diyakini krusial mendongkrak kebergunaan akurasi agregasi emosi.
3. **Universalisasi Ketegaran Silang-Kultural**: Indikator generalisasi luaran wajib diverifikasi menilik kompatibilitas eksekusinya melintasi disparitas *dataset* anak varian lintas letak geografis (*cross-border benchmarking*). Mekanisme ini sentral membersihkan model dari kontaminasi bias translasi bahasa ibu (Turki-ke-Inggris) sembari mengukur elastisitas fusi pada keberagaman instinktif seni abstrak non-identikal.
4. **Adopsi Aras *Explainable Artificial Intelligence* (XAI)**: Infiltrasi visualisasi transparansi keputusan deterministik algoritma wajib ditingkatkan. Penjejalan skema translasi diagnostik semacam *Grad-CAM* iteratif pada lintasan layer visual serta pemetaan *Attention Matrix* berarsitektur leksikal mendesak diaplikasikan. Adopsi intervensi interpretasi kasat mata bermaksud menjustifikasi kegunaan fungsional klinis, menempatkan klasifikasi *deep-learning* ini selaku pilar pra-skrining terjangkau oleh pakar psikologi anak dan spesialis patologi pendidik.

---

**[Akhir Dokumen]**
