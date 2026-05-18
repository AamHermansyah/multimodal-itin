# SKRIPSI

---

<div align="center">

## INTEGRASI VALENCE-AROUSAL PADA IMAGE-TEXT INTERACTION NETWORK UNTUK KLASIFIKASI EMOSI PADA GAMBAR CORETAN DAN TEKS REFLEKSI ANAK

---

**SKRIPSI**

Diajukan untuk Memenuhi Salah Satu Syarat  
Memperoleh Gelar Sarjana Komputer

---

<br/>

**[LOGO UNIVERSITAS]**

<br/>

---

**Disusun Oleh:**

**Aam Hermansyah**

**227006009**

---

**PROGRAM STUDI INFORMATIKA**

**FAKULTAS TEKNIK**

**UNIVERSITAS SILIWANGI**

**TASIKMALAYA**

**2026**

</div>

---

## Halaman Persetujuan

Skripsi yang berjudul **"Integrasi Valence-Arousal pada Image-Text Interaction Network untuk Klasifikasi Emosi pada Gambar Coretan dan Teks Refleksi Anak"** ini telah disetujui untuk dipertahankan di hadapan Dewan Penguji.

Tasikmalaya, ____________ 2026

**Menyetujui:**

**Pembimbing I**
<br/><br/><br/>
**Siti Yuliyanti, S.T., M.Kom.**
NIP/NIDN: .....................

**Pembimbing II**
<br/><br/><br/>
**Muhammad Al-Husaini, S.T., M.Kom.**
NIP/NIDN: .....................

---

## Halaman Pengesahan

Skripsi yang berjudul **"Integrasi Valence-Arousal pada Image-Text Interaction Network untuk Klasifikasi Emosi pada Gambar Coretan dan Teks Refleksi Anak"** ini telah dipertahankan di hadapan Dewan Penguji pada tanggal [TANGGAL SIDANG] dan dinyatakan **LULUS**.

**Susunan Dewan Penguji:**

1. **Dr. Ir. Aradea, S.T., M.T.** (Penguji I)
   NIP/NIDN: .....................
2. **Neng Ika Kurniati., S.Si., M.Cs** (Penguji II)
   NIP/NIDN: .....................

Mengetahui,
Dekan Fakultas Teknik

<br/><br/><br/>
**[NAMA DEKAN]**
NIP/NIDN: [NIP DEKAN]

---

## Pernyataan Keaslian

Saya yang bertanda tangan di bawah ini:

| | |
|---|---|
| Nama | : Aam Hermansyah |
| NIM | : 227006009 |
| Program Studi | : Informatika |
| Fakultas | : Teknik |

Menyatakan dengan sesungguhnya bahwa skripsi yang berjudul:

**"Integrasi Valence-Arousal pada Image-Text Interaction Network untuk Klasifikasi Emosi pada Gambar Coretan dan Teks Refleksi Anak"**

adalah hasil karya saya sendiri dan bukan merupakan plagiat dari karya orang lain. Apabila dikemudian hari terbukti bahwa skripsi ini merupakan plagiat, maka saya bersedia menerima sanksi akademik sesuai dengan ketentuan yang berlaku.

<br/>

<div align="right">

Tasikmalaya, ____________ 2026

Yang Menyatakan,

<br/><br/><br/>

**Aam Hermansyah**

NIM: 227006009

</div>

---

## Abstrak

Deteksi dini dinamika emosional anak seringkali terhambat oleh keterbatasan mereka dalam berkomunikasi verbal secara langsung. Oleh karena itu, analisis coretan gambar dan teks refleksi menjadi pendekatan psikologis alternatif yang sangat alami. Sayangnya, proses penilaian manual bersifat sangat subjektif, sedangkan model kecerdasan buatan (*machine learning*) yang ada saat ini seringkali mengabaikan kedalaman intensitas emosi anak. Penelitian ini mengusulkan pengembangan arsitektur multimodal *Image-Text Interaction Network* (ITIN) yang secara inovatif diintegrasikan dengan fitur afektif kontinu *Valence-Arousal* (VA) untuk memproses elemen visual gambar dan semantik teks anak secara simultan. Eksperimen pada *dataset* KIDO membuktikan bahwa mekanisme penyelarasan *cross-modal* yang diperkaya dimensi VA berhasil menekan *error rate* relatif sebesar 15,8% dibandingkan model dasar tanpa VA, membuahkan tingkat akurasi sebesar 97,06% untuk klasifikasi *Happiness* dan *Sadness*. Meskipun model mahir mengeksploitasi fitur *Valence* sebagai panduan, sisa sebagian kecil kesalahan prediksi utamanya dipicu oleh teks bernada positif yang sengaja digunakan anak untuk menutupi kesedihannya, sehingga mengecoh sentimen model. Sebagai luaran terapan, model ini difungsikan sebagai sistem pemindai dini untuk memfasilitasi Guru BK, Wali Kelas, dan Orang Tua dalam memberikan pendampingan psikologis yang lebih cepat, objektif, dan tanggap.

**Kata Kunci**: Komputasi Afektif, Pemindai Emosi, Multimodal, Fusi Lintas Modal, Pembelajaran Mendalam.

---

## Abstract

Early detection of children's emotional dynamics is often hindered by their limitations in direct verbal communication. Therefore, analyzing drawings and text reflections serves as a highly natural alternative psychological approach. Unfortunately, manual assessment processes are highly subjective, while existing machine learning models frequently neglect the continuous depth of children's emotional intensity. This study proposes the development of a multimodal Image-Text Interaction Network (ITIN) architecture innovatively integrated with continuous Valence-Arousal (VA) affective features to simultaneously process visual elements and textual semantics. Experiments on the KIDO dataset demonstrate that the VA-enriched cross-modal alignment mechanism successfully reduced the relative error rate by 15.8% compared to the baseline model without VA, yielding a 97.06% accuracy for Happiness and Sadness classification. Although the model is proficient at exploiting Valence features as a guide, the remaining small fraction of prediction errors is primarily triggered by falsely positive texts used by children to mask their sadness, which deceive the system's sentiment analysis. As an applied outcome, this model functions as an early scanning system to facilitate school counselors, teachers, and parents in providing faster, objective, and responsive psychological support.

**Keywords**: Affective Computing, Emotion Scanning, Multimodal, Cross-modal Fusion, Deep Learning.

---

## Kata Pengantar

Puji syukur senantiasa penulis panjatkan ke hadirat Tuhan Yang Maha Esa atas segala rahmat dan karunia-Nya, sehingga penulis dapat menyelesaikan penyusunan skripsi yang berjudul **"Integrasi Valence-Arousal pada Image-Text Interaction Network untuk Klasifikasi Emosi pada Gambar Coretan dan Teks Refleksi Anak"**.

Skripsi ini disusun sebagai salah satu syarat untuk memperoleh gelar Sarjana Komputer pada Program Studi Informatika, Fakultas Teknik, Universitas Siliwangi.

Penulis menyadari bahwa skripsi ini tidak akan terwujud tanpa adanya bantuan, bimbingan, dan dukungan dari berbagai pihak sejak awal masa studi hingga tahap penyelesaian. Oleh karena itu, pada kesempatan ini penulis ingin menyampaikan ucapan terima kasih yang sebesar-besarnya kepada:
1. Rektor Universitas Siliwangi beserta jajarannya.
2. Dekan Fakultas Teknik, Bapak/Ibu [Nama Dekan].
3. Ketua Program Studi Informatika, Bapak/Ibu [Nama Kaprodi].
4. Ibu Siti Yuliyanti, S.T., M.Kom. dan Bapak Muhammad Al-Husaini, S.T., M.Kom., selaku Dosen Pembimbing yang selalu sabar meluangkan waktu untuk memberikan arahan, koreksi, saran, dan motivasi selama proses penelitian dan penyusunan skripsi ini.
5. Segenap Bapak dan Ibu Dosen Program Studi Informatika yang telah membekali ilmu pengetahuan yang sangat berharga selama masa perkuliahan.
6. Kedua orang tua tercinta dan keluarga besar yang selalu memberikan dukungan moral, material, dan doa yang tiada henti.
7. Rekan-rekan mahasiswa dan seluruh pihak yang tidak dapat penulis sebutkan satu per satu yang telah banyak membantu dalam kelancaran pengerjaan skripsi ini.

Penulis menyadari bahwa skripsi ini masih jauh dari kata sempurna. Oleh karena itu, kritik dan saran yang membangun sangat penulis harapkan demi kesempurnaan dan pengembangan penelitian di masa mendatang. Akhir kata, semoga skripsi ini dapat memberikan sumbangsih dan manfaat bagi perkembangan ilmu pengetahuan, khususnya di ranah Kecerdasan Buatan (*Artificial Intelligence*) dan aplikasinya dalam bidang psikologi anak.

<br/>
<div align="right">

Tasikmalaya, ____________ 2026

**Aam Hermansyah**

</div>

---

## Daftar Isi

| No. | BAB | Halaman |
|-----|-----|---------|
| | HALAMAN JUDUL | i |
| | HALAMAN PERSETUJUAN | ii |
| | HALAMAN PENGESAHAN | iii |
| | PERNYATAAN KEASLIAN | iv |
| | ABSTRAK | v |
| | ABSTRACT | vi |
| | KATA PENGANTAR | vii |
| | DAFTAR ISI | viii |
| | DAFTAR GAMBAR | x |
| | DAFTAR TABEL | xi |
| | | |
| **1** | **BAB I PENDAHULUAN** | 1 |
| | 1.1 Latar Belakang | 1 |
| | 1.2 Rumusan Masalah | 4 |
| | 1.3 Tujuan Penelitian | 5 |
| | 1.4 Manfaat Penelitian | 5 |
| | 1.5 Batasan Masalah | 6 |
| | | |
| **2** | **BAB II LANDASAN TEORI** | 8 |
| | 2.1 Tinjauan Pustaka | 8 |
| | 2.2 Dasar Teori | 10 |
| | 2.3 Kerangka Pemikiran | 25 |
| | | |
| **3** | **BAB III METODOLOGI PENELITIAN** | 27 |
| | 3.1 Metode Penelitian | 27 |
| | 3.2 Alur Penelitian | 28 |
| | 3.3 Dataset | 29 |
| | 3.4 Arsitektur Sistem | 32 |
| | 3.5 Implementasi | 38 |
| | 3.6 Evaluasi | 42 |
| | 3.7 Diagram Alur Data | 45 |
| | 3.8 Kerangka Kerja Penelitian | 46 |
| | 3.9 Ringkasan | 47 |
| | | |
| **4** | **BAB IV HASIL DAN PEMBAHASAN** | 48 |
| | 4.1 Hasil Penelitian | 48 |
| | 4.2 Pembahasan | 55 |
| | | |
| **5** | **BAB V PENUTUP** | 60 |
| | 5.1 Kesimpulan | 60 |
| | 5.2 Saran | 61 |
| | | |
| | **DAFTAR PUSTAKA** | 62 |
| | **LAMPIRAN** | 66 |

---

## Daftar Gambar

| No. | Keterangan | Halaman |
|-----|------------|---------|
| 2.1 | Posisi Penelitian Ini dalam Lanskap SOTA | 10 |
| 2.2 | Circumplex Model of Affect | 11 |
| 2.3 | Arsitektur Dasar CNN | 14 |
| 2.4 | Arsitektur BERT | 17 |
| 2.5 | Cross-Modal Attention | 20 |
| 2.6 | Paradigma Multimodal Learning | 22 |
| 2.7 | Arsitektur ITIN | 24 |
| 2.8 | Kerangka Pemikiran Penelitian | 27 |
| 3.1 | Diagram Alur Penelitian | 28 |
| 3.2 | Contoh Sampel Dataset KIDO | 30 |
| 3.3 | Arsitektur Sistem ITIN dengan Integrasi VA | 33 |
| 3.4 | Pipeline Ekstraksi Fitur Region | 34 |
| 3.5 | Arsitektur Text Encoder | 35 |
| 3.6 | Arsitektur VA Regressor | 36 |
| 3.7 | Mekanisme GatedFusionNew | 37 |
| 3.8 | Alur Pelatihan VA Regressor | 40 |
| 3.9 | Alur Pelatihan ITIN Classifier | 41 |
| 3.10 | Diagram Alur Data | 45 |
| 3.11 | Kerangka Kerja Penelitian | 46 |

---

## Daftar Tabel

| No. | Keterangan | Halaman |
|-----|------------|---------|
| 2.1 | Perkembangan Penelitian Klasifikasi Emosi pada Coretan Anak | 9 |
| 2.2 | Ringkasan SOTA Pembelajaran Multimodal | 10 |
| 2.3 | Perkembangan SOTA Pendekatan Valence-Arousal | 11 |
| 2.4 | Perbandingan Komprehensif Penelitian SOTA | 12 |
| 2.5 | Dimensi pada Circumplex Model of Affect | 13 |
| 2.6 | Elemen Visual dan Asosiasi Emosi pada Coretan Anak | 14 |
| 2.7 | Fungsi Layer pada CNN | 16 |
| 2.8 | Varian ResNet yang Digunakan | 16 |
| 2.9 | Strategi Fusi Multimodal | 22 |
| 3.1 | Karakteristik Dataset KIDO | 29 |
| 3.2 | Karakteristik Dataset EmoBank | 31 |
| 3.3 | Statistik Distribusi VA pada EmoBank | 31 |
| 3.4 | Parameter Deteksi Ink-based | 34 |
| 3.5 | Dimensi Input Dual-Branch Classifier | 38 |
| 3.6 | Spesifikasi Perangkat Keras | 39 |
| 3.7 | Spesifikasi Perangkat Lunak | 39 |
| 3.8 | Hyperparameter VA Regressor | 40 |
| 3.9 | Hyperparameter ITIN | 41 |
| 3.10 | Metrik Evaluasi Klasifikasi | 42 |
| 3.11 | Metrik Regresi VA | 43 |
| 3.12 | Skenario Pengujian | 44 |
