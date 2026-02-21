# SKRIPSI

---

<div align="center">

## INTEGRASI VALENCE-AROUSAL PADA IMAGE-TEXT INTERACTION NETWORK UNTUK KLASIFIKASI EMOSI PADA CORETAN ANAK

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

**[NAMA MAHASISWA]**

**[NIM]**

---

**PROGRAM STUDI [NAMA PROGRAM STUDI]**

**FAKULTAS [NAMA FAKULTAS]**

**[NAMA UNIVERSITAS]**

**[KOTA]**

**2026**

</div>

---

## Halaman Persetujuan

*(Halaman ini akan diisi setelah skripsi disetujui oleh dosen pembimbing)*

---

## Halaman Pengesahan

*(Halaman ini akan diisi setelah skripsi disahkan oleh tim penguji)*

---

## Pernyataan Keaslian

Saya yang bertanda tangan di bawah ini:

| | |
|---|---|
| Nama | : [NAMA MAHASISWA] |
| NIM | : [NIM] |
| Program Studi | : [NAMA PROGRAM STUDI] |
| Fakultas | : [NAMA FAKULTAS] |

Menyatakan dengan sesungguhnya bahwa skripsi yang berjudul:

**"Integrasi Valence-Arousal pada Image-Text Interaction Network untuk Klasifikasi Emosi pada Coretan Anak"**

adalah hasil karya saya sendiri dan bukan merupakan plagiat dari karya orang lain. Apabila dikemudian hari terbukti bahwa skripsi ini merupakan plagiat, maka saya bersedia menerima sanksi akademik sesuai dengan ketentuan yang berlaku.

<br/>

<div align="right">

[KOTA], ____________ 2026

Yang Menyatakan,

<br/><br/><br/>

**[NAMA MAHASISWA]**

NIM: [NIM]

</div>

---

## Abstrak

**Integrasi Valence-Arousal pada Image-Text Interaction Network untuk Klasifikasi Emosi pada Coretan Anak**

Klasifikasi emosi berbasis gambar coretan anak merupakan bidang penelitian yang penting dalam *affective computing* dan psikologi perkembangan. Penelitian sebelumnya umumnya menggunakan pendekatan unimodal yang hanya mengandalkan fitur visual atau label emosi diskret, sehingga tidak mampu menangkap nuansa emosi secara menyeluruh. Penelitian ini mengusulkan pendekatan multimodal dengan mengintegrasikan fitur **Valence-Arousal (VA)** ke dalam arsitektur **Image-Text Interaction Network (ITIN)** untuk klasifikasi emosi pada coretan anak dengan pengayaan informasi afektif kontinu.

Metode yang digunakan meliputi: (1) ekstraksi fitur visual menggunakan ResNet50 dengan pendekatan *ink-based detection*, (2) ekstraksi fitur tekstual menggunakan BERT dan BiGRU, (3) regresi Valence-Arousal menggunakan RoBERTa yang dilatih pada dataset EmoBank, dan (4) fusi multimodal menggunakan *cross-modal attention* dan *adaptive gating*. Evaluasi dilakukan pada dataset KIDO yang berisi 10.860 gambar coretan dari 5.430 siswa berusia 6-14 tahun.

Hasil penelitian menunjukkan bahwa integrasi fitur Valence-Arousal ke dalam arsitektur ITIN dapat meningkatkan representasi emosi dengan menyediakan informasi afektif kontinu yang melengkapi fitur visual dan tekstual. Kontribusi utama penelitian ini adalah pengembangan arsitektur multimodal untuk klasifikasi emosi diskret pada gambar coretan anak melalui integrasi tiga sumber informasi: fitur visual, fitur tekstual, dan fitur Valence-Arousal.

**Kata Kunci:** Klasifikasi Emosi, Coretan Anak, Multimodal Learning, Valence-Arousal, ITIN, Deep Learning

---

## Abstract

**Integration of Valence-Arousal in Image-Text Interaction Network for Emotion Classification from Children's Drawings**

Emotion classification based on children's drawings is an important research area in affective computing and developmental psychology. Previous research generally used unimodal approaches that only relied on visual features or discrete emotion labels, thus unable to capture emotional nuances comprehensively. This study proposes a multimodal approach by integrating **Valence-Arousal (VA)** features into the **Image-Text Interaction Network (ITIN)** architecture for emotion classification with continuous affective enrichment from children's drawings.

The methods used include: (1) visual feature extraction using ResNet50 with ink-based detection approach, (2) textual feature extraction using BERT and BiGRU, (3) Valence-Arousal regression using RoBERTa trained on EmoBank dataset, and (4) multimodal fusion using cross-modal attention and adaptive gating. Evaluation was conducted on the KIDO dataset containing 10,860 drawings from 5,430 students aged 6-14 years.

The results show that integrating Valence-Arousal features into the ITIN architecture can enhance emotion representation by providing continuous affective information that complements visual and textual features. The main contribution of this research is the development of a multimodal architecture for discrete emotion classification on children's drawings by integrating three sources of information: visual features, textual features, and Valence-Arousal features.

**Keywords:** Emotion Classification, Children's Drawings, Multimodal Learning, Valence-Arousal, ITIN, Deep Learning

---

## Kata Pengantar

*(Halaman ini akan diisi dengan ucapan terima kasih dan pengantar dari penulis)*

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
