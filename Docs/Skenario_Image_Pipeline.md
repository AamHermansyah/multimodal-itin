# Skenario Penerapan: Pipeline Image (Visual)

## Pendahuluan

Dokumen ini menjelaskan secara manual (step-by-step) bagaimana **jalur image** pada sistem ITIN memproses sebuah gambar coretan anak, mulai dari file gambar mentah hingga menjadi vektor fitur yang siap masuk ke modul fusi. Semua angka dan dimensi mengikuti implementasi aktual di `extract_regions.py` dan `itin_model.py`.

---

## Input Awal

Sebuah file gambar coretan anak, misalnya:

```
Dataset/Images/Train/happy_0001.png
```

**Spesifikasi input:**
- Format: PNG/JPG
- Ukuran: Bervariasi (misal 640 × 480 piksel)
- Konten: Coretan tangan anak di atas kertas putih
- Label emosi: Happy

---

## Tahap 1: Praproses Gambar → Deteksi Region (Ink-Based Bounding Box)

> **Fungsi:** `detect_bboxes_ink()` di `extract_regions.py`

### 1.1 Konversi ke Grayscale

```
Input:  Gambar BGR [480, 640, 3]
Output: Gambar grayscale [480, 640]
```

Gambar RGB dikonversi ke skala abu-abu menggunakan `cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)`.

**Contoh manual:**
- Piksel (100, 200) dengan nilai RGB (50, 40, 30) → Grayscale ≈ 40

### 1.2 Binarisasi (Otsu Thresholding)

```
Input:  Gambar grayscale [480, 640]
Output: Mask biner [480, 640] (nilai 0 atau 255)
```

Otsu thresholding secara otomatis menentukan ambang batas optimal untuk memisahkan area tinta (coretan) dari latar belakang kertas.

**Contoh manual:**
- Threshold Otsu ditemukan = 180
- Piksel grayscale 40 → 0 (tinta / gelap)
- Piksel grayscale 230 → 255 (kertas / terang)

### 1.3 Inversi Mask

```
Input:  Mask biner [480, 640] (kertas=255, tinta=0)
Output: Mask ink [480, 640] (tinta=255, kertas=0)
```

Karena coretan anak biasanya berwarna gelap di atas kertas putih (`mean > 127`), mask diinversi agar area tinta bernilai 255 (putih) dan latar belakang bernilai 0 (hitam).

### 1.4 Operasi Morfologi

```
Input:  Mask ink [480, 640]
Output: Mask ink bersih [480, 640]
```

Dua operasi **morphological closing** (iterasi = 2) dengan kernel ellipse berukuran 7×7 diterapkan untuk:
- Menutup celah kecil antar goresan
- Menghubungkan garis yang terputus

**Parameter:**
| Parameter | Nilai | Fungsi |
|-----------|-------|--------|
| `dilate` | 7 | Ukuran kernel |
| `close_iter` | 2 | Jumlah iterasi closing |
| `open_iter` | 0 | Jumlah iterasi opening |

### 1.5 Deteksi Kontur & Bounding Box

```
Input:  Mask ink bersih [480, 640]
Output: List bounding box [(x1,y1,x2,y2), ...] + scores
```

`cv2.findContours()` mendeteksi kontur dari mask ink, lalu setiap kontur dikonversi menjadi bounding box.

**Contoh manual (3 kontur terdeteksi):**

| Kontur | Bounding Box (x1,y1,x2,y2) | Area (piksel) | Lolos `min_area=300`? |
|--------|---------------------------|---------------|----------------------|
| Pohon besar | (50, 100, 250, 350) | 50.000 | ✅ Ya |
| Matahari | (400, 20, 520, 140) | 14.400 | ✅ Ya |
| Titik kecil | (300, 400, 310, 410) | 100 | ❌ Tidak (< 300) |

**Perhitungan skor pseudo-confidence:**

$$\text{score} = 0.7 \times \text{ink\_ratio} + 0.3 \times \min(1.0,\; \text{rel\_area} \times 5.0)$$

Contoh untuk kontur "Pohon besar":
- `ink_ratio` = jumlah piksel tinta dalam ROI / total piksel ROI = 0.6
- `rel_area` = 50.000 / (640 × 480) = 0.163
- `score` = 0.7 × 0.6 + 0.3 × min(1.0, 0.163 × 5.0) = 0.42 + 0.3 × 0.813 = **0.664**

### 1.6 Merge Overlapping Boxes

```
Input:  List bounding box [N boxes]
Output: List bounding box [M boxes] (M ≤ N)
```

Box yang saling overlap (IoU > 0.15) digabung menjadi satu box yang mencakup keduanya. Ini penting untuk menyatukan bagian-bagian objek yang berdekatan.

**Hasil pada contoh ini:** 2 boxes lolos → tidak ada overlap → 2 boxes tetap.

---

## Tahap 2: Crop Region & Ekstraksi Fitur ResNet50

> **Fungsi:** `extract_region_features()` di `extract_regions.py`

### 2.1 Crop per Region

```
Input:  Gambar asli (PIL) + list bounding box
Output: List crop gambar per region
```

Setiap bounding box dipotong dari gambar asli menggunakan `img_pil.crop((x1, y1, x2, y2))`.

**Contoh:**
- Crop 1 (Pohon): Region (50, 100, 250, 350) → gambar 200×250
- Crop 2 (Matahari): Region (400, 20, 520, 140) → gambar 120×120

### 2.2 Transform Gambar (Resize + Normalize)

```
Input:  Crop gambar [variabel ukuran]
Output: Tensor [3, 224, 224]
```

Setiap crop di-transform:
1. **Resize** ke 224 × 224 piksel
2. **ToTensor** → nilai piksel dinormalisasi ke [0, 1]
3. **Normalize** dengan mean/std ImageNet:
   - mean = [0.485, 0.456, 0.406]
   - std = [0.229, 0.224, 0.225]

**Contoh manual (1 piksel):**
- Piksel RGB crop: (128, 200, 50)
- Setelah ToTensor: (0.502, 0.784, 0.196)
- Setelah Normalize:
  - R: (0.502 − 0.485) / 0.229 = **0.074**
  - G: (0.784 − 0.456) / 0.224 = **1.464**
  - B: (0.196 − 0.406) / 0.225 = **−0.933**

### 2.3 Forward Pass ResNet50

```
Input:  Batch tensor [N_regions, 3, 224, 224]
Output: Fitur vektor [N_regions, 2048]
```

Setiap crop dilewatkan ke **ResNet50** (tanpa fully connected terakhir, menggunakan `avgpool` sebagai output). Hasilnya adalah vektor 2048-dimensi per region.

**Contoh:**
- Crop 1 (Pohon): [3, 224, 224] → ResNet50 → **[2048]**
- Crop 2 (Matahari): [3, 224, 224] → ResNet50 → **[2048]**

### 2.4 Padding ke K Region

```
Input:  Fitur [N_regions, 2048] (N bervariasi per gambar)
Output: Fitur [K, 2048] (K=36 tetap)
```

Agar semua gambar memiliki jumlah region yang seragam:
- **Jika N < K (36):** Tambahkan baris nol (zero padding)
- **Jika N > K (36):** Ambil K region dengan skor tertinggi

**Contoh (N=2, K=36):**
```
Region Features shape sebelum padding: [2, 2048]
→ Tambah 34 baris nol
→ Region Features shape setelah padding: [36, 2048]
```

### 2.5 Simpan ke File NPZ

```
Output file: Dataset/RegionFeatures/Train/happy_0001.npz
```

| Key | Shape | Tipe | Deskripsi |
|-----|-------|------|-----------|
| `features` | [36, 2048] | float16 | Fitur region ResNet50 |
| `boxes` | [36, 4] | float32 | Koordinat bounding box |
| `scores` | [36] | float32 | Skor pseudo-confidence |
| `image_h` | skalar | int | Tinggi gambar asli |
| `image_w` | skalar | int | Lebar gambar asli |
| `num_boxes` | skalar | int | Jumlah region asli (sebelum padding) |

---

## Tahap 3: Proyeksi ke Ruang Embedding (Dalam Model ITIN)

> **Kelas:** `EncoderImagePrecomp` di `itin_model.py`

### 3.1 Linear Projection

```
Input:  Region features [B, 36, 2048]
Output: Image sequence [B, 36, 1024]
```

Matriks `features` yang dimuat dari file NPZ dimasukkan ke lapisan linear untuk diproyeksikan dari dimensi 2048 ke dimensi embedding 1024.

$$\text{feat} = W \cdot x + b \quad \text{dimana } W \in \mathbb{R}^{1024 \times 2048}$$

### 3.2 L2 Normalization

```
Input:  Projected features [B, 36, 1024]
Output: Normalized features [B, 36, 1024]
```

Setiap vektor region di-normalisasi ke unit length:

$$\hat{x}_i = \frac{x_i}{\|x_i\|_2}$$

---

## Tahap 4: Ekstraksi Konteks Visual Global

> **Kelas:** `ImageGlobalEncoder` di `itin_model.py`

### 4.1 Resize & Forward ResNet18

```
Input:  Gambar asli (full image) [B, 3, 224, 224]
Output: Global context [B, 512]
```

Gambar asli (bukan region) dilewatkan ke **ResNet18** (tanpa FC layer). Output berupa vektor 512-dimensi yang menangkap konteks visual keseluruhan gambar.

**Mengapa ResNet18?** Untuk konteks global, tidak diperlukan representasi se-detail region. ResNet18 lebih ringan (18 vs 50 layers) dan menghasilkan dimensi lebih kecil (512 vs 2048).

---

## Ringkasan Alur Lengkap

```
Gambar Coretan Anak (640×480)
    │
    ├─► [Tahap 1] Praproses + Deteksi Ink Region
    │       Grayscale → Binarisasi → Morfologi → Kontur → Bounding Box
    │       Output: 2 region terdeteksi
    │
    ├─► [Tahap 2] Crop + ResNet50
    │       2 crops → resize 224×224 → ResNet50 → [2, 2048]
    │       Padding ke K=36 → [36, 2048]
    │       Simpan: happy_0001.npz
    │
    ├─► [Tahap 3] Proyeksi Embedding (dalam ITIN)
    │       [36, 2048] → Linear → L2Norm → [36, 1024]
    │       = img_seq (masuk ke GatedFusionNew)
    │
    └─► [Tahap 4] Konteks Global (dalam ITIN)
            Full image → ResNet18 → [512]
            = img_ctx (masuk ke Dual-Branch Classifier)
```

### Dimensi Akhir yang Masuk ke Modul Selanjutnya

| Komponen | Dimensi | Tujuan |
|----------|---------|--------|
| `img_seq` | [B, 36, 1024] | Input ke GatedFusionNew (cross-modal attention dengan teks) |
| `img_ctx` | [B, 512] | Input ke Image Branch classifier (konteks global) |

Kedua output ini kemudian digabungkan dengan output dari pipeline teks dan fitur VA pada modul fusi dan klasifikasi akhir.
