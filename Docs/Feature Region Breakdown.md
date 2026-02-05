# README — Alasan Beralih dari Region Features (R-CNN) ke Global Features

Dokumen ini menjelaskan alasan tidak menggunakan fitur region/bounding box dan mengapa global features lebih cocok untuk dataset coretan anak (hasil scan dengan background putih).

---

## Ringkasan Singkat
- Region features (R-CNN) gagal menangkap coretan karena model pretrained COCO tidak mengenali bentuk abstrak.
- Output sebelumnya sering kosong (0 region) sehingga fitur tidak informatif untuk model.
- Global features (ResNet pooled) menghasilkan representasi stabil dan konsisten untuk gambar sketsa.

---

## Kenapa R-CNN Tidak Dipakai Lagi

### 1) Ketidakcocokan domain
R-CNN pretrained pada COCO (foto objek nyata), sedangkan coretan anak:
- Bentuknya abstrak, tidak mengikuti kelas objek COCO.
- Struktur garis dan pola lebih dominan daripada objek semantik.

Akibatnya, detektor tidak menemukan objek sehingga tidak ada bounding box yang lolos threshold.

### 2) Output kosong → fitur tidak bermakna
Gejala yang muncul pada eksperimen sebelumnya:
- avg_regions = 0
- score_mean = 0
- Visual box hanya menampilkan gambar asli tanpa kotak

Artinya fitur ROI tidak pernah terbentuk sehingga model menerima informasi visual yang sangat minim.

### 3) R-CNN fokus pada objek, bukan pola garis
Coretan anak lebih cocok dipahami lewat tekstur, pola stroke, dan komposisi.  
R-CNN cenderung mencari objek semantik, sehingga gagal menangkap sinyal visual penting pada sketsa.

---

## Global Features: Solusi yang Lebih Cocok

Global features menggunakan backbone ResNet dan mengambil vektor fitur dari global average pooling.  
Satu gambar direpresentasikan sebagai satu vektor fitur, tanpa proses deteksi objek.

Keuntungan utama:
- Stabil untuk gambar abstrak dan sketsa.
- Tidak tergantung pada bounding box.
- Lebih cepat dan konsisten untuk batch besar.

---

## Perbandingan Singkat

| Aspek | Region Features (R-CNN) | Global Features (ResNet) |
|---|---|---|
| Kecocokan untuk coretan | Rendah | Tinggi |
| Risiko fitur kosong | Tinggi | Rendah |
| Ketergantungan bounding box | Ya | Tidak |
| Kecepatan ekstraksi | Lebih lambat | Lebih cepat |
| Stabilitas hasil | Tidak stabil | Stabil |

---

## Diagram Alur (Mermaid)

### Pipeline Lama (R-CNN)
```mermaid
flowchart LR
    A[Image Coretan] --> B[R-CNN COCO Detector]
    B -->|Tidak ada objek| C[0 Bounding Box]
    C --> D[Features kosong]
    D --> E[Model sulit belajar]
```

### Pipeline Baru (Global Features)
```mermaid
flowchart LR
    A[Image Coretan] --> B[ResNet Global Pooling]
    B --> C[Feature Vector 2048-d]
    C --> D[Representasi stabil]
    D --> E[Model belajar lebih konsisten]
```

---

## Rekomendasi Penggunaan (Global Features)

Untuk dataset coretan anak:
- Gunakan ResNet50 global features
- Gunakan k = 1
- Set img_dim = 2048 saat training

Contoh perintah:
```bash
python extract_regions.py --dataset_dir "./Dataset" --global_backbone resnet50 --k 1 --viz
```

---

## Kapan R-CNN Masih Mungkin Dipakai
R-CNN dapat dipertimbangkan jika:
- Dataset berupa foto objek nyata.
- Ada bounding box yang jelas dan konsisten.
- Tersedia anotasi objek atau fine-tuning detector khusus.

Untuk coretan anak, global features adalah pilihan yang paling masuk akal dan stabil.

