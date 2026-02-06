# README — Region Features (Ink-BBox)

Dokumen ini menjelaskan alasan memakai **region features** berbasis **ink-based bounding box** untuk dataset coretan anak, serta membedakannya dari pendekatan R-CNN COCO dan global features.

---

## Ringkasan
- Kita **tidak** menggunakan R-CNN pretrained COCO karena domain coretan anak sangat berbeda dari foto objek nyata.
- Kita memakai **ink segmentation + contour** untuk mendeteksi area coretan, lalu **crop** tiap box dan ekstrak fitur ResNet per region.
- Hasilnya: region features lebih stabil dari R-CNN dan tetap mempertahankan informasi lokal (lebih detail daripada global pooling).

---

## Kenapa Bukan R-CNN COCO
1. Domain mismatch
   - R-CNN COCO mencari objek semantik (mobil, orang, dll).
   - Coretan anak bersifat abstrak, tidak sesuai label COCO.
2. Sering kosong
   - Detektor tidak menemukan objek, hasil 0 box.
   - Model mendapat fitur kosong, learning menjadi lemah.

---

## Kenapa Ink-BBox Lebih Cocok
- Tidak bergantung pada label objek, hanya pada **tinta/garis** di kertas.
- Box merepresentasikan **gumpalan coretan** (stroke clusters).
- Lebih robust untuk sketsa abstrak.
- Tetap menjaga informasi lokal yang hilang pada global features.

---

## Perbandingan Singkat

| Aspek | R-CNN COCO | Ink-BBox (Saat Ini) | Global Features |
|---|---|---|---|
| Kecocokan untuk coretan | Rendah | Tinggi | Sedang |
| Risiko box kosong | Tinggi | Rendah | Tidak ada |
| Informasi lokal | Ada | Ada | Tidak |
| Stabilitas hasil | Tidak stabil | Stabil | Stabil |

---

## Pipeline Ink-BBox (Mermaid)

```mermaid
flowchart LR
    A[Image Coretan] --> B[Ink Segmentation + Contours]
    B --> C[Bounding Boxes]
    C --> D[Crop per Box]
    D --> E[ResNet Features per Region]
    E --> F[.npz: features, boxes, scores, hw]
```

---

## Rekomendasi Penggunaan

Contoh perintah:
```bash
python extract_regions.py --dataset_dir "./Dataset" --backbone resnet50 --k 36 --viz
```

Jika coretan kecil dan box terlalu sedikit:
- Turunkan `--min_area`
- Naikkan `--dilate`
- Uji `--binarize adaptive`

---

## Catatan
- Global features masih bisa dipakai sebagai baseline (k=1), tetapi untuk eksplorasi lokal disarankan menggunakan ink-bbox.
- Pipeline ini sepenuhnya berbasis **ink mask** sehingga cocok untuk coretan anak dengan background putih.
