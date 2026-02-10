# Laporan Cakupan Metodologi Penelitian (Sinkron dengan Kode)

Tanggal audit: 10 Februari 2026

Dokumen ini memvalidasi apakah implementasi program saat ini sudah mencakup komponen metodologi penelitian yang ditargetkan.

## Ringkasan Status

| Komponen | Status | Implementasi Utama |
|---|---|---|
| 3.1 Arsitektur umum model multimodal | Tercakup | `itin_model.py` (`ITINEmotionClassifier`) |
| 3.2 Ekstraksi fitur visual | Tercakup | `extract_regions.py` (ink-based bbox + ResNet) |
| 3.3 Ekstraksi fitur teks | Tercakup | `itin_model.py` (`BERTGRUContext`) |
| 3.4 Cross-modal alignment | Tercakup | `itin_model.py` (`qkv_attention`, `GatedFusionNew`) |
| 3.5 Cross-modal gating | Tercakup | `itin_model.py` (`gate_v1`, `gate_v2`) |
| 3.6 Integrasi contextual features | Tercakup | `itin_model.py` (`ImageGlobalEncoder`, sentence context, weighted branch fusion) |
| 3.7 Klasifikasi emosi | Tercakup | `itin_model.py`, `train_itin.py`, `predict.py` |

## Detail Validasi

### 3.1 Arsitektur Umum Model

Implementasi utama berada pada kelas `ITINEmotionClassifier` di `itin_model.py`. Input forward meliputi region features, token teks (`input_ids`, `attention_mask`), citra global (`image_tensor`), dan VA opsional.

### 3.2 Ekstraksi Fitur Visual

Implementasi menggunakan pendekatan ink-based, bukan Faster R-CNN COCO:

- Deteksi region: segmentasi tinta + contour + bounding box (`detect_bboxes_ink`) di `extract_regions.py`.
- Skoring box: kombinasi `ink_ratio` dan `relative_area`.
- Ekstraksi fitur region: crop per box + backbone `resnet18`/`resnet50`, disimpan sebagai `.npz`.
- Struktur output default: `Dataset/Bottom/Images/train/...` dan `Dataset/Bottom/Images/test/...`.

### 3.3 Ekstraksi Fitur Teks

Implementasi di `BERTGRUContext` (`itin_model.py`):

- `bert-base-uncased` untuk token-level embedding.
- BiGRU bidirectional untuk konteks.
- Context sentence diperoleh dari mean pooling sequence output.

### 3.4 Cross-Modal Alignment Module

Alignment diimplementasikan dengan `qkv_attention` pada `itin_model.py` dan dipakai dua arah:

- text query terhadap image key/value
- image query terhadap text key/value

Ini membentuk afinitas lintas modalitas region-word dan word-region.

### 3.5 Cross-Modal Gating Module

Implementasi gating di `GatedFusionNew.forward()`:

- fitur dinormalisasi L2
- gate dihitung dengan sigmoid dari kemiripan dot-product
- gate mengatur kontribusi fitur cross-modal sebelum residual fusion

### 3.6 Integrasi Contextual Features

Integrasi konteks dilakukan sebagai berikut:

- konteks visual global: `ImageGlobalEncoder` (ResNet18 global branch)
- konteks tekstual: sentence context dari `BERTGRUContext`
- fitur VA opsional: proyeksi linear `2 -> va_proj_dim` (default 64)
- fusion akhir dua branch menggunakan bobot default:
  - `w_img_branch = 0.7`
  - `w_txt_branch = 0.3`

### 3.7 Klasifikasi Emosi

Klasifikasi dilakukan dengan dua FC branch:

- branch image: `[fused, img_ctx, va_proj?] -> FC -> logits`
- branch text: `[fused, txt_ctx, va_proj?] -> FC -> logits`
- logits akhir: weighted sum dua branch

Loss training klasifikasi di `train_itin.py` memakai `CrossEntropyLoss`. Pada inferensi di `predict.py`, probabilitas dihitung dengan `softmax` dan kelas dipilih via `argmax`.

## Catatan Implementasi Tambahan

- Evaluasi pada `train_itin.py` dilakukan pada validation split internal (`val_ratio`, default 0.1 dari data train), bukan langsung pada split test.
- Prediksi (`predict.py`) mengelola fitur region di `Dataset/Predict/Bottom/` dan akan membuat `.npz` otomatis bila belum ada.
- Pipeline VA terpisah:
  - training: `train_va_regressor.py`
  - ekstraksi VA dataset: `extract_va.py`
  - penggunaan saat inferensi: `predict.py` saat checkpoint ITIN dikonfigurasi dengan `use_va=True`.

## Kesimpulan

Semua komponen metodologi inti (3.1-3.7) sudah tercakup pada implementasi kode saat ini. Dokumen ini merefleksikan arsitektur aktual berbasis ink-based region extraction, BERT+BiGRU, gated cross-modal fusion, dan dual-branch weighted classifier.

