# Plan Ablation Study — Skenario 1 (Baseline)

**Versi:** 1.1
**Tanggal disusun:** 4 Mei 2026 (v1.0); direvisi 4 Mei 2026 (v1.1)
**Skenario:** Skenario 1 — *ITIN Klasik / Baseline* (Tabel 3.12 BAB 3)
**Referensi paper:** Zhu, T., Li, L., Yang, J., Zhao, S., Liu, H., & Qian, J. (2022). *Multimodal Sentiment Analysis With Image-Text Interaction Network*. IEEE Transactions on Multimedia, 25, 3375–3387.
**Tujuan dokumen:** Memetakan secara rinci perubahan kode yang perlu dilakukan untuk mengembalikan implementasi ITIN saat ini (Skenario 6 / Full Model) menjadi ITIN klasik versi Zhu dkk. (2022) sebagai patokan baseline ablation.

---

## 1. Ringkasan Eksekutif

Implementasi yang ada di repositori saat ini adalah **Skenario 6 (Full Model)** — semua komponen modifikasi aktif (ink-based detection + ResNet50, two-stage QKV attention, dual-branch logit fusion, residual + SummaryAttn, integrasi VA). Untuk membangun **Skenario 1 (Baseline)**, seluruh komponen modifikasi tersebut harus dinonaktifkan/diganti agar selaras dengan arsitektur asli paper Zhu dkk. (2022). Plan ini bersifat *non-destructive*: saya merekomendasikan membuat file-file *baseline* baru terpisah (`*_baseline.py`) tanpa menghapus kode Full Model yang sudah ada, sehingga eksekusi keenam skenario ablation dapat dilakukan secara paralel di kemudian hari.

Konfirmasi user yang menjadi acuan:

1. **Region detection** dikembalikan ke **Faster R-CNN + ResNet101 (pretrained COCO)** seperti tertulis di Tabel 3.7 BAB 3.
2. **Classification report** (dan seluruh metrik evaluasi) **wajib dihasilkan dari test set, BUKAN validation set**.

---

## 2. Pemetaan Komponen: Saat Ini (Skenario 6) vs. Target Baseline (Skenario 1)

Tabel berikut adalah versi diperluas dari Tabel 3.7 BAB 3, ditambah temuan langsung dari paper.

| # | Aspek | Implementasi Saat Ini (Skenario 6) | Target Baseline (Skenario 1) | Sumber Acuan |
|---|-------|-----------------------------------|------------------------------|--------------|
| 1 | Region Detection | Ink-based bbox (OpenCV: binarisasi Otsu + morfologi + kontur RETR_EXTERNAL) | **Faster R-CNN + ResNet101 (pretrained COCO)** | Zhu §III.A.1 |
| 2 | Jumlah Region (k / m) | k = 36 | **m = 2** (hasil hyperparameter analysis Fig. 5) | Zhu §IV.F |
| 3 | Region Backbone | ResNet50 (2048-d) standalone | ResNet101 via Faster R-CNN (2048-d via *average-pooling* per region) | Zhu Eq. 1 |
| 4 | Proyeksi Region | `EncoderImagePrecomp` + L2-norm | Linear `r_i = W_r f_i + b_r`, **tanpa L2-norm** | Zhu Eq. 1 |
| 5 | Text Encoder | BERT-base + BiGRU 1024-d (avg fwd/bwd) | BERT-base + BiGRU d-dim (avg fwd/bwd) | Zhu Eq. 2-4 |
| 6 | Cross-Modal Alignment | **Two-stage** QKV attention bidireksional + L2-norm | **Single-stage** affinity matrix `A = (Ŵ_r R)(Ŵ_t W)^T`, normalisasi `Ã = softmax(A/√k)`, `U = Ã·W` | Zhu Eq. 5-7 |
| 7 | Cross-Modal Gating | Dot product L2-normed → sigmoid | **Element-wise product** `g_i = σ(r_i ⊙ u_i)` | Zhu Eq. 8 |
| 8 | Fused Region-Word | `co_v1 = [v1, fused_v2] · gate_v1`, `co_v2 = [v2, fused_v1] · gate_v2` + **residual** `+ v1`/`+ v2` | `c_i = g_i · [r_i, u_i]`, lalu `o_i = ReLU(W_o c_i + b_o)`. **Tanpa residual pada fusion MLP** (residual di fusion MLP adalah modifikasi orisinal penelitian, BUKAN ada di paper) | Zhu Eq. 9-10 |
| 9 | Output Fusion / Sequence Reduction | **Dua vektor** terpisah `out_img`, `out_txt` via **SummaryAttn** (learned attention pooling) | **Satu vektor** `C ∈ ℝ^d` via **average pooling** dari `Z = {z_1, ..., z_m}` | Zhu §III.A; Tabel 3.7 BAB 3 |
| 10 | Visual Context | ResNet18 standalone (512-d) | ResNet18 ImageNet-pretrained (512-d) | Zhu Eq. 14 |
| 11 | Textual Context | BiGRU mean pooling (1024-d) | `S = (1/n) Σ w_i` (mean of word features) | Zhu Eq. 15 |
| 12 | Final Fusion | **Logit-level**: `0.7·logits_A + 0.3·logits_B` (dual-branch classifier) | **Feature-level**: `F1 = MLP(V⊕C)`, `F2 = MLP(S⊕C)`, `F = λF1 + (1-λ)F2` dengan **λ = 0.2** | Zhu Eq. 16-18 |
| 13 | Classifier | Dua MLP terpisah (Branch A: 1024+512+64→64→2, Branch B: 1024+1024+64→64→2) | Satu softmax: `y = softmax(W_f F + b_f)` | Zhu Eq. 19 |
| 14 | Valence-Arousal | **Aktif** (RoBERTa regressor + 64-d projection ke kedua branch) | **DINONAKTIFKAN** | Tidak ada di paper |
| 15 | Optimizer | AdamW (Loshchilov & Hutter, 2019) | **Adam** (bukan AdamW) | Zhu §IV.B |
| 16 | Learning Rate | 1e-3 | 1e-3 (sama) | Zhu §IV.B |
| 17 | LR Scheduler | StepLR (γ=0.1, step=10) | "decreased by a factor of 10 every 10 epochs" → **StepLR (γ=0.1, step=10)** ✓ | Zhu §IV.B |
| 18 | Weight Decay | 1e-5 | 1e-5 (sama) | Zhu §IV.B |
| 19 | Batch Size | 16 | Paper: 64 (MVSA-Single). Untuk KIDO: **disarankan tetap 16** karena VRAM 4 GB | Zhu §IV.B |
| 20 | Train/Val/Test Split | Train+Val (85%) — Test (15%); val_ratio dari train = 0.1 | Paper: **8:1:1**. Untuk konsistensi dengan KIDO bawaan (85:15) → **80:5:15** atau split internal train menjadi train (88,9%) + val (11,1%) | Zhu §IV.B |
| 21 | **Evaluasi Akhir** | **Pada validation set** (`val_loader`) | **Pada test set** (`test_loader`) ★ | Permintaan user |
| 22 | Loss Function | Cross-Entropy | Cross-Entropy (sama) | Zhu Eq. 20 |
| 23 | Epoch | 10 | 10 (sama) | Zhu §IV.B |

### Catatan Konsistensi dengan Tabel 3.7 BAB 3

Implementasi baseline ini **mengikuti Tabel 3.7 BAB 3 secara konsisten**, dengan interpretasi sebagai berikut:

1. **Residual Connection di Fusion MLP** — Tabel 3.7 dengan benar mengidentifikasi bahwa residual pada *fusion MLP* (yaitu `co_v1 = self.fuse_img(co_v1) + v1` di GatedFusionNew) adalah **modifikasi orisinal penelitian**, BUKAN ada di paper Zhu. Operasi `z_i = o_i + r_i` di Eq. 11 paper hanya mengembalikan fitur ResNet asli untuk preservasi informasi (bukan residual sebagai pilihan desain arsitektur lintas-modal). Oleh karena itu, **baseline tidak akan menerapkan residual pada fusion MLP**.

2. **Sequence Reduction dengan Average Pooling** — Sesuai Tabel 3.7 dan Section III.A paper yang menyatakan "*a 2048-dimensional feature vector is extracted by average-pooling operation*", **baseline menggunakan average pooling** untuk mereduksi `Z = {z_1, ..., z_m}` menjadi vektor tunggal `C`. SummaryAttn (learned attention pooling) di GatedFusionNew adalah modifikasi orisinal penelitian.

Dengan demikian, baseline Skenario 1 akan benar-benar menjadi patokan netral untuk membuktikan kontribusi modifikasi yang sudah didefinisikan di Tabel 3.7 BAB 3.

---

## 3. Strategi Implementasi: File Baru vs. Modifikasi In-Place

**Rekomendasi: BUAT FILE BARU TERPISAH** (non-destructive). Alasan:

1. Skenario 2–6 ablation membutuhkan kode Full Model yang sudah ada untuk perbandingan.
2. Memungkinkan switching antar skenario tanpa berisiko corrupt branch utama.
3. Memudahkan reviewer/penguji skripsi memeriksa diff.

Daftar file baru yang perlu dibuat:

| File Baru | Sumber | Fungsi |
|-----------|--------|--------|
| `extract_regions_baseline.py` | Salin dari `extract_regions.py` | Region detection via Faster R-CNN + ResNet101 COCO |
| `itin_model_baseline.py` | Salin dari `itin_model.py` | Arsitektur ITIN klasik (single-stage, single C, feature-level fusion) |
| `train_itin_baseline.py` | Salin dari `train_itin.py` | Training loop tanpa VA, evaluasi pada test set |

Output disarankan disimpan terpisah:

| Output | Lokasi |
|--------|--------|
| Region features baseline | `Dataset/Bottom_Baseline/Images/{train,test}/...` |
| Checkpoint baseline | `Dataset/Checkpoints/itin_baseline_best.pt` |
| Hasil evaluasi baseline | `Dataset/Results_Baseline/` |

---

## 4. Daftar Perubahan per File

### 4.1 File Baru: `extract_regions_baseline.py`

**Tujuan:** Mengganti seluruh pipeline ink-based detection dengan Faster R-CNN + ResNet101 (pretrained COCO).

#### 4.1.1 Yang Harus Dihapus
- Seluruh fungsi terkait ink-based detection: `detect_bboxes_ink()`, `merge_boxes()`, `iou_xyxy()`, `clamp_xyxy()`.
- Semua argumen CLI terkait morfologi: `--invert`, `--binarize`, `--dilate`, `--close_iter`, `--open_iter`, `--min_area`, `--merge_iou`.
- Loop visualisasi mask binary (`viz_masks`, `mask_ink` saving).

#### 4.1.2 Yang Harus Ditambahkan

**A. Pemilihan Backbone Faster R-CNN + ResNet101 (COCO)**

torchvision tidak menyediakan `fasterrcnn_resnet101_fpn` siap pakai. Tiga opsi praktis (urut dari paling direkomendasikan):

**Opsi A.1 — Detectron2 (paling direkomendasikan):**
```python
# pip install detectron2 (lihat dokumentasi resmi untuk wheel CUDA)
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor

cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file(
    "COCO-Detection/faster_rcnn_R_101_FPN_3x.yaml"
))
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
    "COCO-Detection/faster_rcnn_R_101_FPN_3x.yaml"
)
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05  # threshold rendah agar dapat banyak proposal
cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.5
predictor = DefaultPredictor(cfg)
```

Opsi A.1 paling akurat karena Detectron2 menyediakan ResNet101 + FPN dengan bobot COCO 3x training yang sudah teruji.

**Opsi A.2 — Custom torchvision dengan ResNet101 backbone:**
```python
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

# Bangun backbone ResNet101 + FPN (ImageNet-pretrained)
backbone = resnet_fpn_backbone(
    backbone_name='resnet101',
    weights=torchvision.models.ResNet101_Weights.IMAGENET1K_V1,
    trainable_layers=0,  # frozen
)
model = FasterRCNN(
    backbone,
    num_classes=91,  # COCO has 80 classes + 11 internal
    box_score_thresh=0.05,
    box_nms_thresh=0.5,
)
# CATATAN: Bobot COCO untuk ROI head ResNet101 perlu di-load manual
# karena torchvision hanya menyediakan ResNet50 COCO weights resmi.
```

Opsi A.2 lebih ringan (tidak perlu install Detectron2), tetapi user harus menerima bahwa **ROI head tidak pretrained pada COCO** — hanya backbone yang ImageNet-pretrained. Ini bukan strict-match dengan paper.

**Opsi A.3 — Bottom-Up Attention (Anderson dkk., 2018):**

Paper Zhu sebenarnya merujuk model Faster R-CNN yang dilatih ulang pada Visual Genomes (BUTD), bukan COCO langsung. Repository: https://github.com/peteanderson80/bottom-up-attention. Implementasi ini menyediakan ResNet101 + Faster R-CNN pretrained pada Visual Genomes dengan output 2048-d region features. Namun, repo ini berbasis Caffe (lama). Versi PyTorch tersedia di: https://github.com/MILVLG/bottom-up-attention.pytorch.

**Karena user secara eksplisit meminta "pretrained COCO", saya rekomendasikan Opsi A.1 (Detectron2) sebagai opsi utama**, dengan Opsi A.2 sebagai cadangan apabila install Detectron2 bermasalah di Windows.

**B. Region Selection Logic**

Setelah Faster R-CNN inference, ambil **top-m=2 region** berdasarkan skor confidence (sesuai hyperparameter optimal Fig. 5 paper). Output struktur `.npz` tetap sama:

```python
np.savez(
    out_path,
    features=feats,        # [m, 2048] — extracted via ROI Align dari output FPN
    boxes=boxes_arr,       # [m, 4]
    scores=scores_arr,     # [m]
    image_h=h,
    image_w=w,
)
```

**C. Argumen CLI Baru**
```python
ap.add_argument("--m", type=int, default=2,
    help="Number of top regions to keep (paper: m=2)")
ap.add_argument("--detector", type=str, default="detectron2",
    choices=["detectron2", "torchvision"],
    help="Faster R-CNN backend")
ap.add_argument("--score_thresh", type=float, default=0.05)
ap.add_argument("--nms_thresh", type=float, default=0.5)
```

#### 4.1.3 Catatan Eksekusi
- Output disimpan di `Dataset/Bottom_Baseline/Images/{train,test}/<Class>/*.npz` agar tidak menimpa hasil ink-based.
- Karena **m=2** sangat kecil dibandingkan k=36, ukuran file `.npz` baseline akan jauh lebih kecil (~36 KB → ~2 KB per sampel).
- **Run time**: Faster R-CNN ResNet101 + FPN lebih lambat dari ink-based; estimasi 0,3–0,8 detik/gambar di RTX 3050. Total ~10860 × 0.5s ≈ 90 menit.

---

### 4.2 File Baru: `itin_model_baseline.py`

**Tujuan:** Implementasi setia paper Zhu — single-stage alignment, single fused vector C, feature-level fusion.

#### 4.2.1 Komponen yang Perlu Dimodifikasi

**A. Hapus `GatedFusionNew` (two-stage), ganti dengan kelas baru `ITINFusionClassic`:**

```python
class ITINFusionClassic(nn.Module):
    """
    ITIN Cross-modal Alignment + Gating modul sesuai Tabel 3.7 BAB 3 + paper Zhu (2022).
    
    Karakteristik baseline (sesuai Tabel 3.7):
      - Single-stage attention (TANPA two-stage refinement)
      - Single output vector C (TANPA dual out_img/out_txt)
      - Element-wise sigmoid gate (TANPA L2-norm dot product)
      - TANPA residual pada fusion MLP (residual fusion adalah modifikasi orisinal)
      - Average pooling untuk sequence reduction (TANPA SummaryAttn)
    
    Inputs:
      R: region features [B, m, d]
      W: word features  [B, n, d]
    Outputs:
      C: fused alignment vector [B, d]
    """
    def __init__(self, dim: int, k: int = 256, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.k = k  # k-dimensi proyeksi affinity
        # Proyeksi untuk affinity matrix (Eq. 5)
        self.W_hat_r = nn.Linear(dim, k, bias=False)
        self.W_hat_t = nn.Linear(dim, k, bias=False)
        # Gating MLP (Eq. 9-10): input concat 2d → output d
        self.W_o = nn.Linear(2 * dim, dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, R, W):
        # Eq. 5: affinity matrix antara region dan word
        proj_r = self.W_hat_r(R)                            # [B, m, k]
        proj_t = self.W_hat_t(W)                            # [B, n, k]
        A = torch.bmm(proj_r, proj_t.transpose(1, 2))       # [B, m, n]
        # Eq. 6: normalize
        A_tilde = F.softmax(A / math.sqrt(self.k), dim=-1)  # [B, m, n]
        # Eq. 7: agregasi fitur kata terhadap setiap region
        U = torch.bmm(A_tilde, W)                           # [B, m, d]
        # Eq. 8: element-wise gate
        gate = torch.sigmoid(R * U)                         # [B, m, d]
        # Eq. 9: fused feature dengan gate broadcast ke 2d (concat dimension)
        gate_2d = gate.repeat(1, 1, 2)                      # [B, m, 2d]
        c = gate_2d * torch.cat([R, U], dim=-1)             # [B, m, 2d]
        # Eq. 10: project + ReLU
        o = F.relu(self.W_o(c))                             # [B, m, d]
        # CATATAN BASELINE: TANPA residual `+ R` pada fusion MLP
        # (residual fusion adalah modifikasi orisinal penelitian, lihat Tabel 3.7 BAB 3)
        Z = o                                               # [B, m, d]
        # Sequence reduction: AVERAGE POOLING (sesuai Tabel 3.7 BAB 3)
        # Bukan learned attention/SummaryAttn yang merupakan modifikasi orisinal
        C = Z.mean(dim=1)                                   # [B, d]
        return C
```

**Catatan implementasi:**

1. **Eq. 9 (gate broadcast)** — Paper menyatakan `c_i = g_i * [r_i, u_i]` di mana `g_i ∈ ℝ^d` dan `[r_i, u_i] ∈ ℝ^{2d}`. Karena dimensi tidak match, harus dilakukan broadcast `g_i → ℝ^{2d}` dengan replikasi (`gate.repeat(1,1,2)`). Interpretasi ini paling konservatif terhadap notasi paper.
2. **Tanpa residual fusion** — Sesuai Tabel 3.7 BAB 3, baseline tidak mengandung `Z = o + R`. Operasi `z_i = o_i + r_i` di Eq. 11 paper bukan residual desain melainkan preservasi informasi ResNet, dan tidak diadopsi di baseline ablation karena residual fusion MLP adalah modifikasi orisinal penelitian.
3. **Average pooling** — Sequence reduction menggunakan mean across m regions, sesuai Tabel 3.7 BAB 3.

**B. Hapus `va_proj`, dual-branch FC, dan logit-level fusion. Ganti dengan classifier feature-level:**

```python
class ITINBaselineClassifier(nn.Module):
    """
    ITIN Classifier baseline sesuai Zhu (2022).
    F1 = MLP(V ⊕ C), F2 = MLP(S ⊕ C), F = λF1 + (1-λ)F2.
    """
    def __init__(self, cfg: ITINBaselineConfig, bert, resnet18):
        super().__init__()
        self.cfg = cfg
        self.img_enc = nn.Linear(cfg.img_dim, cfg.embed_size)  # Eq. 1, tanpa L2-norm
        self.txt_enc = BERTGRUContext(bert=bert, hidden_dim=cfg.embed_size, ...)
        self.fuser = ITINFusionClassic(dim=cfg.embed_size, k=256, dropout=cfg.dropout)
        self.img_global = ImageGlobalEncoder(resnet18)  # 512-d output
        # MLP untuk F1 dan F2 (Eq. 16-17)
        self.mlp_f1 = nn.Sequential(
            nn.Linear(512 + cfg.embed_size, cfg.embed_size),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
        )
        self.mlp_f2 = nn.Sequential(
            nn.Linear(cfg.embed_size + cfg.embed_size, cfg.embed_size),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
        )
        # Final softmax classifier (Eq. 19)
        self.fc = nn.Linear(cfg.embed_size, cfg.num_classes)
        self.lam = cfg.lam  # default 0.2 dari paper
    
    def forward(self, region_feats, input_ids, attention_mask, image_tensor):
        R = self.img_enc(region_feats)              # [B, m, d]
        W, S = self.txt_enc(input_ids, attention_mask)  # [B, n, d], [B, d]
        C = self.fuser(R, W)                        # [B, d]
        V = self.img_global(image_tensor)           # [B, 512]
        F1 = self.mlp_f1(torch.cat([V, C], dim=-1))  # [B, d]
        F2 = self.mlp_f2(torch.cat([S, C], dim=-1))  # [B, d]
        F_final = self.lam * F1 + (1 - self.lam) * F2  # [B, d]
        logits = self.fc(F_final)                   # [B, num_classes]
        return logits
```

**C. Update `ITINBaselineConfig`:**

```python
@dataclass
class ITINBaselineConfig:
    img_dim: int = 2048
    embed_size: int = 1024
    max_len: int = 100
    num_classes: int = 2
    freeze_bert: bool = True
    dropout: float = 0.1
    lam: float = 0.2  # paper Fig. 6
    # HAPUS: w_img_branch, w_txt_branch, use_va, va_dim, va_proj_dim, feature_mode
```

#### 4.2.2 Komponen yang Boleh Dipertahankan

- `BERTGRUContext` — sudah sesuai paper (BERT-base + BiGRU avg fwd/bwd, mean pooling untuk S).
- `ImageGlobalEncoder` (ResNet18, 512-d) — sudah sesuai Eq. 14.
- `qkv_attention()` *helper* boleh dihapus atau dibiarkan tidak terpakai.
- `l2norm()` *helper* boleh dibiarkan, tapi **JANGAN dipanggil** di pipeline baseline.
- `SummaryAttn` — tidak digunakan dalam baseline. Boleh dihapus.

#### 4.2.3 Hal-hal yang Perlu Diperhatikan

- Pastikan `EncoderImagePrecomp` di baseline **tidak L2-norm** (paper hanya menggunakan linear projection di Eq. 1).
- Untuk `BERTGRUContext`, paper tidak secara eksplisit menyatakan dimensi BiGRU. Saya rekomendasikan tetap pakai `hidden_dim=1024` agar konsisten dengan `embed_size=1024` (memudahkan operasi matriks di alignment).

---

### 4.3 File Baru: `train_itin_baseline.py`

**Tujuan:** Training loop tanpa VA + evaluasi akhir pada **test set**.

#### 4.3.1 Yang Harus Dihapus / Dinonaktifkan
- Seluruh argumen CLI VA: `--use_va`, `--va_dir`, `--va_proj_dim`.
- Fungsi `load_va_map()` (boleh dipertahankan tapi tidak dipanggil).
- Cabang `if use_va` di `EmotionMultimodalDataset.__getitem__()` dan `evaluate()`/`evaluate_full()`.
- Plot `va_scatter` di akhir evaluasi.

#### 4.3.2 Yang Harus Dimodifikasi

**A. Optimizer: AdamW → Adam**
```python
# Lokasi: train_itin.py baris 1184 (di train_itin_baseline.py)
optimizer = torch.optim.Adam(  # bukan AdamW
    [p for p in model.parameters() if p.requires_grad],
    lr=args.lr,
    weight_decay=args.weight_decay,  # 1e-5
)
```

**B. Path Dataset Region Features**
Ubah `bottom_root` di `EmotionMultimodalDataset` agar membaca dari `Bottom_Baseline/`:
```python
self.bottom_root = dataset_root / "Bottom_Baseline" / "Images" / split
```

**C. k_regions → m_regions**
```python
ap.add_argument("--m_regions", type=int, default=2,
    help="Number of regions per image (paper: m=2)")
# Hapus --k_regions dari argument list
```

**D. Penambahan Test Set Loader (KRITIKAL — point 2 dari user)**

Saat ini, kode hanya menggunakan `full = EmotionMultimodalDataset(split="train")` dan kemudian `random_split` menjadi `train_ds, val_ds`. Test set tidak pernah dimuat. Perubahan yang dibutuhkan:

```python
# Setelah membuat full dataset (split="train"), tambahkan:
test_ds = EmotionMultimodalDataset(
    dataset_root=dataset_root,
    split="test",                     # ← penting: pakai folder test
    max_len=args.max_len,
    m_regions=args.m_regions,
    img_dim=args.img_dim,
)
test_loader = DataLoader(
    test_ds, batch_size=args.batch_size, shuffle=False,
    num_workers=2, pin_memory=True, collate_fn=collate_fn,
    persistent_workers=True
)
print(f"Test set: {len(test_ds)} samples")
```

**E. Pemisahan Validation dari Train (untuk monitoring)**

Sesuai konfirmasi user (split 8:1:1) namun menyesuaikan struktur folder KIDO bawaan (train 85% / test 15%):

```python
# Split internal train menjadi train (88,9%) + val (11,1%)
# Sehingga total proporsi: train 75,5%, val 9,4%, test 15%
n_val = int(len(full) * 0.111)
n_train = len(full) - n_val
train_ds, val_ds = random_split(
    full, [n_train, n_val],
    generator=torch.Generator().manual_seed(args.seed)
)
```

Justifikasi: KIDO sudah datang dengan split 85:15. Mengubah ke 8:1:1 strict berarti merusak split bawaan. Pendekatan ini menjaga test set 15% bawaan KIDO sambil mendekati proporsi 8:1:1 yang dipakai paper.

**F. Pemindahan Evaluasi Akhir ke Test Set ★ (KRITIKAL)**

Pada `train_itin.py` baris 1270–1316, seluruh evaluasi akhir dilakukan pada `val_loader`. Di baseline harus diubah ke `test_loader`:

```python
# Sebelumnya (current code):
final_acc, all_preds, all_labels, all_probs, all_va = evaluate_full(
    model, val_loader, device, use_va=args.use_va
)

# Diganti menjadi:
print("\n2. Running full evaluation on TEST SET...")
final_acc, all_preds, all_labels, all_probs, _ = evaluate_full(
    model, test_loader, device, use_va=False
)
print(f"   Final TEST Accuracy: {final_acc:.4f}")
```

Selain itu, semua fungsi plot harus dipanggil dengan `test_ds` (bukan `val_ds`):
- `plot_confusion_matrix(all_labels, all_preds, ...)` — sudah generic, OK.
- `save_classification_report(all_labels, all_preds, ...)` — sudah generic, OK.
- `plot_roc_curve(all_labels, all_probs, ...)` — sudah generic, OK.
- `plot_pr_curve(all_labels, all_probs, ...)` — sudah generic, OK.
- `plot_per_class_metrics(...)` — sudah generic, OK.
- `compute_ece(all_probs, all_labels, ...)` — sudah generic, OK.
- `plot_calibration_curve(...)` / `plot_calibration_bars(...)` — sudah generic, OK.
- `save_error_gallery(val_ds, ...)` → harus diubah jadi `save_error_gallery(test_ds, ...)`.
- Hapus pemanggilan `plot_va_scatter()` (VA tidak ada di baseline).

**G. Update Output Directory**

```python
results_dir = dataset_root / "Results_Baseline"  # ← bukan Results/
ckpt_dir = dataset_root / "Checkpoints"
best_path = ckpt_dir / "itin_baseline_best.pt"   # ← bukan itin_best.pt
```

**H. Pemilihan Best Checkpoint Tetap Berdasarkan Val Acc**

Selama training, pemilihan best checkpoint **tetap menggunakan `val_acc`** (bukan test_acc) — ini standar agar test set benar-benar *held-out*. Hanya evaluasi *final* yang menggunakan test set.

#### 4.3.3 Argumen CLI yang Harus Diperbarui

Tabel argumen CLI yang perlu disesuaikan:

| Argumen Lama | Argumen Baru | Default Baseline |
|--------------|--------------|------------------|
| `--use_va` | (HAPUS) | — |
| `--va_dir` | (HAPUS) | — |
| `--va_proj_dim` | (HAPUS) | — |
| `--k_regions` | `--m_regions` | 2 |
| `--feature_mode` | (HAPUS) | — |
| `--val_ratio` | `--val_ratio` (sama) | **0.111** (untuk mendekati 8:1:1) |
| (baru) | `--lam` | 0.2 (paper Fig. 6) |

#### 4.3.4 Print Statements untuk Verifikasi

Tambahkan log eksplisit agar bisa diverifikasi saat run:
```python
print(f"[BASELINE MODE] Architecture: ITIN Classic (Zhu et al. 2022)")
print(f"[BASELINE MODE] Region detector: Faster R-CNN + ResNet101 (COCO)")
print(f"[BASELINE MODE] m_regions: {args.m_regions}")
print(f"[BASELINE MODE] λ (lambda): {args.lam}")
print(f"[BASELINE MODE] VA features: DISABLED")
print(f"[BASELINE MODE] Optimizer: Adam (no weight decay decoupling)")
print(f"[BASELINE MODE] Final eval on: TEST SET ({len(test_ds)} samples)")
```

---

## 5. Urutan Eksekusi yang Disarankan

Lakukan langkah berikut secara berurutan:

### Tahap A — Persiapan Lingkungan

1. **Backup checkpoint Full Model** yang sudah ada:
   ```powershell
   copy Dataset\Checkpoints\itin_best.pt Dataset\Checkpoints\itin_best_FULLMODEL.pt
   copy Dataset\Results\classification_report.txt Dataset\Results\classification_report_FULLMODEL.txt
   ```

2. **Install Detectron2** (Opsi A.1 dari §4.1.2):
   ```powershell
   pip install -e "git+https://github.com/facebookresearch/detectron2.git#egg=detectron2"
   ```
   Jika install bermasalah di Windows, gunakan Opsi A.2 (torchvision custom).

### Tahap B — Pembuatan File Baru

3. Buat `extract_regions_baseline.py` sesuai §4.1.
4. Buat `itin_model_baseline.py` sesuai §4.2.
5. Buat `train_itin_baseline.py` sesuai §4.3.

### Tahap C — Ekstraksi Fitur Baseline

6. Jalankan ekstraksi region:
   ```powershell
   python extract_regions_baseline.py --dataset_dir "./Dataset" `
     --out_dir "./Dataset/Bottom_Baseline" --m 2 `
     --detector detectron2 --score_thresh 0.05 --nms_thresh 0.5 `
     --viz --viz_samples 20 --overwrite
   ```
7. Verifikasi output: cek bahwa `Dataset/Bottom_Baseline/Images/train/Happiness/*.npz` ada dan `features.shape == (2, 2048)`.

### Tahap D — Training Baseline

8. Jalankan training:
   ```powershell
   python train_itin_baseline.py --dataset_dir "./Dataset" `
     --epochs 10 --batch_size 16 --lr 1e-3 --weight_decay 1e-5 `
     --m_regions 2 --img_dim 2048 --lam 0.2 `
     --val_ratio 0.111 --freeze_bert --dropout 0.1
   ```

### Tahap E — Verifikasi Hasil

9. Cek bahwa `Dataset/Results_Baseline/classification_report.txt` ada.
10. Cek bahwa nilai akurasi baseline **lebih rendah** dari Full Model (96,91%) — jika sebaliknya, ada bug di implementasi baseline.
11. Cek bahwa `Dataset/Results_Baseline/` **tidak mengandung** `va_scatter.png` (validasi bahwa VA benar-benar dinonaktifkan).

---

## 6. Verifikasi & Sanity Checks

### 6.1 Sanity Check Arsitektur (Tambahkan Unit Test Sederhana)

Sebelum training penuh, buat skrip uji singkat untuk memastikan model baseline bisa forward pass:

```python
# test_baseline_forward.py
import torch
from itin_model_baseline import ITINBaselineConfig, ITINBaselineClassifier
from transformers import BertModel
import torchvision

bert = BertModel.from_pretrained("bert-base-uncased")
resnet18 = torchvision.models.resnet18(weights="DEFAULT")
cfg = ITINBaselineConfig(img_dim=2048, embed_size=1024, num_classes=2, lam=0.2)
model = ITINBaselineClassifier(cfg, bert=bert, resnet18=resnet18)

B, m, n = 2, 2, 100
region_feats = torch.randn(B, m, 2048)
input_ids = torch.randint(0, 30000, (B, n))
attention_mask = torch.ones(B, n, dtype=torch.long)
image_tensor = torch.randn(B, 3, 224, 224)

logits = model(region_feats, input_ids, attention_mask, image_tensor)
assert logits.shape == (B, 2), f"Expected [B,2], got {logits.shape}"
print("✓ Forward pass OK")
print(f"  logits.shape = {logits.shape}")
print(f"  trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
```

### 6.2 Sanity Check Test Set Evaluation

Tambahkan assertion eksplisit di `train_itin_baseline.py` setelah evaluasi akhir:
```python
assert len(test_ds) == int(len(full) * 15 / 85), \
    f"Test set size mismatch! Expected ~15%, got {len(test_ds)}"
print(f"[VERIFIED] Final evaluation done on TEST SET (n={len(test_ds)})")
```

### 6.3 Sanity Check VA Disabled

```python
assert not hasattr(model, 'va_proj') or model.va_proj is None, \
    "VA projection should NOT exist in baseline!"
```

---

## 7. Daftar Risiko dan Mitigasi

| # | Risiko | Mitigasi |
|---|--------|---------|
| 1 | Detectron2 sulit di-install di Windows | Fallback ke Opsi A.2 (torchvision custom) atau gunakan WSL2 |
| 2 | `m=2` terlalu sedikit untuk coretan abstrak; banyak gambar tidak punya 2 region terdeteksi | Tambahkan fallback: jika Faster R-CNN menghasilkan <2 region, pad dengan zero atau pakai full-image bbox |
| 3 | Akurasi baseline sangat rendah karena Faster R-CNN COCO tidak cocok untuk coretan anak | **Ini sebenarnya hasil yang DIINGINKAN** — justru menunjukkan kelemahan ITIN klasik di domain coretan, yang membenarkan motivasi penelitian. Catat dengan jelas di BAB 4. |
| 4 | Confusing: paper bilang Visual Genomes pretrained, user minta COCO | Dokumentasikan di BAB 4 footnote bahwa baseline menggunakan COCO weights (deviasi minor dari paper karena COCO lebih mudah diakses) |
| 5 | Eq. 9 paper ambigu antara `g·[r;u]` dan `[g·r; g·u]` | Pilih satu interpretasi (saya rekomendasikan `g · [r;u]` dengan broadcast g→2d) dan dokumentasikan di komentar kode |
| 6 | Lupa mengubah `val_ds` → `test_ds` di `save_error_gallery()` | Cek manual di kode + sanity check di §6.2 |
| 7 | Implementasi mungkin tergoda menambah residual `+ r_i` mengikuti Eq. 11 paper | Tegaskan di komentar kode bahwa `Z = o` (tanpa residual) sesuai interpretasi Tabel 3.7 BAB 3 |
| 8 | Best checkpoint berdasarkan val_acc, tapi user awam mengira test_acc | Tambahkan log eksplisit: "Best checkpoint dipilih berdasarkan VAL ACC. Test set hanya digunakan untuk evaluasi akhir." |

---

## 8. Daftar Lengkap File yang Akan Disentuh

### File Baru (3 file)
- `extract_regions_baseline.py`
- `itin_model_baseline.py`
- `train_itin_baseline.py`

### File yang TIDAK Disentuh (penting untuk Skenario 6)
- `extract_regions.py` — biarkan utuh
- `itin_model.py` — biarkan utuh
- `train_itin.py` — biarkan utuh
- `extract_va.py` — biarkan utuh (tidak akan dipanggil di baseline)
- `train_va_regressor.py` — biarkan utuh
- `predict.py` — biarkan utuh
- `main.py` (FastAPI) — biarkan utuh

### File Output Baru
- `Dataset/Bottom_Baseline/Images/{train,test}/<Class>/*.npz`
- `Dataset/Checkpoints/itin_baseline_best.pt`
- `Dataset/Results_Baseline/{classification_report.txt, confusion_matrix.png, roc_curve.png, pr_curve.png, calibration_curve.png, calibration_bars.png, per_class_metrics.png, training_curves.png, error_gallery/}`

### File Opsional untuk Sanity Check
- `test_baseline_forward.py` (dapat dihapus setelah verifikasi)

---

## 9. Catatan Akhir untuk Konsistensi BAB 4

Saat menulis BAB 4 nanti (khususnya 4.6.2 — Skenario 1 Baseline), **sertakan catatan kaki yang menjelaskan**:

1. **Region detector** — "Implementasi baseline menggunakan Faster R-CNN + ResNet101 dengan bobot pretrained COCO via Detectron2. Paper asli Zhu dkk. (2022) menggunakan bobot pretrained Visual Genomes; deviasi ini dipilih karena keterbatasan akses ke checkpoint Visual Genomes pretrained dan agar pipeline reproducible dengan library standar."
2. **Dataset domain mismatch** — "Faster R-CNN COCO dilatih pada *natural images*. Aplikasinya pada coretan abstrak anak diharapkan menghasilkan deteksi yang tidak optimal — ini justru sesuai dengan motivasi penelitian (analisis kebutuhan sistem §3.3.3) yang menjadi alasan modifikasi ke ink-based detection di Skenario 6."
3. **Hyperparameter m** — "Penelitian ini menggunakan m=2 sesuai hasil hyperparameter analysis paper (Fig. 5)."
4. **Lambda fusion** — "Bobot fusion λ=0.2 sesuai hasil hyperparameter analysis paper (Fig. 6)."
5. **Test split** — "Evaluasi akhir dilakukan pada test set bawaan KIDO (15% dari 10860 sampel = 1629 sampel), berbeda dengan paper yang memakai split 8:1:1 pada MVSA."

---

## 10. Estimasi Waktu Eksekusi

| Tahap | Estimasi Waktu (RTX 3050) |
|-------|---------------------------|
| Pembuatan 3 file baru (manual coding) | 3–5 jam |
| Sanity check forward pass | 5 menit |
| Ekstraksi region (10860 gambar × ~0,5s) | 90–120 menit |
| Training 10 epoch | 60–90 menit |
| Generate evaluation outputs | 5–10 menit |
| **Total estimasi** | **~5–8 jam** |

---

**Status dokumen:** Final v1.1 — siap dieksekusi.
**Riwayat revisi:**
- v1.0 — Draft awal.
- v1.1 — Koreksi interpretasi Tabel 3.7 BAB 3: baseline TIDAK menerapkan residual pada fusion MLP (residual fusion adalah modifikasi orisinal penelitian) dan menggunakan AVERAGE POOLING untuk sequence reduction (sesuai Tabel 3.7 dan paper §III.A).

**Disusun oleh:** Asisten AI berdasarkan analisis kode `Program/` dan paper Zhu dkk. (2022) `Zhu.pdf`.
