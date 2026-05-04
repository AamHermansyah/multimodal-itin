"""
extract_regions_baseline.py
Skenario 1 Baseline — Ekstraksi region features menggunakan Faster R-CNN + ResNet101.

Perbedaan dari extract_regions.py (Full Model / Skenario 6):
  - Detection: Faster R-CNN + ResNet101 FPN (torchvision), bukan ink-based OpenCV
  - Feature extractor: ResNet101 (2048-d), bukan ResNet50
  - Jumlah region: m=2 (bukan k=36), sesuai hyperparameter optimal paper Zhu Fig. 5
  - Output: Dataset/Bottom_Baseline/Images/{train,test}/<Class>/*.npz

Referensi: Zhu et al. (2022) — Multimodal Sentiment Analysis With ITIN, §III.A.1, §IV.F
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from PIL import Image, ImageDraw, ImageFont


# -------------------------
# GPU Info
# -------------------------

def print_gpu_info():
    print("=" * 60)
    print("GPU/CUDA Information")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\nGPU {i}: {props.name}")
            print(f"  - Total memory: {props.total_memory / 1024**3:.2f} GB")
        torch.backends.cudnn.benchmark = True
        print("\ncuDNN benchmark mode: Enabled")
    else:
        print("\n[WARNING] CUDA tidak tersedia. Proses akan lambat di CPU.")
    print("=" * 60)


# -------------------------
# File utilities
# -------------------------

def list_images(root: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]


def clamp_xyxy(box: List[float], w: int, h: int) -> List[int]:
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    return [x1, y1, x2, y2]


# -------------------------
# Model Loading
# -------------------------

def load_detector(device: torch.device,
                  score_thresh: float = 0.05,
                  nms_thresh: float = 0.5,
                  detections_per_img: int = 50):
    """
    Faster R-CNN + ResNet101 FPN (Opsi A.2 dari Plan).
    Backbone: ResNet101 ImageNet-pretrained.
    RPN + RoI head: default init (no COCO weights karena torchvision hanya
    menyediakan COCO weights untuk ResNet50 FPN).
    Lihat Plan §4.1.2 Opsi A.2 untuk justifikasi.
    """
    print("\n[BASELINE] Loading Faster R-CNN + ResNet101 FPN detector...")
    backbone = resnet_fpn_backbone(
        backbone_name="resnet101",
        weights=torchvision.models.ResNet101_Weights.IMAGENET1K_V1,
        trainable_layers=0,  # frozen
    )
    detector = FasterRCNN(
        backbone,
        num_classes=91,          # COCO: 80 kelas + background
        box_score_thresh=score_thresh,
        box_nms_thresh=nms_thresh,
        box_detections_per_img=detections_per_img,
    )
    detector.to(device).eval()
    print("[BASELINE] Detector loaded. Backbone: ResNet101 (ImageNet). RoI head: default init.")
    print("[BASELINE] Note: COCO pretrained weights tidak tersedia untuk ResNet101 di torchvision.")
    print("[BASELINE] Gunakan Detectron2 untuk reproduksi penuh sesuai paper (lihat Plan §4.1.2).")
    return detector


def load_feature_extractor(device: torch.device) -> Tuple[nn.Module, transforms.Compose, int]:
    """
    ResNet101 (ImageNet pretrained) untuk ekstraksi 2048-d feature per crop region.
    Layer terakhir (FC) dihapus; output: [B, 2048, 1, 1] → flatten → [B, 2048].
    """
    print("\n[BASELINE] Loading ResNet101 feature extractor...")
    base = torchvision.models.resnet101(
        weights=torchvision.models.ResNet101_Weights.IMAGENET1K_V1
    )
    model = nn.Sequential(*list(base.children())[:-1])  # remove FC layer
    model.to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    print("[BASELINE] Feature extractor: ResNet101 ImageNet, dim=2048")
    return model, tf, 2048


# -------------------------
# Detection
# -------------------------

_DETECTOR_TF = transforms.Compose([
    transforms.ToTensor(),
])

@torch.no_grad()
def detect_bboxes_fasterrcnn(
    img_pil: Image.Image,
    detector: nn.Module,
    device: torch.device,
    score_thresh: float = 0.05,
    m: int = 2,
) -> Tuple[List[List[int]], List[float]]:
    """
    Jalankan Faster R-CNN + ResNet101 dan ambil top-m region berdasarkan confidence.

    Fallback: jika tidak ada deteksi yang lolos score_thresh, gunakan full-image bbox
    atau pad dengan zero box agar selalu mengembalikan tepat m kotak.

    Returns:
      boxes: list of [x1, y1, x2, y2] (m boxes, mungkin termasuk padding [0,0,0,0])
      scores: list of float (m scores)
    """
    w, h = img_pil.size
    img_t = _DETECTOR_TF(img_pil).to(device)

    outputs = detector([img_t])
    pred = outputs[0]

    boxes_t = pred["boxes"].cpu()      # [N, 4]
    scores_t = pred["scores"].cpu()    # [N]

    # Filter berdasarkan score_thresh
    keep = scores_t >= score_thresh
    boxes_t = boxes_t[keep]
    scores_t = scores_t[keep]

    if len(boxes_t) == 0:
        # Fallback: gunakan full-image bbox
        boxes_out = [[0, 0, w, h]]
        scores_out = [1.0]
    else:
        # Urutkan berdasarkan confidence menurun
        order = torch.argsort(scores_t, descending=True)
        boxes_t = boxes_t[order]
        scores_t = scores_t[order]

        boxes_out = [clamp_xyxy(b.tolist(), w, h) for b in boxes_t]
        scores_out = scores_t.tolist()

    # Ambil top-m
    boxes_out = boxes_out[:m]
    scores_out = scores_out[:m]

    # Pad hingga tepat m jika kurang
    while len(boxes_out) < m:
        boxes_out.append([0, 0, 0, 0])  # zero-pad
        scores_out.append(0.0)

    return boxes_out, scores_out


# -------------------------
# Feature extraction
# -------------------------

@torch.no_grad()
def extract_region_features_baseline(
    img_pil: Image.Image,
    boxes: List[List[int]],
    scores: List[float],
    feat_model: nn.Module,
    tf: transforms.Compose,
    device: torch.device,
    m: int,
    feat_dim: int = 2048,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
    """
    Crop setiap box dari gambar dan ekstrak 2048-d feature via ResNet101.
    Box dengan koordinat [0,0,0,0] (padding) akan menghasilkan zero feature.

    Returns:
      feats:      [m, feat_dim] float16
      boxes_arr:  [m, 4]       float32
      scores_arr: [m]          float32
      feat_norms: list of float (untuk statistik)
    """
    w, h = img_pil.size
    crops = []
    valid_mask = []

    for b in boxes:
        x1, y1, x2, y2 = b
        if x2 <= x1 or y2 <= y1:
            # Zero-pad box
            crops.append(torch.zeros(3, 224, 224))
            valid_mask.append(False)
        else:
            crop = img_pil.crop((x1, y1, x2, y2))
            crops.append(tf(crop))
            valid_mask.append(True)

    batch = torch.stack(crops).to(device)
    out = feat_model(batch).flatten(1)  # [m, 2048]
    feat_np = out.detach().cpu().numpy().astype(np.float16)

    # Zero out features for padded boxes
    for i, valid in enumerate(valid_mask):
        if not valid:
            feat_np[i] = 0.0

    feat_norms = [
        float(np.linalg.norm(feat_np[i].astype(np.float32)))
        for i in range(m)
    ]

    boxes_arr = np.array(boxes, dtype=np.float32)
    scores_arr = np.array(scores, dtype=np.float32)

    return feat_np, boxes_arr, scores_arr, feat_norms


# -------------------------
# Visualization
# -------------------------

def draw_boxes_pil(img: Image.Image, boxes: List[List[int]],
                   scores: Optional[List[float]] = None) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = b
        if x2 <= x1 or y2 <= y1:
            continue
        draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 0), width=2)
        if scores is not None and i < len(scores):
            text = f"{scores[i]:.2f}"
            bbox = draw.textbbox((0, 0), text, font=font)
            pad = 2
            ty = max(0, y1 - (bbox[3] - bbox[1]) - pad * 2)
            draw.rectangle([x1, ty, x1 + (bbox[2] - bbox[0]) + pad * 2,
                            ty + (bbox[3] - bbox[1]) + pad * 2],
                           fill=(255, 255, 255))
            draw.text((x1 + pad, ty + pad), text, fill=(0, 0, 0), font=font)
    return out


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser(
        description="[BASELINE Skenario 1] Ekstraksi region features via Faster R-CNN + ResNet101 (m=2)"
    )
    ap.add_argument("--dataset_dir", type=str, default="./Dataset",
                    help="Path ke folder dataset (default: ./Dataset)")
    ap.add_argument("--out_dir", type=str, default="./Dataset/Bottom_Baseline",
                    help="Path output (default: ./Dataset/Bottom_Baseline)")
    ap.add_argument("--m", type=int, default=2,
                    help="Jumlah top region yang disimpan per gambar (paper: m=2)")
    ap.add_argument("--score_thresh", type=float, default=0.05,
                    help="Threshold confidence Faster R-CNN (default: 0.05)")
    ap.add_argument("--nms_thresh", type=float, default=0.5,
                    help="IoU threshold NMS Faster R-CNN (default: 0.5)")
    ap.add_argument("--device", type=str, default="cuda",
                    help="Device: cuda atau cpu (default: cuda)")
    ap.add_argument("--viz", action="store_true", default=False,
                    help="Simpan visualisasi bounding box (default: False)")
    ap.add_argument("--viz_samples", type=int, default=20,
                    help="Jumlah sampel yang divisualisasi (default: 20)")
    ap.add_argument("--viz_out", type=str, default="./Dataset/Bottom_Baseline/Visuals",
                    help="Output visualisasi (default: ./Dataset/Bottom_Baseline/Visuals)")
    ap.add_argument("--max_images", type=int, default=None,
                    help="Batas total gambar yang diproses (default: semua)")
    ap.add_argument("--shuffle", action="store_true", default=False,
                    help="Acak urutan gambar sebelum dibatasi (default: False)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed untuk shuffle (default: 42)")
    ap.add_argument("--overwrite", action="store_true", default=False,
                    help="Timpa file .npz yang sudah ada (default: False)")
    args = ap.parse_args()

    print("=" * 60)
    print("[BASELINE MODE] Skenario 1 — extract_regions_baseline.py")
    print("[BASELINE MODE] Detector  : Faster R-CNN + ResNet101 FPN (torchvision)")
    print(f"[BASELINE MODE] m_regions  : {args.m}")
    print(f"[BASELINE MODE] score_thresh: {args.score_thresh}")
    print(f"[BASELINE MODE] nms_thresh  : {args.nms_thresh}")
    print(f"[BASELINE MODE] Output dir  : {args.out_dir}")
    print("=" * 60)

    print_gpu_info()

    ds_root = Path(args.dataset_dir).resolve()
    out_root = Path(args.out_dir).resolve()
    img_train = ds_root / "Images" / "train"
    img_test = ds_root / "Images" / "test"

    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\n[INFO] Menggunakan GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
        print("\n[INFO] Menggunakan CPU (lebih lambat)")

    detector = load_detector(device, args.score_thresh, args.nms_thresh,
                             detections_per_img=max(args.m * 5, 20))
    feat_model, feat_tf, feat_dim = load_feature_extractor(device)

    print(f"\n[INFO] Feature dim: {feat_dim}")
    print(f"[INFO] Dataset root: {ds_root}")
    print(f"[INFO] Output root : {out_root}")

    if args.viz:
        viz_root = Path(args.viz_out).resolve()
        viz_root.mkdir(parents=True, exist_ok=True)
    viz_saved = 0

    counts_all: List[int] = []
    scores_all: List[float] = []
    feat_norms_all: List[float] = []
    processed = 0
    remaining = args.max_images

    for split_root, split_name in [(img_train, "train"), (img_test, "test")]:
        if not split_root.exists():
            print(f"[WARN] Folder tidak ditemukan: {split_root}")
            continue

        images = list_images(split_root)
        if args.shuffle:
            random.Random(args.seed).shuffle(images)
        if remaining is not None:
            if remaining <= 0:
                break
            images = images[:remaining]
            remaining -= len(images)

        print(f"\n[{split_name.upper()}] {len(images)} gambar ditemukan di {split_root}")

        for i, img_path in enumerate(images, 1):
            rel = img_path.relative_to(ds_root)
            out_path = (out_root / rel).with_suffix(".npz")
            out_path.parent.mkdir(parents=True, exist_ok=True)

            if out_path.exists() and not args.overwrite:
                continue

            try:
                img_pil = Image.open(img_path).convert("RGB")
                w, h = img_pil.size

                boxes, scores = detect_bboxes_fasterrcnn(
                    img_pil, detector, device,
                    score_thresh=args.score_thresh, m=args.m
                )

                feats, boxes_arr, scores_arr, fn = extract_region_features_baseline(
                    img_pil, boxes, scores, feat_model, feat_tf, device,
                    m=args.m, feat_dim=feat_dim
                )

                np.savez(
                    out_path,
                    features=feats,        # [m, 2048] float16
                    boxes=boxes_arr,       # [m, 4]    float32
                    scores=scores_arr,     # [m]       float32
                    image_h=np.int32(h),
                    image_w=np.int32(w),
                )

                n_valid = sum(1 for s in scores if s > 0.0)
                counts_all.append(n_valid)
                scores_all.extend([s for s in scores if s > 0.0])
                feat_norms_all.extend(fn)
                processed += 1

                if args.viz and viz_saved < args.viz_samples:
                    try:
                        valid_boxes = [b for b, s in zip(boxes, scores) if s > 0.0]
                        valid_scores = [s for s in scores if s > 0.0]
                        vis = draw_boxes_pil(img_pil, valid_boxes, valid_scores)
                        vis_path = Path(args.viz_out) / f"{split_name}_{img_path.stem}_boxes.png"
                        vis.save(vis_path)
                        viz_saved += 1
                    except Exception as e:
                        print(f"[WARN] Gagal simpan visualisasi {img_path.name}: {e}")

                if i % 100 == 0:
                    print(f"  [{split_name}] {i}/{len(images)} diproses")
                    if device.type == "cuda":
                        alloc = torch.cuda.memory_allocated() / 1024**3
                        resv = torch.cuda.memory_reserved() / 1024**3
                        print(f"  GPU: {alloc:.2f} GB allocated, {resv:.2f} GB reserved")

            except Exception as e:
                print(f"[ERROR] {img_path}: {e}")
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # -------------------------
    # Simpan statistik
    # -------------------------
    if args.viz and counts_all:
        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(6, 4))
            unique, cnts = np.unique(counts_all, return_counts=True)
            plt.bar(unique, cnts, color="green", alpha=0.8)
            plt.xlabel("Regions per Image (valid detections)")
            plt.ylabel("Count")
            plt.title("Region Count Distribution (Baseline, m=2)")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(Path(args.viz_out) / "region_counts_hist.png", dpi=150)
            plt.close()

            if scores_all:
                plt.figure(figsize=(6, 4))
                plt.hist(scores_all, bins=20, color="orange", alpha=0.8)
                plt.xlabel("Score")
                plt.ylabel("Count")
                plt.title("Region Score Distribution (Baseline)")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(Path(args.viz_out) / "region_scores_hist.png", dpi=150)
                plt.close()

            stats = {
                "mode": "faster_rcnn_resnet101",
                "skenario": "Skenario 1 Baseline",
                "num_images": processed,
                "m_regions": args.m,
                "score_thresh": args.score_thresh,
                "nms_thresh": args.nms_thresh,
                "avg_valid_regions": float(np.mean(counts_all)) if counts_all else 0.0,
                "score_mean": float(np.mean(scores_all)) if scores_all else 0.0,
                "score_std": float(np.std(scores_all)) if scores_all else 0.0,
                "feat_norm_mean": float(np.mean(feat_norms_all)) if feat_norms_all else 0.0,
                "feat_norm_std": float(np.std(feat_norms_all)) if feat_norms_all else 0.0,
            }
            with open(Path(args.viz_out) / "region_stats_baseline.json", "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2)
            print(f"\n  → Statistik disimpan: {Path(args.viz_out) / 'region_stats_baseline.json'}")

        except Exception as e:
            print(f"[WARN] Gagal simpan statistik/visualisasi: {e}")

    print("\n" + "=" * 60)
    print(f"[BASELINE] Selesai! {processed} gambar diproses.")
    print(f"[BASELINE] Output: {out_root}")
    print(f"[BASELINE] Format: features.shape = [{args.m}, {feat_dim}] per gambar")
    print("=" * 60)


if __name__ == "__main__":
    main()
