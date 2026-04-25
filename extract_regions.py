"""
extract_regions.py
Extract region features using ink-based bounding boxes.

Pipeline:
1) Detect ink blobs -> bounding boxes.
2) Crop each box and extract ResNet features per region.
3) Save .npz with features, boxes, scores, image_h, image_w.

Notes:
- --k controls number of regions kept per image (pad with zeros if fewer).
- Backbone: resnet18 (512-d) or resnet50 (2048-d).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple
import random
import json

import numpy as np
import torch
import torchvision
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont

import cv2


def print_gpu_info():
    """Print GPU information for debugging and verification."""
    print("=" * 60)
    print("GPU/CUDA Information")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")

        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\nGPU {i}: {props.name}")
            print(f"  - Compute capability: {props.major}.{props.minor}")
            print(f"  - Total memory: {props.total_memory / 1024**3:.2f} GB")
            print(f"  - Multi-processor count: {props.multi_processor_count}")

        # Enable cudnn benchmark for faster convolutions
        torch.backends.cudnn.benchmark = True
        print("\ncuDNN benchmark mode: Enabled")
    else:
        print("\n[WARNING] CUDA is not available! Running on CPU will be slow.")
        print("Please ensure you have:")
        print("  1. NVIDIA GPU with CUDA support")
        print("  2. CUDA Toolkit installed")
        print("  3. PyTorch with CUDA support (pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118)")

    print("=" * 60)


def list_images(root: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]


def clamp_xyxy(box: List[int], w: int, h: int) -> List[int]:
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    return [x1, y1, x2, y2]


def iou_xyxy(a: List[int], b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return inter / union


def merge_boxes(boxes: List[List[int]], iou_thr: float = 0.15) -> List[List[int]]:
    """
    Greedy merge boxes that overlap slightly.
    Useful to combine close ink blobs that belong to one 'object'.
    """
    if len(boxes) <= 1:
        return boxes

    boxes = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        new_boxes = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            a = boxes[i]
            bx1, by1, bx2, by2 = a
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                b = boxes[j]
                if iou_xyxy(a, b) >= iou_thr:
                    bx1 = min(bx1, b[0])
                    by1 = min(by1, b[1])
                    bx2 = max(bx2, b[2])
                    by2 = max(by2, b[3])
                    used[j] = True
                    merged = True
            new_boxes.append([bx1, by1, bx2, by2])
        boxes = new_boxes
    return boxes


def detect_bboxes_ink(
    img_bgr,
    invert: str = "auto",
    binarize: str = "otsu",
    dilate: int = 7,
    close_iter: int = 2,
    open_iter: int = 0,
    min_area: int = 300,
    max_boxes: int = 50,
    merge_iou: float = 0.15,
):
    """
    Detect bounding boxes by ink segmentation + connected components/contours.
    Returns:
      boxes_xyxy: (N, 4) list
      scores: (N,) list (pseudo-confidence)
      mask: binary mask used
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Decide invert: doodles usually black ink on white paper
    if invert == "auto":
        inv = gray.mean() > 127
    else:
        inv = (invert.lower() == "yes")

    # Binarize
    if binarize == "adaptive":
        mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 5
        )
    else:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # We want ink = 1 (white) on black background for morphology/contours
    if inv:
        mask_ink = 255 - mask
    else:
        mask_ink = mask.copy()

    # Remove tiny specks / connect strokes (morphology)
    if dilate > 0:
        k = max(1, int(dilate))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        for _ in range(max(0, int(close_iter))):
            mask_ink = cv2.morphologyEx(mask_ink, cv2.MORPH_CLOSE, kernel)
        for _ in range(max(0, int(open_iter))):
            mask_ink = cv2.morphologyEx(mask_ink, cv2.MORPH_OPEN, kernel)

    # Find contours
    cnts, _ = cv2.findContours(mask_ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    scores = []
    total_area = float(w * h)

    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if area < min_area:
            continue

        roi = mask_ink[y:y + bh, x:x + bw]
        ink_ratio = (roi > 0).mean()
        rel_area = area / total_area
        score = float(0.7 * ink_ratio + 0.3 * min(1.0, rel_area * 5.0))

        boxes.append([x, y, x + bw, y + bh])
        scores.append(score)

    # Merge slightly overlapping boxes (optional)
    if merge_iou and len(boxes) > 1:
        boxes = merge_boxes(boxes, iou_thr=float(merge_iou))

        new_scores = []
        for x1, y1, x2, y2 in boxes:
            x1, y1, x2, y2 = clamp_xyxy([x1, y1, x2, y2], w, h)
            roi = mask_ink[y1:y2, x1:x2]
            if roi.size == 0:
                new_scores.append(0.0)
                continue
            ink_ratio = (roi > 0).mean()
            area = max(1, (x2 - x1) * (y2 - y1))
            rel_area = area / total_area
            new_scores.append(float(0.7 * ink_ratio + 0.3 * min(1.0, rel_area * 5.0)))
        scores = new_scores

    # Sort by score desc, keep top max_boxes
    if len(boxes) > 0:
        order = np.argsort(-np.array(scores))
        order = order[:max_boxes]
        boxes = [boxes[i] for i in order]
        scores = [scores[i] for i in order]

    boxes = [clamp_xyxy(b, w, h) for b in boxes]

    return boxes, scores, mask_ink


def load_region_backbone(backbone_name: str, device: torch.device):
    print(f"\n[INFO] Loading Region Backbone: {backbone_name}...")
    if backbone_name == "resnet18":
        base = torchvision.models.resnet18(weights="DEFAULT")
        dim = 512
    else:
        base = torchvision.models.resnet50(weights="DEFAULT")
        dim = 2048
    model = torch.nn.Sequential(*list(base.children())[:-1]).to(device).eval()
    tf_img = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    print(f"[INFO] Region backbone loaded! Feature dim: {dim}")
    return model, tf_img, dim


def draw_boxes_pil(img: Image.Image, boxes: List[List[int]], scores=None, show_score: bool = True) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = b
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        if show_score and scores is not None and i < len(scores):
            s = float(scores[i])
            text = f"{s:.2f}"
            bbox = draw.textbbox((0, 0), text, font=font)
            pad = 2
            tx = x1
            ty = max(0, y1 - (bbox[3] - bbox[1]) - pad * 2)
            draw.rectangle([tx, ty, tx + (bbox[2] - bbox[0]) + pad * 2,
                            ty + (bbox[3] - bbox[1]) + pad * 2], fill=(255, 255, 255))
            draw.text((tx + pad, ty + pad), text, fill=(0, 0, 0), font=font)
    return out


@torch.no_grad()
def extract_region_features(
    img_pil: Image.Image,
    boxes: List[List[int]],
    scores: List[float],
    model,
    tf_img,
    device: torch.device,
    k: int,
):
    w, h = img_pil.size
    valid_boxes: List[List[int]] = []
    valid_scores: List[float] = []
    crops = []

    for b, s in zip(boxes, scores):
        b = clamp_xyxy(b, w, h)
        if b[2] <= b[0] or b[3] <= b[1]:
            continue
        crop = img_pil.crop((b[0], b[1], b[2], b[3]))
        crops.append(tf_img(crop))
        valid_boxes.append(b)
        valid_scores.append(float(s))

    if len(crops) == 0:
        # Fallback to full image if no boxes
        valid_boxes = [[0, 0, w, h]]
        valid_scores = [1.0]
        crops = [tf_img(img_pil)]

    batch = torch.stack(crops).to(device)
    feats = model(batch).flatten(1)
    feat_np = feats.detach().cpu().numpy().astype(np.float16)
    feat_norms = np.linalg.norm(feat_np.astype(np.float32), axis=1).tolist()

    num_kept = len(valid_boxes)

    # Pad/crop to k
    if k is not None:
        if num_kept < k:
            pad = np.zeros((k - num_kept, feat_np.shape[1]), dtype=np.float16)
            feat_np = np.concatenate([feat_np, pad], axis=0)
            valid_boxes.extend([[0, 0, 0, 0]] * (k - num_kept))
            valid_scores.extend([0.0] * (k - num_kept))
        elif num_kept > k:
            feat_np = feat_np[:k]
            valid_boxes = valid_boxes[:k]
            valid_scores = valid_scores[:k]
            feat_norms = feat_norms[:k]
            num_kept = k

    boxes_arr = np.array(valid_boxes, dtype=np.float32)
    scores_arr = np.array(valid_scores, dtype=np.float32)
    return feat_np, boxes_arr, scores_arr, num_kept, feat_norms


def main():
    ap = argparse.ArgumentParser(description="Extract ink-based region features (bbox + ResNet)")
    ap.add_argument("--dataset_dir", type=str, default="./Dataset",
                    help='Path to dataset folder containing Images/train and Images/test (default: ./Dataset)')
    ap.add_argument("--out_dir", type=str, default="./Dataset/Bottom",
                    help='Path to output folder for extracted features (default: ./Dataset/Bottom)')
    ap.add_argument("--k", type=int, default=36,
                    help='Number of regions to keep per image (default: 36)')
    ap.add_argument("--device", type=str, default="cuda",
                    help='Device to use: cuda or cpu (default: cuda)')
    ap.add_argument("--backbone", "--region_backbone", "--global_backbone", dest="backbone", type=str,
                    default="resnet50", choices=["resnet18", "resnet50"],
                    help="Backbone for region features (default: resnet50). Alias: --global_backbone")

    # Detection params (ink-based)
    ap.add_argument("--invert", type=str, default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--binarize", type=str, default="otsu", choices=["otsu", "adaptive"])
    ap.add_argument("--dilate", type=int, default=7, help="Kernel size morphology (>=1).")
    ap.add_argument("--close_iter", type=int, default=2)
    ap.add_argument("--open_iter", type=int, default=0)
    ap.add_argument("--min_area", type=int, default=300)
    ap.add_argument("--merge_iou", type=float, default=0.15,
                    help="Merge boxes if IoU >= threshold (0 disables).")

    # Visualization
    ap.add_argument("--viz", action="store_true", default=False,
                    help="Save visualization outputs (sample boxes + histograms)")
    ap.add_argument("--viz_samples", type=int, default=20,
                    help="Number of sample images to visualize (default: 20)")
    ap.add_argument("--viz_out", type=str, default="./Dataset/Bottom/Visuals",
                    help="Output directory for visualizations (default: ./Dataset/Bottom/Visuals)")
    ap.add_argument("--viz_masks", action="store_true", default=False,
                    help="Also save ink masks for visual inspection")

    # Control
    ap.add_argument("--max_images", type=int, default=None,
                    help="Max total images to process across train+test (default: all)")
    ap.add_argument("--shuffle", action="store_true", default=False,
                    help="Shuffle image list before limiting (default: False)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed for shuffling (default: 42)")
    ap.add_argument("--overwrite", action="store_true", default=False,
                    help="Overwrite existing .npz files (default: False)")
    args = ap.parse_args()

    # Print GPU information
    print_gpu_info()

    # Setup paths
    ds_root = Path(args.dataset_dir).resolve()
    out_root = Path(args.out_dir).resolve()

    print(f"\nDataset directory: {ds_root}")
    print(f"Output directory: {out_root}")

    # Expect structure:
    # Dataset/Images/train/<Class>/*.jpg
    # Dataset/Images/test/<Class>/*.jpg
    img_train = ds_root / "Images" / "train"
    img_test = ds_root / "Images" / "test"

    # Setup device with GPU preference
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\n[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
        print("\n[INFO] Using CPU (this will be slower)")

    # Load backbone
    region_model, region_tf, img_dim = load_region_backbone(args.backbone, device)
    print(f"[INFO] Region feature dimension: {img_dim}")

    # Visualization containers
    counts_all: List[int] = []
    scores_all: List[float] = []
    area_ratios: List[float] = []
    feature_norms: List[float] = []
    viz_saved = 0
    if args.viz:
        viz_root = Path(args.viz_out).resolve()
        viz_root.mkdir(parents=True, exist_ok=True)
        if args.viz_masks:
            (viz_root / "masks").mkdir(parents=True, exist_ok=True)

    remaining = args.max_images
    processed = 0

    for split_root, split_name in [(img_train, "train"), (img_test, "test")]:
        if not split_root.exists():
            print(f"[WARN] Missing folder: {split_root}")
            continue

        images = list_images(split_root)
        if args.shuffle:
            random.Random(args.seed).shuffle(images)
        if remaining is not None:
            if remaining <= 0:
                break
            images = images[:remaining]
            remaining -= len(images)
        print(f"\nFound {len(images)} images in {split_root}")

        for i, img_path in enumerate(images, 1):
            rel = img_path.relative_to(ds_root)  # Images/train/Class/file.jpg
            out_path = (out_root / rel).with_suffix(".npz")
            out_path.parent.mkdir(parents=True, exist_ok=True)

            if out_path.exists() and not args.overwrite:
                continue

            try:
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    print(f"[WARN] Failed to read: {img_path}")
                    continue

                h, w = img_bgr.shape[:2]

                boxes, scores, mask = detect_bboxes_ink(
                    img_bgr,
                    invert=args.invert,
                    binarize=args.binarize,
                    dilate=args.dilate,
                    close_iter=args.close_iter,
                    open_iter=args.open_iter,
                    min_area=args.min_area,
                    max_boxes=max(1, int(args.k)),
                    merge_iou=args.merge_iou,
                )

                if len(boxes) == 0:
                    boxes = [[0, 0, w, h]]
                    scores = [1.0]

                # Sort by score desc (safety)
                if len(scores) > 0:
                    order = np.argsort(-np.array(scores))
                    boxes = [boxes[i] for i in order]
                    scores = [scores[i] for i in order]

                # Keep top-k
                if args.k is not None and len(boxes) > args.k:
                    boxes = boxes[:args.k]
                    scores = scores[:args.k]

                # Convert to PIL for crops/vis
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)

                feats, boxes_arr, scores_arr, num_kept, feat_norms = extract_region_features(
                    img_pil=img_pil,
                    boxes=boxes,
                    scores=scores,
                    model=region_model,
                    tf_img=region_tf,
                    device=device,
                    k=args.k,
                )

                np.savez(
                    out_path,
                    features=feats,
                    boxes=boxes_arr,
                    scores=scores_arr,
                    image_h=np.int32(h),
                    image_w=np.int32(w),
                )

                # Stats
                counts_all.append(num_kept)
                scores_all.extend(scores[:num_kept])
                for b in boxes[:num_kept]:
                    b = clamp_xyxy(b, w, h)
                    area = (b[2] - b[0]) * (b[3] - b[1])
                    area_ratios.append(area / float(w * h))
                feature_norms.extend(feat_norms)
                processed += 1

                # Visualization
                if args.viz and viz_saved < args.viz_samples:
                    try:
                        vis = draw_boxes_pil(img_pil, boxes[:num_kept], scores[:num_kept], show_score=True)
                        viz_path = viz_root / f"{split_name}_{img_path.stem}_boxes.png"
                        vis.save(viz_path)
                        viz_saved += 1

                        if args.viz_masks and mask is not None:
                            mask_path = viz_root / "masks" / f"{split_name}_{img_path.stem}_mask.png"
                            Image.fromarray(mask).save(mask_path)
                    except Exception as e:
                        print(f"[WARN] Failed to save viz for {img_path.name}: {e}")

                if i % 50 == 0:
                    print(f"[{split_name}] processed {i}/{len(images)}")
                    if device.type == "cuda":
                        allocated = torch.cuda.memory_allocated() / 1024**3
                        reserved = torch.cuda.memory_reserved() / 1024**3
                        print(f"  GPU memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")

            except Exception as e:
                print(f"[ERROR] {img_path}: {e}")
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # Save visualizations
    if args.viz:
        try:
            import matplotlib.pyplot as plt

            if counts_all:
                plt.figure(figsize=(6, 4))
                plt.hist(counts_all, bins=range(1, max(counts_all) + 2), color="green", alpha=0.8)
                plt.xlabel("Regions per Image")
                plt.ylabel("Count")
                plt.title("Region Count Distribution")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(viz_root / "region_counts_hist.png", dpi=150)
                plt.close()

                # MD: region counts
                try:
                    from collections import Counter as _Counter
                    _count_freq = _Counter(counts_all)
                    _rows_rc = "\n".join(
                        f"| {k} | {_count_freq[k]} |"
                        for k in sorted(_count_freq.keys())
                    )
                    (viz_root / "region_counts_hist.md").write_text(f"""# Region Counts Distribution — Data Numerik

| Jumlah Region per Gambar | Frekuensi (Jumlah Gambar) |
|--------------------------|--------------------------|
{_rows_rc}

## Ringkasan
- Total gambar diproses: {len(counts_all)}
- Rata-rata region per gambar: {float(np.mean(counts_all)):.4f}
- Median: {float(np.median(counts_all)):.1f}
- Min: {min(counts_all)}, Max: {max(counts_all)}
""", encoding="utf-8")
                    print(f"  → Tabel MD disimpan: {viz_root / 'region_counts_hist.md'}")
                except Exception as _e:
                    print(f"[WARN] Gagal menyimpan region_counts_hist.md: {_e}")

            if scores_all:
                plt.figure(figsize=(6, 4))
                plt.hist(scores_all, bins=30, color="orange", alpha=0.8)
                plt.xlabel("Score")
                plt.ylabel("Count")
                plt.title("Region Score Distribution")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(viz_root / "region_scores_hist.png", dpi=150)
                plt.close()

                # MD: region scores
                try:
                    _hist_sc, _edges_sc = np.histogram(scores_all, bins=30)
                    _rows_sc = "\n".join(
                        f"| {_edges_sc[i]:.4f}–{_edges_sc[i+1]:.4f} | {_hist_sc[i]} |"
                        for i in range(30)
                    )
                    (viz_root / "region_scores_hist.md").write_text(f"""# Region Score Distribution — Data Numerik

| Rentang Skor | Frekuensi |
|-------------|----------|
{_rows_sc}

## Ringkasan
- Total region: {len(scores_all)}
- Mean: {float(np.mean(scores_all)):.4f}
- Std: {float(np.std(scores_all)):.4f}
- Min: {float(np.min(scores_all)):.4f}
- Max: {float(np.max(scores_all)):.4f}
""", encoding="utf-8")
                    print(f"  → Tabel MD disimpan: {viz_root / 'region_scores_hist.md'}")
                except Exception as _e:
                    print(f"[WARN] Gagal menyimpan region_scores_hist.md: {_e}")

            if area_ratios:
                plt.figure(figsize=(6, 4))
                plt.hist(area_ratios, bins=30, color="blue", alpha=0.8)
                plt.xlabel("Area Ratio (box / image)")
                plt.ylabel("Count")
                plt.title("Region Area Ratio Distribution")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(viz_root / "region_area_ratios_hist.png", dpi=150)
                plt.close()

                # MD: area ratios
                try:
                    _hist_ar, _edges_ar = np.histogram(area_ratios, bins=30)
                    _rows_ar = "\n".join(
                        f"| {_edges_ar[i]:.4f}–{_edges_ar[i+1]:.4f} | {_hist_ar[i]} |"
                        for i in range(30)
                    )
                    (viz_root / "region_area_ratios_hist.md").write_text(f"""# Region Area Ratio Distribution — Data Numerik

| Rentang Area Ratio (box/image) | Frekuensi |
|-------------------------------|----------|
{_rows_ar}

## Ringkasan
- Total region: {len(area_ratios)}
- Mean: {float(np.mean(area_ratios)):.4f}
- Std: {float(np.std(area_ratios)):.4f}
- Min: {float(np.min(area_ratios)):.6f}
- Max: {float(np.max(area_ratios)):.6f}

> Area ratio mendekati 0 = region kecil (goresan pendek). Mendekati 1 = region hampir seluas gambar.
""", encoding="utf-8")
                    print(f"  → Tabel MD disimpan: {viz_root / 'region_area_ratios_hist.md'}")
                except Exception as _e:
                    print(f"[WARN] Gagal menyimpan region_area_ratios_hist.md: {_e}")

            if feature_norms:
                plt.figure(figsize=(6, 4))
                plt.hist(feature_norms, bins=30, color="purple", alpha=0.8)
                plt.xlabel("Feature Norm")
                plt.ylabel("Count")
                plt.title("Region Feature Norm Distribution")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(viz_root / "region_feature_norms_hist.png", dpi=150)
                plt.close()

                # MD: feature norms
                try:
                    _hist_fn, _edges_fn = np.histogram(feature_norms, bins=30)
                    _rows_fn = "\n".join(
                        f"| {_edges_fn[i]:.4f}–{_edges_fn[i+1]:.4f} | {_hist_fn[i]} |"
                        for i in range(30)
                    )
                    (viz_root / "region_feature_norms_hist.md").write_text(f"""# Region Feature Norm Distribution — Data Numerik

| Rentang L2 Norm Fitur | Frekuensi |
|----------------------|----------|
{_rows_fn}

## Ringkasan
- Total region: {len(feature_norms)}
- Mean: {float(np.mean(feature_norms)):.4f}
- Std: {float(np.std(feature_norms)):.4f}
- Min: {float(np.min(feature_norms)):.4f}
- Max: {float(np.max(feature_norms)):.4f}

> Feature norm yang konsisten (std/mean kecil) menandakan fitur ResNet50 stabil di semua region.
""", encoding="utf-8")
                    print(f"  → Tabel MD disimpan: {viz_root / 'region_feature_norms_hist.md'}")
                except Exception as _e:
                    print(f"[WARN] Gagal menyimpan region_feature_norms_hist.md: {_e}")

            stats = {
                "mode": "ink_bbox",
                "num_images": processed,
                "avg_regions": float(np.mean(counts_all)) if counts_all else 0.0,
                "score_mean": float(np.mean(scores_all)) if scores_all else 0.0,
                "score_std": float(np.std(scores_all)) if scores_all else 0.0,
                "area_ratio_mean": float(np.mean(area_ratios)) if area_ratios else 0.0,
                "area_ratio_std": float(np.std(area_ratios)) if area_ratios else 0.0,
                "feature_norm_mean": float(np.mean(feature_norms)) if feature_norms else 0.0,
                "feature_norm_std": float(np.std(feature_norms)) if feature_norms else 0.0,
                "params": {
                    "invert": args.invert,
                    "binarize": args.binarize,
                    "dilate": args.dilate,
                    "close_iter": args.close_iter,
                    "open_iter": args.open_iter,
                    "min_area": args.min_area,
                    "merge_iou": args.merge_iou,
                    "k": args.k,
                    "backbone": args.backbone,
                },
            }

            with open(viz_root / "region_stats.json", "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2)
        except Exception as e:
            print(f"[WARN] Failed to save region visualizations: {e}")

    print("\n" + "=" * 60)
    print("Done! Region features saved under:", out_root)
    print("=" * 60)


if __name__ == "__main__":
    main()
