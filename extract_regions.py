
"""
extract_regions.py
Precompute bottom-up-ish region features for each image and save as .npz.

This uses Faster R-CNN with ResNet-101-FPN backbone as a REGION PROPOSAL MODEL.
We then extract per-box ROI features from the model's ROI box_head output (1024-dim).
Those features are saved to .npz as:
  - features: [K, 1024] float16
  - boxes:    [K, 4] float32  (in original image coordinates)
  - scores:   [K] float32
  - image_h, image_w

Architecture:
- Backbone: ResNet-101 with Feature Pyramid Network (FPN)
- ROI features are projected through the FasterRCNN box_head, which outputs 1024-dim features.
- In your ITIN model config, set img_dim=1024 to match these features.

Local usage (with GPU/CUDA):
  1) Ensure CUDA-enabled PyTorch is installed
  2) python extract_regions.py --k 36
  
  Optional arguments:
    --dataset_dir: Path to dataset folder (default: ./Dataset)
    --out_dir: Path to output folder (default: ./Dataset/Bottom)
    --device: Device to use (default: cuda)
    --viz: Save visualization outputs (sample boxes + histograms)
    --viz_samples: Number of sample images to visualize (default: 20)
    --viz_out: Output directory for visualizations (default: ./Dataset/Bottom/Visuals)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models import ResNet101_Weights
from PIL import Image
from PIL import ImageDraw, ImageFont
from torchvision.transforms import functional as TF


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
        print(f"\ncuDNN benchmark mode: Enabled")
    else:
        print("\n[WARNING] CUDA is not available! Running on CPU will be slow.")
        print("Please ensure you have:")
        print("  1. NVIDIA GPU with CUDA support")
        print("  2. CUDA Toolkit installed")
        print("  3. PyTorch with CUDA support (pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118)")
    
    print("=" * 60)


def list_images(root: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]


@torch.no_grad()
def extract_for_one(model, img_path: Path, device: torch.device, k: int = 36, score_thresh: float = 0.2):
    # load image
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x = TF.to_tensor(img).to(device)

    # get detections (boxes in original image coords)
    det = model([x])[0]
    boxes = det["boxes"]          # [N,4] in original coords
    scores = det["scores"]        # [N]
    keep = scores >= score_thresh
    boxes = boxes[keep]
    scores = scores[keep]

    # pick top-k
    if boxes.numel() == 0:
        boxes = torch.zeros((0, 4), device=device)
        scores = torch.zeros((0,), device=device)

    if boxes.shape[0] > k:
        idx = torch.argsort(scores, descending=True)[:k]
        boxes = boxes[idx]
        scores = scores[idx]

    # --- ROI feature extraction ---
    # We must use the SAME resizing/normalization used by the detector's transform.
    images, _ = model.transform([x], None)  # images.tensors resized/normalized
    resized_h, resized_w = images.image_sizes[0]
    sx = resized_w / w
    sy = resized_h / h

    # scale boxes to resized coords for ROI pooling
    boxes_resized = boxes.clone()
    boxes_resized[:, 0] *= sx
    boxes_resized[:, 2] *= sx
    boxes_resized[:, 1] *= sy
    boxes_resized[:, 3] *= sy

    # backbone features
    feats = model.backbone(images.tensors)
    # ROI pooling expects list[Tensor] boxes per image in resized coords
    pooled = model.roi_heads.box_roi_pool(feats, [boxes_resized], images.image_sizes)  # [K, 256, 7, 7]
    roi_feats = model.roi_heads.box_head(pooled)  # [K, 1024]
    num_kept = roi_feats.shape[0]

    # pad if <k (to keep fixed size for faster training)
    if roi_feats.shape[0] < k:
        pad_n = k - roi_feats.shape[0]
        roi_feats = torch.cat([roi_feats, torch.zeros((pad_n, roi_feats.shape[1]), device=device)], dim=0)
        boxes = torch.cat([boxes, torch.zeros((pad_n, 4), device=device)], dim=0)
        scores = torch.cat([scores, torch.zeros((pad_n,), device=device)], dim=0)

    return (
        roi_feats.detach().cpu().numpy().astype(np.float16),
        boxes.detach().cpu().numpy().astype(np.float32),
        scores.detach().cpu().numpy().astype(np.float32),
        h, w,
        int(num_kept)
    )


def main():
    ap = argparse.ArgumentParser(description="Extract region features from images using Faster R-CNN (GPU accelerated)")
    ap.add_argument("--dataset_dir", type=str, default="./Dataset",
                    help='Path to dataset folder containing Images/train and Images/test (default: ./Dataset)')
    ap.add_argument("--out_dir", type=str, default="./Dataset/Bottom",
                    help='Path to output folder for extracted features (default: ./Dataset/Bottom)')
    ap.add_argument("--k", type=int, default=36,
                    help='Number of top regions to extract per image (default: 36)')
    ap.add_argument("--score_thresh", type=float, default=0.2,
                    help='Minimum detection score threshold (default: 0.2)')
    ap.add_argument("--device", type=str, default="cuda",
                    help='Device to use: cuda or cpu (default: cuda)')
    ap.add_argument("--viz", action="store_true", default=False,
                    help="Save visualization outputs (sample boxes + histograms)")
    ap.add_argument("--viz_samples", type=int, default=20,
                    help="Number of sample images to visualize (default: 20)")
    ap.add_argument("--viz_out", type=str, default="./Dataset/Bottom/Visuals",
                    help="Output directory for visualizations (default: ./Dataset/Bottom/Visuals)")
    args = ap.parse_args()

    # Print GPU information
    print_gpu_info()
    
    # Setup paths (local paths, no Google Drive)
    ds_root = Path(args.dataset_dir).resolve()
    out_root = Path(args.out_dir).resolve()
    
    print(f"\nDataset directory: {ds_root}")
    print(f"Output directory: {out_root}")

    # Expect structure:
    # Dataset/Images/train/<Class>/*.jpg
    # Dataset/Images/test/<Class>/*.jpg
    img_train = ds_root / "Images" / "train"
    img_test  = ds_root / "Images" / "test"

    # Setup device with GPU preference
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\n[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
        # Clear GPU cache before starting
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
        print(f"\n[INFO] Using CPU (this will be slower)")
    
    print("\nLoading Faster R-CNN with ResNet-101 backbone...")
    
    # Build ResNet-101 FPN backbone with pretrained weights
    backbone = resnet_fpn_backbone(
        backbone_name='resnet101',
        weights=ResNet101_Weights.IMAGENET1K_V2,
        trainable_layers=3  # Freeze early layers for efficiency
    )
    
    # Create Faster R-CNN with ResNet-101 backbone
    # num_classes=91 for COCO pretrained compatibility
    model = FasterRCNN(
        backbone,
        num_classes=91,  # COCO classes
    )
    
    print("[INFO] Backbone: ResNet-101 with FPN")
    print("[INFO] Feature dimension: 1024")
    model.to(device).eval()
    print("Model loaded successfully!")

    # Visualization containers
    scores_all: List[float] = []
    counts_all: List[int] = []
    viz_saved = 0
    if args.viz:
        viz_root = Path(args.viz_out).resolve()
        viz_root.mkdir(parents=True, exist_ok=True)

    for split_root, split_name in [(img_train, "train"), (img_test, "test")]:
        if not split_root.exists():
            print(f"[WARN] Missing folder: {split_root}")
            continue

        images = list_images(split_root)
        print(f"\nFound {len(images)} images in {split_root}")

        for i, img_path in enumerate(images, 1):
            # mirror folder structure under out_root:
            rel = img_path.relative_to(ds_root)  # Images/train/Class/file.jpg
            out_path = out_root / rel
            out_path = out_path.with_suffix(".npz")  # Bottom/Images/train/Class/file.npz
            out_path.parent.mkdir(parents=True, exist_ok=True)

            if out_path.exists():
                continue

            try:
                feats, boxes, scores, h, w, num_kept = extract_for_one(
                    model=model,
                    img_path=img_path,
                    device=device,
                    k=args.k,
                    score_thresh=args.score_thresh
                )
                np.savez(
                    out_path,
                    features=feats,
                    boxes=boxes,
                    scores=scores,
                    image_h=np.int32(h),
                    image_w=np.int32(w),
                )
                if args.viz:
                    counts_all.append(num_kept)
                    if num_kept > 0:
                        scores_all.extend(scores[:num_kept].tolist())
                    if viz_saved < args.viz_samples:
                        # Save visualization with boxes
                        try:
                            img = Image.open(img_path).convert("RGB")
                            draw = ImageDraw.Draw(img)
                            font = ImageFont.load_default()
                            for b, s in zip(boxes[:num_kept], scores[:num_kept]):
                                x1, y1, x2, y2 = [int(v) for v in b.tolist()]
                                draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
                                draw.text((x1 + 2, y1 + 2), f"{s:.2f}", fill="red", font=font)
                            viz_path = viz_root / f"{split_name}_{img_path.stem}_boxes.png"
                            img.save(viz_path)
                            viz_saved += 1
                        except Exception as e:
                            print(f"[WARN] Failed to save viz for {img_path.name}: {e}")
                if i % 50 == 0:
                    print(f"[{split_name}] processed {i}/{len(images)}")
                    # Print GPU memory usage if using CUDA
                    if device.type == "cuda":
                        allocated = torch.cuda.memory_allocated() / 1024**3
                        reserved = torch.cuda.memory_reserved() / 1024**3
                        print(f"  GPU memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
            except Exception as e:
                print(f"[ERROR] {img_path}: {e}")
                # Clear GPU cache on error to prevent memory issues
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # Save visualizations
    if args.viz:
        try:
            import matplotlib.pyplot as plt

            if scores_all:
                plt.figure(figsize=(6, 4))
                plt.hist(scores_all, bins=30, color="steelblue", alpha=0.8)
                plt.xlabel("Detection Score")
                plt.ylabel("Count")
                plt.title("Region Score Distribution")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(viz_root / "region_scores_hist.png", dpi=150)
                plt.close()

            if counts_all:
                plt.figure(figsize=(6, 4))
                plt.hist(counts_all, bins=30, color="seagreen", alpha=0.8)
                plt.xlabel("Regions per Image")
                plt.ylabel("Count")
                plt.title("Region Count Distribution")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(viz_root / "region_counts_hist.png", dpi=150)
                plt.close()

            with open(viz_root / "region_stats.json", "w", encoding="utf-8") as f:
                stats = {
                    "num_images": len(counts_all),
                    "avg_regions": float(np.mean(counts_all)) if counts_all else 0.0,
                    "score_mean": float(np.mean(scores_all)) if scores_all else 0.0,
                    "score_std": float(np.std(scores_all)) if scores_all else 0.0,
                }
                import json
                json.dump(stats, f, indent=2)
        except Exception as e:
            print(f"[WARN] Failed to save region visualizations: {e}")

    print("\n" + "=" * 60)
    print("Done! Region features saved under:", out_root)
    print("=" * 60)


if __name__ == "__main__":
    main()
