
"""
extract_regions.py
Precompute global visual features for each image and save as .npz.

This uses a global ResNet backbone (resnet18/resnet50) and saves pooled features as:
  - features: [K, D] float16   (K usually 1 for global)
  - boxes:    [K, 4] float32   (zeros)
  - scores:   [K] float32      (ones)
  - image_h, image_w

Architecture:
- Global backbone: ResNet-18 or ResNet-50
- Feature dim: 512 (resnet18) or 2048 (resnet50)
- In your ITIN model config, set img_dim accordingly (512 or 2048).

Local usage (with GPU/CUDA):
  1) Ensure CUDA-enabled PyTorch is installed
  2) python extract_regions.py --k 36
  
  Optional arguments:
    --dataset_dir: Path to dataset folder (default: ./Dataset)
    --out_dir: Path to output folder (default: ./Dataset/Bottom)
    --device: Device to use (default: cuda)
    --global_backbone: Backbone for global features (resnet18/resnet50)
    --viz: Save visualization outputs (sample images + histograms)
    --viz_samples: Number of sample images to visualize (default: 20)
    --viz_out: Output directory for visualizations (default: ./Dataset/Bottom/Visuals)
    --max_images: Max total images to process (default: all)
    --shuffle: Shuffle image list before limiting (default: False)
    --overwrite: Overwrite existing .npz files (default: False)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List
import random

import numpy as np
import torch
import torchvision
from PIL import Image
from PIL import ImageDraw, ImageFont
from torchvision import transforms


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
def extract_global_for_one(model, tf_img, img_path: Path, device: torch.device, k: int = 1):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x = tf_img(img).unsqueeze(0).to(device)  # [1,3,224,224]
    feat = model(x).flatten(1)  # [1, D]
    feat_np = feat.detach().cpu().numpy().astype(np.float16)
    if k > 1:
        feat_np = np.repeat(feat_np, k, axis=0)
    boxes = np.zeros((k, 4), dtype=np.float32)
    scores = np.ones((k,), dtype=np.float32)
    feat_norm = float(np.linalg.norm(feat_np[0])) if feat_np.size else 0.0
    return feat_np, boxes, scores, h, w, 1, feat_norm


@torch.no_grad()
def extract_global_for_one(model, tf_img, img_path: Path, device: torch.device, k: int = 1):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x = tf_img(img).unsqueeze(0).to(device)  # [1,3,224,224]
    feat = model(x).flatten(1)  # [1, D]
    feat_np = feat.detach().cpu().numpy().astype(np.float16)
    if k > 1:
        feat_np = np.repeat(feat_np, k, axis=0)
    boxes = np.zeros((k, 4), dtype=np.float32)
    scores = np.ones((k,), dtype=np.float32)
    feat_norm = float(np.linalg.norm(feat_np[0])) if feat_np.size else 0.0
    return feat_np, boxes, scores, h, w, 1, feat_norm


def main():
    ap = argparse.ArgumentParser(description="Extract global visual features from images (GPU accelerated)")
    ap.add_argument("--dataset_dir", type=str, default="./Dataset",
                    help='Path to dataset folder containing Images/train and Images/test (default: ./Dataset)')
    ap.add_argument("--out_dir", type=str, default="./Dataset/Bottom",
                    help='Path to output folder for extracted features (default: ./Dataset/Bottom)')
    ap.add_argument("--k", type=int, default=36,
                    help='Number of top regions to extract per image (default: 36)')
    ap.add_argument("--device", type=str, default="cuda",
                    help='Device to use: cuda or cpu (default: cuda)')
    ap.add_argument("--global_backbone", type=str, default="resnet50",
                    choices=["resnet18", "resnet50"],
                    help="Backbone for global features (default: resnet50)")
    ap.add_argument("--viz", action="store_true", default=False,
                    help="Save visualization outputs (sample boxes + histograms)")
    ap.add_argument("--viz_samples", type=int, default=20,
                    help="Number of sample images to visualize (default: 20)")
    ap.add_argument("--viz_out", type=str, default="./Dataset/Bottom/Visuals",
                    help="Output directory for visualizations (default: ./Dataset/Bottom/Visuals)")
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
    
    print(f"\nLoading Global Backbone: {args.global_backbone}...")
    if args.global_backbone == "resnet18":
        base = torchvision.models.resnet18(weights="DEFAULT")
        global_dim = 512
    else:
        base = torchvision.models.resnet50(weights="DEFAULT")
        global_dim = 2048
    # Remove classification head -> global pooled features
    global_model = torch.nn.Sequential(*list(base.children())[:-1]).to(device).eval()
    global_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    print(f"[INFO] Global feature dimension: {global_dim}")
    if args.k != 1:
        print(f"[WARN] Global mode detected. Consider setting --k 1 (current: {args.k}).")

    # Visualization containers
    counts_all: List[int] = []
    feature_norms: List[float] = []
    viz_saved = 0
    if args.viz:
        viz_root = Path(args.viz_out).resolve()
        viz_root.mkdir(parents=True, exist_ok=True)

    remaining = args.max_images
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
            # mirror folder structure under out_root:
            rel = img_path.relative_to(ds_root)  # Images/train/Class/file.jpg
            out_path = out_root / rel
            out_path = out_path.with_suffix(".npz")  # Bottom/Images/train/Class/file.npz
            out_path.parent.mkdir(parents=True, exist_ok=True)

            if out_path.exists() and not args.overwrite:
                continue

            try:
                feats, boxes, scores, h, w, num_kept, feat_norm = extract_global_for_one(
                    model=global_model,
                    tf_img=global_tf,
                    img_path=img_path,
                    device=device,
                    k=args.k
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
                    if feat_norm is not None:
                        feature_norms.append(feat_norm)
                    if viz_saved < args.viz_samples:
                        # Save visualization with info text
                        try:
                            img = Image.open(img_path).convert("RGB")
                            draw = ImageDraw.Draw(img)
                            font = ImageFont.load_default()
                            text = f"Global feat (norm={feat_norm:.2f})" if feat_norm is not None else "Global feat"
                            bbox = draw.textbbox((0, 0), text, font=font)
                            pad = 4
                            draw.rectangle([0, 0, bbox[2] + pad * 2, bbox[3] + pad * 2], fill=(255, 255, 255))
                            draw.text((pad, pad), text, fill=(0, 0, 0), font=font)
                            viz_path = viz_root / f"{split_name}_{img_path.stem}_global.png"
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
            import json

            if feature_norms:
                plt.figure(figsize=(6, 4))
                plt.hist(feature_norms, bins=30, color="purple", alpha=0.8)
                plt.xlabel("Feature Norm")
                plt.ylabel("Count")
                plt.title("Global Feature Norm Distribution")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(viz_root / "global_feature_norms_hist.png", dpi=150)
                plt.close()

            stats = {
                "mode": "global",
                "num_images": len(counts_all),
                "avg_regions": float(np.mean(counts_all)) if counts_all else 1.0,
                "feature_norm_mean": float(np.mean(feature_norms)) if feature_norms else 0.0,
                "feature_norm_std": float(np.std(feature_norms)) if feature_norms else 0.0,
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
