"""
predict.py
Prediction script for ITIN emotion classifier.

Features:
- Predict single or multiple samples
- Auto-generate .npz features from images if not present
- Supports batch prediction

Folder structure for prediction inputs:
    Dataset/Predict/
    ├── Images/      <- Put your images here (1.png, 2.jpg, etc.)
    ├── Texts/       <- Put your text files here (1.txt, 2.txt, etc.) 
    └── Bottom/      <- .npz files auto-generated here (1.npz, 2.npz, etc.)

Usage:
    # Predict all samples in Dataset/Predict/
    python predict.py
    
    # Predict specific file(s)
    python predict.py --files "1.png" "2.jpg"
    
    # Use custom checkpoint
    python predict.py --checkpoint "./Dataset/Checkpoints/itin_best.pt"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json

import numpy as np
import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models import ResNet101_Weights
from torchvision import transforms
from PIL import Image
from torchvision.transforms import functional as TF
from transformers import BertTokenizer, BertModel
import matplotlib.pyplot as plt

from itin_model import ITINConfig, ITINEmotionClassifier


def print_header():
    """Print prediction script header."""
    print("=" * 60)
    print("ITIN Emotion Classifier - Prediction")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 60)


def setup_predict_folders(base_dir: Path):
    """Create folder structure for prediction inputs."""
    predict_dir = base_dir / "Predict"
    
    # Create folders
    (predict_dir / "Images").mkdir(parents=True, exist_ok=True)
    (predict_dir / "Texts").mkdir(parents=True, exist_ok=True)
    (predict_dir / "Bottom").mkdir(parents=True, exist_ok=True)
    
    print(f"\n[INFO] Prediction folders created at: {predict_dir}")
    print("  - Images/  <- Put your images here (1.png, 2.jpg, etc.)")
    print("  - Texts/   <- Put your text files here (1.txt, 2.txt, etc.)")
    print("  - Bottom/  <- .npz features auto-generated here")
    
    return predict_dir


def extract_single_image_features(img_path: Path, model, device, k: int = 36, score_thresh: float = 0.2):
    """
    Extract region features from a single image using Faster R-CNN ResNet-101.
    Returns: features [K, 1024], boxes [K, 4], scores [K], h, w
    """
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x = TF.to_tensor(img).to(device)
    
    model.eval()
    with torch.no_grad():
        # Get detections (boxes in original image coords)
        det = model([x])[0]
        boxes = det["boxes"]          # [N, 4] in original coords
        scores = det["scores"]        # [N]
        
        # Filter by score
        keep = scores >= score_thresh
        boxes = boxes[keep]
        scores = scores[keep]
        
        # Handle empty detections
        if boxes.numel() == 0:
            boxes = torch.zeros((0, 4), device=device)
            scores = torch.zeros((0,), device=device)
        
        # Keep top-k
        if boxes.shape[0] > k:
            idx = torch.argsort(scores, descending=True)[:k]
            boxes = boxes[idx]
            scores = scores[idx]
        
        # --- ROI feature extraction ---
        # Use the same resizing/normalization as the detector's transform
        images, _ = model.transform([x], None)
        resized_h, resized_w = images.image_sizes[0]
        sx = resized_w / w
        sy = resized_h / h
        
        # Scale boxes to resized coords for ROI pooling
        boxes_resized = boxes.clone()
        boxes_resized[:, 0] *= sx
        boxes_resized[:, 2] *= sx
        boxes_resized[:, 1] *= sy
        boxes_resized[:, 3] *= sy
        
        # Backbone features
        feats = model.backbone(images.tensors)
        
        # ROI pooling
        pooled = model.roi_heads.box_roi_pool(feats, [boxes_resized], images.image_sizes)
        roi_feats = model.roi_heads.box_head(pooled)  # [K, 1024]
        
        # Pad if < k
        if roi_feats.shape[0] < k:
            pad_n = k - roi_feats.shape[0]
            roi_feats = torch.cat([roi_feats, torch.zeros((pad_n, roi_feats.shape[1]), device=device)], dim=0)
            boxes = torch.cat([boxes, torch.zeros((pad_n, 4), device=device)], dim=0)
            scores = torch.cat([scores, torch.zeros((pad_n,), device=device)], dim=0)
        
        return (
            roi_feats.detach().cpu().numpy().astype(np.float16),
            boxes.detach().cpu().numpy().astype(np.float32),
            scores.detach().cpu().numpy().astype(np.float32),
            h, w
        )


def load_fasterrcnn_resnet101(device):
    """Load Faster R-CNN with ResNet-101 backbone for feature extraction."""
    print("\n[INFO] Loading Faster R-CNN ResNet-101 for feature extraction...")
    
    backbone = resnet_fpn_backbone(
        backbone_name='resnet101',
        weights=ResNet101_Weights.IMAGENET1K_V2,
        trainable_layers=3
    )
    
    model = FasterRCNN(backbone, num_classes=91)
    model.to(device).eval()
    
    print("[INFO] Faster R-CNN loaded!")
    return model


def generate_npz_if_needed(img_path: Path, npz_dir: Path, frcnn_model, device, k: int = 36):
    """Generate .npz features for an image if not already present."""
    stem = img_path.stem
    npz_path = npz_dir / f"{stem}.npz"
    
    if npz_path.exists():
        print(f"  [✓] Features already exist: {npz_path.name}")
        return npz_path
    
    print(f"  [→] Extracting features for: {img_path.name}...")
    
    features, boxes, scores, h, w = extract_single_image_features(
        img_path, frcnn_model, device, k=k
    )
    
    np.savez_compressed(
        npz_path,
        features=features,
        boxes=boxes,
        scores=scores,
        image_h=h,
        image_w=w
    )
    
    print(f"  [✓] Saved: {npz_path.name}")
    return npz_path


def load_text_from_file(txt_path: Path) -> str:
    """Load text content from a .txt file."""
    if txt_path.exists():
        with open(txt_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    return ""


@torch.no_grad()
def predict_sample(model, region_feats, input_ids, attn_mask, img_tensor, device, class_names):
    """
    Predict emotion for a single sample.
    Returns: pred_class, confidence, all_probs, alignment_weights (or None)
    """
    model.eval()
    
    region_feats = region_feats.unsqueeze(0).to(device)
    input_ids = input_ids.unsqueeze(0).to(device)
    attn_mask = attn_mask.unsqueeze(0).to(device)
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    # Check if model supports global alignment and get weights
    alignment_weights = None
    if hasattr(model.cfg, 'use_global_alignment') and model.cfg.use_global_alignment:
        output = model(region_feats, input_ids, attn_mask, img_tensor, return_alignment_weights=True)
        if isinstance(output, tuple):
            logits, alignment_weights = output
            alignment_weights = alignment_weights[0].cpu().numpy()  # [2] local, global weights
        else:
            logits = output
    else:
        logits = model(region_feats, input_ids, attn_mask, img_tensor)
    
    probs = torch.softmax(logits, dim=1)
    
    pred_idx = torch.argmax(probs, dim=1).item()
    pred_class = class_names[pred_idx]
    confidence = probs[0, pred_idx].item()
    
    # Get all class probabilities
    all_probs = {class_names[i]: probs[0, i].item() for i in range(len(class_names))}
    
    return pred_class, confidence, all_probs, alignment_weights


def visualize_alignment_weights(results: List[Dict], save_path: Path):
    """
    Visualize local vs global alignment weights for all predictions.
    Creates a bar chart showing the contribution of each alignment type.
    """
    # Filter results that have alignment weights
    results_with_weights = [r for r in results if r.get("alignment_weights") is not None]
    
    if not results_with_weights:
        print("  [INFO] No alignment weights to visualize (model may not use global alignment)")
        return
    
    n_samples = len(results_with_weights)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, n_samples * 0.4)))
    
    # Extract data
    files = [r["file"] for r in results_with_weights]
    local_weights = [r["alignment_weights"][0] for r in results_with_weights]
    global_weights = [r["alignment_weights"][1] for r in results_with_weights]
    
    # Plot 1: Horizontal bar chart per sample
    y_pos = np.arange(n_samples)
    bar_height = 0.35
    
    axes[0].barh(y_pos - bar_height/2, local_weights, bar_height, label='Local (Region-Word)', color='#3498db', alpha=0.8)
    axes[0].barh(y_pos + bar_height/2, global_weights, bar_height, label='Global (Image-Sentence)', color='#e74c3c', alpha=0.8)
    
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(files, fontsize=9)
    axes[0].set_xlabel('Weight', fontsize=11)
    axes[0].set_title('Local vs Global Alignment Weights per Sample', fontsize=12, fontweight='bold')
    axes[0].legend(loc='lower right')
    axes[0].set_xlim(0, 1)
    axes[0].grid(True, axis='x', alpha=0.3)
    
    # Plot 2: Average alignment distribution
    avg_local = np.mean(local_weights)
    avg_global = np.mean(global_weights)
    
    colors = ['#3498db', '#e74c3c']
    labels = ['Local\n(Region-Word)', 'Global\n(Image-Sentence)']
    values = [avg_local, avg_global]
    
    bars = axes[1].bar(labels, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f'{val:.2%}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    axes[1].set_ylabel('Average Weight', fontsize=11)
    axes[1].set_title('Average Alignment Distribution', fontsize=12, fontweight='bold')
    axes[1].set_ylim(0, 1.15)
    axes[1].grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  → Alignment visualization saved to: {save_path}")
    print(f"     Average Local Weight:  {avg_local:.2%}")
    print(f"     Average Global Weight: {avg_global:.2%}")


def main():
    ap = argparse.ArgumentParser(description="ITIN Emotion Prediction")
    ap.add_argument("--checkpoint", type=str, default="./Dataset/Checkpoints/itin_best.pt",
                    help="Path to model checkpoint")
    ap.add_argument("--dataset_dir", type=str, default="./Dataset",
                    help="Path to dataset directory")
    ap.add_argument("--files", type=str, nargs="*", default=None,
                    help="Specific files to predict (e.g., '1.png' '2.jpg'). If not specified, predicts all.")
    ap.add_argument("--device", type=str, default="cuda",
                    help="Device to use (cuda/cpu)")
    ap.add_argument("--k", type=int, default=36,
                    help="Number of regions to extract")
    ap.add_argument("--max_len", type=int, default=64,
                    help="Max text sequence length")
    args = ap.parse_args()
    
    print_header()
    
    dataset_root = Path(args.dataset_dir).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    
    # Setup folders
    predict_dir = setup_predict_folders(dataset_root)
    img_dir = predict_dir / "Images"
    txt_dir = predict_dir / "Texts"
    npz_dir = predict_dir / "Bottom"
    
    # Check checkpoint
    if not checkpoint_path.exists():
        print(f"\n[ERROR] Checkpoint not found: {checkpoint_path}")
        print("Please train the model first using train_itin.py")
        return
    
    # Setup device
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"\n[INFO] Using device: {device}")
    
    # Find images to predict
    if args.files:
        # Specific files requested
        image_files = []
        for f in args.files:
            img_path = img_dir / f
            if img_path.exists():
                image_files.append(img_path)
            else:
                print(f"[WARN] File not found: {img_path}")
    else:
        # All images in folder
        image_files = list(img_dir.glob("*"))
        image_files = [f for f in image_files if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".gif"]]
    
    if not image_files:
        print(f"\n[INFO] No images found in: {img_dir}")
        print("Please add images to predict and run again.")
        print("\nExample folder structure:")
        print("  Dataset/Predict/Images/1.png")
        print("  Dataset/Predict/Images/2.jpg")
        print("  Dataset/Predict/Texts/1.txt  (optional)")
        print("  Dataset/Predict/Texts/2.txt  (optional)")
        return
    
    print(f"\n[INFO] Found {len(image_files)} image(s) to predict:")
    for f in image_files:
        print(f"  - {f.name}")
    
    # Load Faster R-CNN for feature extraction
    frcnn_model = load_fasterrcnn_resnet101(device)
    
    # Generate .npz features for all images
    print("\n[STEP 1] Generating region features...")
    for img_path in image_files:
        generate_npz_if_needed(img_path, npz_dir, frcnn_model, device, k=args.k)
    
    # Free FRCNN memory
    del frcnn_model
    torch.cuda.empty_cache()
    
    # Load ITIN model
    print("\n[STEP 2] Loading ITIN model...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg_dict = checkpoint["cfg"]
    class_names = checkpoint["classes"]
    
    # Backward compatibility: add default values for new config fields
    if "use_global_alignment" not in cfg_dict:
        cfg_dict["use_global_alignment"] = False  # Old models don't have this
        cfg_dict["global_img_dim"] = 512
        print("  [INFO] Loading legacy checkpoint (no global alignment)")
    
    print(f"  Classes: {class_names}")
    print(f"  Global-Local Alignment: {'Enabled' if cfg_dict.get('use_global_alignment', False) else 'Disabled'}")
    
    # Load tokenizer and base models
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased")
    resnet18 = torchvision.models.resnet18(weights="DEFAULT")
    
    cfg = ITINConfig(**cfg_dict)
    model = ITINEmotionClassifier(cfg, bert=bert, resnet18=resnet18).to(device)
    
    # Handle potential missing keys for backward compatibility
    state_dict = checkpoint["state_dict"]
    model_state = model.state_dict()
    
    # Check for key mismatches (old 'fuser' vs new 'local_fuser')
    if "fuser.img_key_fc.weight" in state_dict and "local_fuser.img_key_fc.weight" not in state_dict:
        # Rename old keys to new format
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("fuser."):
                new_key = key.replace("fuser.", "local_fuser.", 1)
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        state_dict = new_state_dict
        print("  [INFO] Converted legacy 'fuser' keys to 'local_fuser'")
    
    # Load with strict=False to allow new modules
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    print("  ITIN model loaded!")
    
    # Image transform
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Predict each sample
    print("\n[STEP 3] Running predictions...")
    print("-" * 60)
    
    results = []
    for img_path in image_files:
        stem = img_path.stem
        
        # Load region features
        npz_path = npz_dir / f"{stem}.npz"
        data = np.load(npz_path)
        region_feats = torch.from_numpy(data["features"].astype(np.float32))
        
        # Load image
        img = Image.open(img_path).convert("RGB")
        img_tensor = img_transform(img)
        
        # Load text
        txt_path = txt_dir / f"{stem}.txt"
        text = load_text_from_file(txt_path)
        
        # Tokenize text
        enc = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=args.max_len,
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze(0)
        attn_mask = enc["attention_mask"].squeeze(0)
        
        # Predict
        pred_class, confidence, all_probs, alignment_weights = predict_sample(
            model, region_feats, input_ids, attn_mask, img_tensor, device, class_names
        )
        
        result = {
            "file": img_path.name,
            "text": text[:50] + "..." if len(text) > 50 else text,
            "prediction": pred_class,
            "confidence": confidence,
            "probabilities": all_probs,
            "alignment_weights": alignment_weights.tolist() if alignment_weights is not None else None
        }
        results.append(result)
        
        # Print result
        print(f"\n📷 {img_path.name}")
        if text:
            print(f"   📝 Text: \"{text[:60]}{'...' if len(text) > 60 else ''}\"")
        else:
            print(f"   📝 Text: (no text file)")
        print(f"   🎯 Prediction: {pred_class} ({confidence*100:.1f}%)")
        
        # Show alignment weights if available
        if alignment_weights is not None:
            print(f"   ⚖️ Alignment: Local={alignment_weights[0]*100:.1f}% | Global={alignment_weights[1]*100:.1f}%")
        
        # Show top 3 probabilities
        sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:3]
        probs_str = " | ".join([f"{c}: {p*100:.1f}%" for c, p in sorted_probs])
        print(f"   📊 Top-3: {probs_str}")
    
    # Summary
    print("\n" + "=" * 60)
    print("PREDICTION SUMMARY")
    print("=" * 60)
    print(f"\nTotal samples: {len(results)}")
    print(f"\nResults by prediction:")
    
    # Count predictions
    pred_counts = {}
    for r in results:
        pred = r["prediction"]
        pred_counts[pred] = pred_counts.get(pred, 0) + 1
    
    for pred, count in sorted(pred_counts.items()):
        print(f"  {pred}: {count}")
    
    # Visualize alignment weights
    print("\n[STEP 4] Generating alignment visualization...")
    visualize_alignment_weights(results, predict_dir / "alignment_weights.png")
    
    # Save results to JSON
    results_file = predict_dir / "predictions.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n📁 Results saved to: {results_file}")
    
    print("=" * 60)


if __name__ == "__main__":
    main()
