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

    # If model expects VA features, provide VA regressor directory
    python predict.py --va_model_dir "./Dataset/Checkpoints/va_regressor"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import math

import numpy as np
import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models import ResNet101_Weights
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import functional as TF
from transformers import BertTokenizer, BertModel, AutoTokenizer, AutoModelForSequenceClassification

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


def load_label_scale(model_dir: Path):
    scale_path = model_dir / "label_scale.json"
    if scale_path.exists():
        with open(scale_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def load_va_stats(stats_path: Path):
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def zscore_value(x, mean, std, eps=1e-8):
    return (x - mean) / (std + eps)


def quantile_level(x, q33, q66):
    if x < q33:
        return "low"
    if x > q66:
        return "high"
    return "mid"


def map_va_to_8(valence, arousal, stats=None):
    """
    Map VA to 8 labels using z-score if possible; fallback to quantiles.
    Returns (label, z_dict or None).
    """
    z_dict = None
    if stats:
        v_stats = stats.get("valence", {})
        a_stats = stats.get("arousal", {})
        v_std = v_stats.get("std", None)
        a_std = a_stats.get("std", None)
        v_mean = v_stats.get("mean", None)
        a_mean = a_stats.get("mean", None)
        if v_std is not None and a_std is not None and v_mean is not None and a_mean is not None:
            if v_std > 1e-6 and a_std > 1e-6:
                z_v = zscore_value(valence, v_mean, v_std)
                z_a = zscore_value(arousal, a_mean, a_std)
                z_dict = {"z_valence": float(z_v), "z_arousal": float(z_a)}

                def level(z):
                    if z >= 0.5:
                        return "high"
                    if z <= -0.5:
                        return "low"
                    return "mid"

                v_level = level(z_v)
                a_level = level(z_a)

                if v_level == "high" and a_level == "high":
                    return "Excited", z_dict
                if v_level == "high" and a_level == "mid":
                    return "Happy", z_dict
                if v_level == "high" and a_level == "low":
                    return "Relaxed", z_dict
                if v_level == "mid" and a_level == "low":
                    return "Calm", z_dict
                if v_level == "low" and a_level == "high":
                    return "Tense", z_dict
                if v_level == "low" and a_level == "mid":
                    return "Sad", z_dict
                if v_level == "low" and a_level == "low":
                    return "Depressed", z_dict
                if v_level == "mid" and a_level == "high":
                    return "Angry", z_dict

        # Quantile fallback
        v_q33 = v_stats.get("q33", None)
        v_q66 = v_stats.get("q66", None)
        a_q33 = a_stats.get("q33", None)
        a_q66 = a_stats.get("q66", None)
        if None not in (v_q33, v_q66, a_q33, a_q66):
            v_level = quantile_level(valence, v_q33, v_q66)
            a_level = quantile_level(arousal, a_q33, a_q66)
            if v_level == "high" and a_level == "high":
                return "Excited", z_dict
            if v_level == "high" and a_level == "mid":
                return "Happy", z_dict
            if v_level == "high" and a_level == "low":
                return "Relaxed", z_dict
            if v_level == "mid" and a_level == "low":
                return "Calm", z_dict
            if v_level == "low" and a_level == "high":
                return "Tense", z_dict
            if v_level == "low" and a_level == "mid":
                return "Sad", z_dict
            if v_level == "low" and a_level == "low":
                return "Depressed", z_dict
            if v_level == "mid" and a_level == "high":
                return "Angry", z_dict

    # Fallback if no stats
    if valence >= 0 and arousal >= 0:
        return "Happy", z_dict
    return "Sad", z_dict


def denormalize_va(preds, label_scale):
    vmin = label_scale["valence"]["min"]
    vmax = label_scale["valence"]["max"]
    amin = label_scale["arousal"]["min"]
    amax = label_scale["arousal"]["max"]
    preds = preds.copy()
    preds[0] = preds[0] * (vmax - vmin) + vmin
    preds[1] = preds[1] * (amax - amin) + amin
    return preds


@torch.no_grad()
def predict_va(text: str, va_tokenizer, va_model, device, max_len: int, label_scale=None):
    enc = va_tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    outputs = va_model(**enc)
    preds = outputs.logits.squeeze(0).detach().cpu().numpy()
    if label_scale is not None:
        preds = denormalize_va(preds, label_scale)
    return preds


def _wrap_text(text: str, max_len: int = 60) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len - 3] + "..."


def save_prediction_visual(img_path: Path, text: str, pred: str, confidence: float,
                           va_values=None, va_label=None, out_path: Path = None):
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    lines = [
        f"Pred: {pred} ({confidence*100:.1f}%)",
    ]
    if va_values is not None:
        lines.append(f"VA: v={va_values[0]:.3f}, a={va_values[1]:.3f}")
    if va_label is not None:
        lines.append(f"VA-8: {va_label}")
    if text:
        lines.append(f"Text: {_wrap_text(text)}")

    # Compute text block size
    padding = 6
    text_width = 0
    text_height = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        text_width = max(text_width, bbox[2] - bbox[0])
        text_height += (bbox[3] - bbox[1]) + 2

    rect_w = text_width + padding * 2
    rect_h = text_height + padding * 2

    # Draw background box (top-left)
    draw.rectangle([0, 0, rect_w, rect_h], fill=(255, 255, 255))

    # Draw text lines
    y = padding
    for line in lines:
        draw.text((padding, y), line, fill=(0, 0, 0), font=font)
        y += 12

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)


def save_prediction_grid(image_paths: List[Path], out_path: Path, cols: int = 2):
    if not image_paths:
        return
    images = [Image.open(p).convert("RGB") for p in image_paths]
    w, h = images[0].size
    rows = math.ceil(len(images) / cols)
    grid = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))

    for idx, im in enumerate(images):
        r = idx // cols
        c = idx % cols
        grid.paste(im, (c * w, r * h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)


@torch.no_grad()
def predict_sample(model, region_feats, input_ids, attn_mask, img_tensor, device, class_names, va=None):
    """Predict emotion for a single sample."""
    model.eval()
    
    region_feats = region_feats.unsqueeze(0).to(device)
    input_ids = input_ids.unsqueeze(0).to(device)
    attn_mask = attn_mask.unsqueeze(0).to(device)
    img_tensor = img_tensor.unsqueeze(0).to(device)
    if va is not None:
        va = va.unsqueeze(0).to(device)
    
    logits = model(region_feats, input_ids, attn_mask, img_tensor, va)
    probs = torch.softmax(logits, dim=1)
    
    pred_idx = torch.argmax(probs, dim=1).item()
    pred_class = class_names[pred_idx]
    confidence = probs[0, pred_idx].item()
    
    # Get all class probabilities
    all_probs = {class_names[i]: probs[0, i].item() for i in range(len(class_names))}
    
    return pred_class, confidence, all_probs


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
    ap.add_argument("--va_model_dir", type=str, default="./Dataset/Checkpoints/va_regressor",
                    help="VA regressor model directory (default: ./Dataset/Checkpoints/va_regressor)")
    ap.add_argument("--va_max_len", type=int, default=128,
                    help="Max sequence length for VA model (default: 128)")
    ap.add_argument("--va_stats", type=str, default="./Dataset/VA/va_summary.json",
                    help="VA stats JSON for z-score/quantile mapping (default: ./Dataset/VA/va_summary.json)")
    ap.add_argument("--viz", action="store_true", default=False,
                    help="Save visualization images for predictions")
    ap.add_argument("--viz_dir", type=str, default="./Dataset/Predict/Visuals",
                    help="Output directory for prediction visuals")
    ap.add_argument("--viz_samples", type=int, default=12,
                    help="Max number of samples to include in grid visualization")
    args = ap.parse_args()
    
    print_header()
    
    dataset_root = Path(args.dataset_dir).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    
    # Setup folders
    predict_dir = setup_predict_folders(dataset_root)
    img_dir = predict_dir / "Images"
    txt_dir = predict_dir / "Texts"
    npz_dir = predict_dir / "Bottom"
    viz_dir = Path(args.viz_dir).resolve()
    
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
    
    print(f"  Classes: {class_names}")
    
    # Load tokenizer and base models
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased")
    resnet18 = torchvision.models.resnet18(weights="DEFAULT")
    
    cfg = ITINConfig(**cfg_dict)
    model = ITINEmotionClassifier(cfg, bert=bert, resnet18=resnet18).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    print("  ITIN model loaded!")

    # Optional VA regressor (if model expects VA)
    use_va = bool(getattr(cfg, "use_va", False))
    va_tokenizer = None
    va_model = None
    va_label_scale = None
    va_stats = None
    if use_va:
        va_model_dir = Path(args.va_model_dir).resolve()
        if not va_model_dir.exists():
            raise FileNotFoundError(
                f"VA model directory not found: {va_model_dir}. "
                "Train VA regressor and/or set --va_model_dir."
            )
        print(f"\n[INFO] Loading VA regressor from: {va_model_dir}")
        va_tokenizer = AutoTokenizer.from_pretrained(va_model_dir)
        va_model = AutoModelForSequenceClassification.from_pretrained(va_model_dir).to(device).eval()
        va_label_scale = load_label_scale(va_model_dir)
        if va_label_scale:
            print("[INFO] Detected label_scale.json for VA model (will denormalize).")
        va_stats = load_va_stats(Path(args.va_stats))
        if va_stats:
            print(f"[INFO] Loaded VA stats for mapping: {args.va_stats}")
    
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
    viz_images: List[Path] = []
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

        # VA features (if enabled)
        va_tensor = None
        va_values = None
        va_label = None
        va_z = None
        if use_va:
            va_values = predict_va(
                text, va_tokenizer, va_model, device, max_len=args.va_max_len, label_scale=va_label_scale
            )
            va_tensor = torch.tensor(va_values, dtype=torch.float32)
            va_label, va_z = map_va_to_8(float(va_values[0]), float(va_values[1]), va_stats)
        
        # Predict
        pred_class, confidence, all_probs = predict_sample(
            model, region_feats, input_ids, attn_mask, img_tensor, device, class_names, va=va_tensor
        )
        
        result = {
            "file": img_path.name,
            "text": text[:50] + "..." if len(text) > 50 else text,
            "prediction": pred_class,
            "confidence": confidence,
            "probabilities": all_probs
        }
        if va_values is not None:
            result["va"] = {"valence": float(va_values[0]), "arousal": float(va_values[1])}
            if va_z is not None:
                result["va_z"] = va_z
            if va_label is not None:
                result["va_emotion_8"] = va_label
        results.append(result)

        # Print result
        print(f"\n📷 {img_path.name}")
        if text:
            print(f"   📝 Text: \"{text[:60]}{'...' if len(text) > 60 else ''}\"")
        else:
            print(f"   📝 Text: (no text file)")
        print(f"   🎯 Prediction: {pred_class} ({confidence*100:.1f}%)")
        if va_values is not None:
            print(f"   📈 VA: valence={va_values[0]:.3f}, arousal={va_values[1]:.3f}")
            if va_label is not None:
                print(f"   🧭 VA-8: {va_label}")

        # Save visualization
        if args.viz:
            out_path = viz_dir / f"{img_path.stem}_pred.png"
            save_prediction_visual(
                img_path=img_path,
                text=text,
                pred=pred_class,
                confidence=confidence,
                va_values=va_values,
                va_label=va_label,
                out_path=out_path
            )
            viz_images.append(out_path)
        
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
    
    # Save results to JSON
    results_file = predict_dir / "predictions.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n📁 Results saved to: {results_file}")

    # Save grid visualization
    if args.viz and viz_images:
        grid_images = viz_images[:args.viz_samples]
        grid_path = viz_dir / "predictions_grid.png"
        save_prediction_grid(grid_images, grid_path, cols=2)
        print(f"\n📁 Prediction visuals saved to: {viz_dir}")
    
    print("=" * 60)


if __name__ == "__main__":
    main()
