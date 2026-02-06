"""
predict.py
Prediction script for ITIN emotion classifier.

Features:
- Predict single or multiple samples
- Auto-generate .npz region features (ink-bbox) if not present
- Supports batch prediction

Folder structure for prediction inputs:
    Dataset/Predict/
    ├── Images/      <- Put your images here (1.png, 2.jpg, etc.)
    ├── Texts/       <- Put your text files here (1.txt, 2.txt, etc.) 
    └── Bottom/      <- .npz region features auto-generated here (1.npz, 2.npz, etc.)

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
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
from transformers import BertTokenizer, BertModel, AutoTokenizer, AutoModelForSequenceClassification

import cv2

try:
    from extract_regions import detect_bboxes_ink
except Exception as e:
    raise ImportError(
        "Failed to import detect_bboxes_ink from extract_regions.py. "
        "Make sure OpenCV (cv2) is installed and run this script from the project root."
    ) from e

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


def clamp_xyxy(box, w, h):
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    return [x1, y1, x2, y2]


@torch.no_grad()
def extract_single_image_region_features(
    img_path: Path,
    model,
    tf_img,
    device,
    k: int,
    det_cfg: dict,
):
    """
    Extract region features using ink-based bounding boxes.
    Returns: features [K, D], boxes [K, 4], scores [K], h, w
    """
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")

    h, w = img_bgr.shape[:2]

    boxes, scores, _ = detect_bboxes_ink(
        img_bgr,
        invert=det_cfg["invert"],
        binarize=det_cfg["binarize"],
        dilate=det_cfg["dilate"],
        close_iter=det_cfg["close_iter"],
        open_iter=det_cfg["open_iter"],
        min_area=det_cfg["min_area"],
        max_boxes=max(1, int(k)),
        merge_iou=det_cfg["merge_iou"],
    )

    if len(boxes) == 0:
        boxes = [[0, 0, w, h]]
        scores = [1.0]

    if len(scores) > 0:
        order = np.argsort(-np.array(scores))
        boxes = [boxes[i] for i in order]
        scores = [scores[i] for i in order]

    if k is not None and len(boxes) > k:
        boxes = boxes[:k]
        scores = scores[:k]

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)

    crops = []
    valid_boxes = []
    valid_scores = []
    for b, s in zip(boxes, scores):
        b = clamp_xyxy(b, w, h)
        if b[2] <= b[0] or b[3] <= b[1]:
            continue
        crop = img_pil.crop((b[0], b[1], b[2], b[3]))
        crops.append(tf_img(crop))
        valid_boxes.append(b)
        valid_scores.append(float(s))

    if len(crops) == 0:
        valid_boxes = [[0, 0, w, h]]
        valid_scores = [1.0]
        crops = [tf_img(img_pil)]

    batch = torch.stack(crops).to(device)
    model.eval()
    feat = model(batch).flatten(1).detach().cpu().numpy().astype(np.float16)

    num = len(valid_boxes)
    if k is not None:
        if num < k:
            pad = np.zeros((k - num, feat.shape[1]), dtype=np.float16)
            feat = np.concatenate([feat, pad], axis=0)
            valid_boxes.extend([[0, 0, 0, 0]] * (k - num))
            valid_scores.extend([0.0] * (k - num))
        elif num > k:
            feat = feat[:k]
            valid_boxes = valid_boxes[:k]
            valid_scores = valid_scores[:k]

    boxes_arr = np.array(valid_boxes, dtype=np.float32)
    scores_arr = np.array(valid_scores, dtype=np.float32)
    return feat, boxes_arr, scores_arr, h, w


def load_region_backbone(backbone_name: str, device):
    """Load a ResNet backbone for region feature extraction."""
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
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    print(f"[INFO] Region backbone loaded! Feature dim: {dim}")
    return model, tf_img, dim


def generate_npz_if_needed(
    img_path: Path,
    npz_dir: Path,
    device,
    k: int = 36,
    region_model=None,
    region_tf=None,
    det_cfg: Optional[dict] = None,
    expected_dim: Optional[int] = None,
    expected_k: Optional[int] = None,
    overwrite: bool = False,
):
    """Generate .npz region features for an image if not already present."""
    stem = img_path.stem
    npz_path = npz_dir / f"{stem}.npz"
    
    if npz_path.exists() and not overwrite:
        # Check if existing feature shape matches expected config
        if expected_dim is not None or expected_k is not None:
            try:
                data = np.load(npz_path)
                feats = data["features"]
                dim_ok = True if expected_dim is None else (feats.shape[-1] == expected_dim)
                k_ok = True if expected_k is None else (feats.shape[0] == expected_k)
                if dim_ok and k_ok:
                    print(f"  [✓] Features already exist: {npz_path.name}")
                    return npz_path
                print(f"  [!] Feature mismatch detected for {npz_path.name} (shape={feats.shape}), regenerating...")
                overwrite = True
            except Exception as e:
                print(f"  [WARN] Failed to read {npz_path.name}: {e}. Regenerating...")
                overwrite = True
        else:
            print(f"  [✓] Features already exist: {npz_path.name}")
            return npz_path
    
    print(f"  [→] Extracting features for: {img_path.name}...")
    
    if det_cfg is None:
        det_cfg = {
            "invert": "auto",
            "binarize": "otsu",
            "dilate": 7,
            "close_iter": 2,
            "open_iter": 0,
            "min_area": 300,
            "merge_iou": 0.15,
        }

    features, boxes, scores, h, w = extract_single_image_region_features(
        img_path, region_model, region_tf, device, k=k, det_cfg=det_cfg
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
                    help="Number of regions to extract (default: 36)")
    ap.add_argument("--backbone", "--region_backbone", "--global_backbone", dest="backbone", type=str,
                    default="resnet50", choices=["resnet18", "resnet50"],
                    help="Backbone for region features (default: resnet50)")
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
    ap.add_argument("--overwrite_npz", action="store_true", default=False,
                    help="Force regenerate .npz features even if they exist")
    # Detection params (ink-based)
    ap.add_argument("--invert", type=str, default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--binarize", type=str, default="otsu", choices=["otsu", "adaptive"])
    ap.add_argument("--dilate", type=int, default=7)
    ap.add_argument("--close_iter", type=int, default=2)
    ap.add_argument("--open_iter", type=int, default=0)
    ap.add_argument("--min_area", type=int, default=300)
    ap.add_argument("--merge_iou", type=float, default=0.15)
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
    
    # Load checkpoint early
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg_dict = checkpoint["cfg"]
    class_names = checkpoint["classes"]

    # Generate .npz features for all images (ink-bbox)
    print("\n[STEP 1] Generating features (ink-bbox)...")
    expected_dim = int(cfg_dict.get("img_dim", 2048))
    if expected_dim == 512 and args.backbone == "resnet50":
        print("[INFO] Detected img_dim=512. Switching backbone to resnet18 for consistency.")
        args.backbone = "resnet18"
    elif expected_dim == 2048 and args.backbone == "resnet18":
        print("[WARN] img_dim=2048 but backbone resnet18 outputs 512. Consider --backbone resnet50.")

    det_cfg = {
        "invert": args.invert,
        "binarize": args.binarize,
        "dilate": args.dilate,
        "close_iter": args.close_iter,
        "open_iter": args.open_iter,
        "min_area": args.min_area,
        "merge_iou": args.merge_iou,
    }

    region_model, region_tf, _ = load_region_backbone(args.backbone, device)
    expected_k = args.k
    for img_path in image_files:
        generate_npz_if_needed(
            img_path, npz_dir, device, k=args.k,
            region_model=region_model, region_tf=region_tf, det_cfg=det_cfg,
            expected_dim=expected_dim, expected_k=expected_k,
            overwrite=args.overwrite_npz
        )
    del region_model
    torch.cuda.empty_cache()
    
    # Load ITIN model
    print("\n[STEP 2] Loading ITIN model...")
    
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
