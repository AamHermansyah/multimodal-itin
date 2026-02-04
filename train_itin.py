
"""
train_itin.py
Train ITIN-style multimodal emotion classifier using:
- region features (.npz) produced by extract_regions.py
- images (for global image context)
- texts from CSV (Emotion_Train.csv)

Dataset layout (Local):
./Dataset
  /Images
    /train/Happiness/*.jpg
    /train/Sadness/*.jpg
    /test/Happiness/*.jpg
    /test/Sadness/*.jpg
  /Texts
    Emotion_Train.csv
    Emotion_Test.csv
  /Bottom
    /Images/train/Happiness/*.npz
    /Images/train/Sadness/*.npz
    /Images/test/...
  /Checkpoints
    itin_best.pt

Local usage (with GPU/CUDA):
  python train_itin.py --dataset_dir "./Dataset" --epochs 10 --batch_size 16
  
  Optional arguments:
    --dataset_dir: Path to dataset folder (default: ./Dataset)
    --epochs: Number of training epochs (default: 10)
    --batch_size: Batch size (default: 16)
    --device: Device to use (default: cuda)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from transformers import BertTokenizer, BertModel
import torchvision

# Evaluation and visualization imports
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    f1_score, 
    precision_score, 
    recall_score,
    accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns

from itin_model import ITINConfig, ITINEmotionClassifier


# -------------------------
# GPU Info
# -------------------------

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


# -------------------------
# CSV helpers (robust to column name variations)
# -------------------------

def _pick_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    cols_lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def load_text_map(csv_path: Path) -> Dict[str, str]:
    """
    Returns mapping: filename (stem or name) -> text
    Tries to detect common column names, or uses positional indexing if no header.
    
    Expected CSV format (with or without header):
    - Column 0: filename/id
    - Column 1: original text (optional)
    - Column 2: english text (used as default)
    - Column 3: emotion label
    """
    # First, try to detect if CSV has headers
    df_peek = pd.read_csv(csv_path, nrows=1, header=None)
    first_row = df_peek.iloc[0].tolist()
    
    # Check if first row contains common header names
    header_keywords = ["filename", "file", "image", "text", "caption", "id", "name", "emotion", "label"]
    has_header = any(
        isinstance(val, str) and val.lower() in header_keywords 
        for val in first_row
    )
    
    if has_header:
        # Standard CSV with headers
        df = pd.read_csv(csv_path)
        cols = list(df.columns)
        
        file_col = _pick_col(cols, ["filename", "file", "image", "image_id", "img", "id", "name"])
        text_col = _pick_col(cols, ["text", "caption", "comment", "sentence", "refleksi", "reflection", "description"])
        
        if file_col is None or text_col is None:
            raise ValueError(
                f"CSV {csv_path} must contain filename/id column and text column. Found columns: {cols}"
            )
    else:
        # CSV without headers - use positional indexing
        # Assume: col0=filename, col1=original_text, col2=english_text, col3=label
        df = pd.read_csv(csv_path, header=None)
        num_cols = len(df.columns)
        
        print(f"[INFO] CSV has no header, detected {num_cols} columns")
        
        # Use column 0 as filename
        file_col = 0
        
        # Use column 2 (english text) if available, otherwise column 1
        if num_cols >= 3:
            text_col = 2  # English text
        elif num_cols >= 2:
            text_col = 1  # Original text
        else:
            raise ValueError(f"CSV {csv_path} has insufficient columns ({num_cols})")
        
        print(f"[INFO] Using column {file_col} as filename, column {text_col} as text")

    mapping: Dict[str, str] = {}
    for _, row in df.iterrows():
        key = str(row[file_col])
        txt = "" if pd.isna(row[text_col]) else str(row[text_col])
        # normalize key: keep both with and without extension
        mapping[key] = txt
        mapping[Path(key).stem] = txt
        mapping[Path(key).name] = txt
    
    print(f"[INFO] Loaded {len(mapping) // 3} text entries from {csv_path.name}")
    return mapping


# -------------------------
# Dataset
# -------------------------

class EmotionMultimodalDataset(Dataset):
    """
    Uses folder structure for labels and CSV for text.
    Requires .npz region features.

    Each sample returns:
      region_feats: [K, img_dim] float32
      input_ids:    [max_len]    int64
      attn_mask:    [max_len]    int64
      image_tensor: [3,224,224]  float32
      label:        int64
    """
    def __init__(self, dataset_root: Path, split: str,
                 max_len: int = 100, k_regions: int = 36,
                 img_dim: int = 1024, image_size: int = 224):

        self.dataset_root = dataset_root
        self.split = split  # "train" or "test"

        self.img_root = dataset_root / "Images" / split
        self.bottom_root = dataset_root / "Bottom" / "Images" / split
        self.csv_root = dataset_root / "Texts"

        csv_path = self.csv_root / ("Emotion_Train.csv" if split == "train" else "Emotion_Test.csv")
        self.text_map = load_text_map(csv_path)

        # label mapping from subfolder names
        self.classes = sorted([p.name for p in self.img_root.iterdir() if p.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.max_len = max_len
        self.k_regions = k_regions
        self.img_dim = img_dim

        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

        self.tf_img = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])

        # build list of samples
        self.samples: List[Tuple[Path, Path, int, str]] = []
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        for cls in self.classes:
            for img_path in (self.img_root / cls).rglob("*"):
                if img_path.suffix.lower() not in exts:
                    continue
                rel = img_path.relative_to(self.img_root)  # Class/file.jpg
                npz_path = (self.bottom_root / rel).with_suffix(".npz")

                if not npz_path.exists():
                    # allow missing npz (user hasn't run extraction yet)
                    # We'll raise a clear error at __getitem__.
                    pass

                # text key: use filename stem by default
                key = img_path.stem
                self.samples.append((img_path, npz_path, self.class_to_idx[cls], key))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under {self.img_root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, npz_path, label, key = self.samples[idx]

        if not npz_path.exists():
            raise FileNotFoundError(
                f"Missing region feature file: {npz_path}. "
                f"Run extract_regions.py first."
            )

        data = np.load(npz_path)
        feats = data["features"]  # [K, img_dim] float16
        if feats.shape[0] != self.k_regions:
            # pad/crop to k_regions
            f = np.zeros((self.k_regions, feats.shape[1]), dtype=feats.dtype)
            n = min(self.k_regions, feats.shape[0])
            f[:n] = feats[:n]
            feats = f
        feats = feats.astype(np.float32)

        # image global input
        img = Image.open(img_path).convert("RGB")
        img_tensor = self.tf_img(img)

        # text
        text = self.text_map.get(key, self.text_map.get(img_path.name, ""))
        enc = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze(0).to(torch.long)
        attn_mask = enc["attention_mask"].squeeze(0).to(torch.long)

        return (
            torch.from_numpy(feats),  # [K, img_dim]
            input_ids,
            attn_mask,
            img_tensor,
            torch.tensor(label, dtype=torch.long),
        )


def collate_fn(batch):
    region, ids, mask, img, y = zip(*batch)
    return (
        torch.stack(region, dim=0),
        torch.stack(ids, dim=0),
        torch.stack(mask, dim=0),
        torch.stack(img, dim=0),
        torch.stack(y, dim=0)
    )


# -------------------------
# Train / Eval loops
# -------------------------

@torch.no_grad()
def evaluate(model, loader, device):
    """Simple accuracy evaluation."""
    model.eval()
    correct = 0
    total = 0
    for region, ids, mask, img, y in loader:
        region = region.to(device)
        ids = ids.to(device)
        mask = mask.to(device)
        img = img.to(device)
        y = y.to(device)

        logits = model(region, ids, mask, img)
        pred = torch.argmax(logits, dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


@torch.no_grad()
def evaluate_full(model, loader, device):
    """
    Full evaluation returning predictions and labels for detailed metrics.
    Returns: (accuracy, all_preds, all_labels)
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    for region, ids, mask, img, y in loader:
        region = region.to(device)
        ids = ids.to(device)
        mask = mask.to(device)
        img = img.to(device)
        y = y.to(device)

        logits = model(region, ids, mask, img)
        pred = torch.argmax(logits, dim=1)
        
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = (all_preds == all_labels).mean()
    
    return accuracy, all_preds, all_labels


def plot_training_curves(history: Dict, save_path: Path):
    """Plot and save training curves (loss and accuracy)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curve
    axes[0].plot(history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curve
    axes[1].plot(history['val_acc'], 'g-', label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Training curves saved to: {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names: List[str], save_path: Path):
    """Plot and save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize for better visualization
    cm_normalized = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_xlabel('Predicted', fontsize=12)
    axes[0].set_ylabel('Actual', fontsize=12)
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    
    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_xlabel('Predicted', fontsize=12)
    axes[1].set_ylabel('Actual', fontsize=12)
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Confusion matrix saved to: {save_path}")


def save_classification_report(y_true, y_pred, class_names: List[str], save_path: Path):
    """Save detailed classification report to text file."""
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    
    # Calculate additional metrics
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    precision_macro = precision_score(y_true, y_pred, average='macro')
    recall_macro = recall_score(y_true, y_pred, average='macro')
    
    with open(save_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("ITIN Emotion Classifier - Evaluation Results\n")
        f.write("=" * 70 + "\n\n")
        f.write("Classification Report:\n")
        f.write("-" * 70 + "\n")
        f.write(report)
        f.write("\n" + "-" * 70 + "\n")
        f.write(f"\nSummary Metrics:\n")
        f.write(f"  - Accuracy:         {accuracy_score(y_true, y_pred):.4f}\n")
        f.write(f"  - F1 (Macro):       {f1_macro:.4f}\n")
        f.write(f"  - F1 (Weighted):    {f1_weighted:.4f}\n")
        f.write(f"  - Precision (Macro): {precision_macro:.4f}\n")
        f.write(f"  - Recall (Macro):    {recall_macro:.4f}\n")
        f.write("=" * 70 + "\n")
    
    print(f"  → Classification report saved to: {save_path}")
    return report, f1_macro, f1_weighted


def train_one_epoch(model, loader, optimizer, scaler, criterion, device, amp=True):
    model.train()
    total_loss = 0.0
    total = 0
    for region, ids, mask, img, y in loader:
        region = region.to(device)
        ids = ids.to(device)
        mask = mask.to(device)
        img = img.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(region, ids, mask, img)
            loss = criterion(logits, y)

        if amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * y.size(0)
        total += y.size(0)

    return total_loss / max(total, 1)


def main():
    ap = argparse.ArgumentParser(description="Train ITIN multimodal emotion classifier (GPU accelerated)")
    ap.add_argument("--dataset_dir", type=str, default="./Dataset",
                    help='Path to dataset folder (default: ./Dataset)')
    ap.add_argument("--epochs", type=int, default=10,
                    help='Number of training epochs (default: 10)')
    ap.add_argument("--batch_size", type=int, default=16,
                    help='Batch size for training (default: 16)')
    ap.add_argument("--lr", type=float, default=2e-4,
                    help='Learning rate (default: 2e-4)')
    ap.add_argument("--weight_decay", type=float, default=1e-4,
                    help='Weight decay for AdamW (default: 1e-4)')
    ap.add_argument("--max_len", type=int, default=100,
                    help='Maximum text sequence length (default: 100)')
    ap.add_argument("--k_regions", type=int, default=36,
                    help='Number of regions per image (default: 36)')
    ap.add_argument("--img_dim", type=int, default=1024,
                    help='Region feature dimension (default: 1024)')
    ap.add_argument("--num_classes", type=int, default=2,
                    help='Number of emotion classes (default: 2)')
    ap.add_argument("--freeze_bert", action="store_true", default=True,
                    help='Freeze BERT weights (default: True)')
    ap.add_argument("--no_freeze_bert", dest="freeze_bert", action="store_false",
                    help='Unfreeze BERT weights for fine-tuning')
    ap.add_argument("--dropout", type=float, default=0.1,
                    help='Dropout rate (default: 0.1)')
    ap.add_argument("--val_ratio", type=float, default=0.1,
                    help='Validation split ratio (default: 0.1)')
    ap.add_argument("--seed", type=int, default=42,
                    help='Random seed (default: 42)')
    ap.add_argument("--device", type=str, default="cuda",
                    help='Device to use: cuda or cpu (default: cuda)')
    ap.add_argument("--amp", action="store_true", default=True,
                    help='Use automatic mixed precision (default: True)')
    ap.add_argument("--no_amp", dest="amp", action="store_false",
                    help='Disable automatic mixed precision')
    ap.add_argument("--global_alignment", action="store_true", default=True,
                    help='Use global-local alignment (default: True)')
    ap.add_argument("--no_global_alignment", dest="global_alignment", action="store_false",
                    help='Disable global alignment for lower memory usage')
    args = ap.parse_args()

    # Print GPU information
    print_gpu_info()

    torch.manual_seed(args.seed)

    # Setup paths (local paths, no Google Drive)
    dataset_root = Path(args.dataset_dir).resolve()
    
    print(f"\nDataset directory: {dataset_root}")

    # Setup device with GPU preference
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
        # Clear GPU cache before starting
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
        print(f"[INFO] Using CPU (this will be slower)")
        if args.amp:
            print("[INFO] Disabling AMP on CPU")
            args.amp = False

    # dataset
    print("\nLoading dataset...")
    full = EmotionMultimodalDataset(
        dataset_root=dataset_root,
        split="train",
        max_len=args.max_len,
        k_regions=args.k_regions,
        img_dim=args.img_dim
    )
    print(f"Dataset loaded: {len(full)} samples, {len(full.classes)} classes: {full.classes}")

    # split train/val (simple random; for strict reproducibility, set generator seed)
    n_val = int(len(full) * args.val_ratio)
    n_train = len(full) - n_val
    train_ds, val_ds = random_split(full, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))
    print(f"Train/Val split: {n_train} train, {n_val} validation")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2,
                              pin_memory=True, collate_fn=collate_fn, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2,
                            pin_memory=True, collate_fn=collate_fn, persistent_workers=True)

    # model
    print("\nLoading BERT model...")
    bert = BertModel.from_pretrained("bert-base-uncased")
    print("Loading ResNet18 model...")
    resnet18 = torchvision.models.resnet18(weights="DEFAULT")

    cfg = ITINConfig(
        img_dim=args.img_dim,
        embed_size=1024,
        hidden_dim=1024,
        max_len=args.max_len,
        num_classes=args.num_classes,
        freeze_bert=args.freeze_bert,
        dropout=args.dropout,
        use_global_alignment=args.global_alignment,
        global_img_dim=512
    )
    model = ITINEmotionClassifier(cfg, bert=bert, resnet18=resnet18).to(device)
    print(f"ITIN model initialized! (Global Alignment: {'Enabled' if args.global_alignment else 'Disabled'})")

    # count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {trainable_params:,} trainable / {total_params:,} total")

    # loss & optim
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    ckpt_dir = dataset_root / "Checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "itin_best.pt"
    
    # Create Results directory for outputs
    results_dir = dataset_root / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nCheckpoints will be saved to: {ckpt_dir}")
    print(f"Results will be saved to: {results_dir}")
    print(f"Training with AMP: {args.amp}")
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")

    # Training history for plotting
    history = {
        'train_loss': [],
        'val_acc': []
    }

    best_val = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device, amp=args.amp)
        val_acc = evaluate(model, val_loader, device)
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_acc'].append(val_acc)

        # Print GPU memory usage
        if device.type == "cuda":
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | GPU: {allocated:.2f}GB/{reserved:.2f}GB")
        else:
            print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save({
                "cfg": cfg.__dict__,
                "classes": full.classes,
                "state_dict": model.state_dict(),
            }, best_path)
            print(f"  ★ Saved best -> {best_path} (val_acc={best_val:.4f})")

    print("\n" + "=" * 60)
    print("Training done!")
    print(f"Best validation accuracy: {best_val:.4f}")
    print(f"Best checkpoint: {best_path}")
    print("=" * 60)

    # =========================================
    # Generate Evaluation Outputs
    # =========================================
    print("\n" + "=" * 60)
    print("Generating evaluation outputs...")
    print("=" * 60)

    # Load best model for final evaluation
    print("\nLoading best checkpoint for final evaluation...")
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    class_names = checkpoint["classes"]

    # 1. Training curves
    print("\n1. Generating training curves...")
    plot_training_curves(history, results_dir / "training_curves.png")

    # 2. Full evaluation on validation set
    print("\n2. Running full evaluation on validation set...")
    final_acc, all_preds, all_labels = evaluate_full(model, val_loader, device)
    print(f"   Final Validation Accuracy: {final_acc:.4f}")

    # 3. Confusion matrix
    print("\n3. Generating confusion matrix...")
    plot_confusion_matrix(all_labels, all_preds, class_names, results_dir / "confusion_matrix.png")

    # 4. Classification report
    print("\n4. Generating classification report...")
    report, f1_macro, f1_weighted = save_classification_report(
        all_labels, all_preds, class_names, results_dir / "classification_report.txt"
    )

    # Print summary to console
    print("\n" + "=" * 60)
    print("FINAL RESULTS SUMMARY")
    print("=" * 60)
    print(f"\n  Accuracy:       {final_acc:.4f}")
    print(f"  F1 (Macro):     {f1_macro:.4f}")
    print(f"  F1 (Weighted):  {f1_weighted:.4f}")
    print(f"\n  Classes: {class_names}")
    print("\n" + "-" * 60)
    print("Classification Report:")
    print("-" * 60)
    print(report)
    print("=" * 60)
    print(f"\nAll outputs saved to: {results_dir}")
    print("  - training_curves.png")
    print("  - confusion_matrix.png")
    print("  - classification_report.txt")
    print("=" * 60)


if __name__ == "__main__":
    main()
