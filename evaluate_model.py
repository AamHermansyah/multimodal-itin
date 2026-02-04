"""
evaluate_model.py
Standalone script to evaluate a trained ITIN model checkpoint.

Generates:
- Classification report (precision, recall, F1-score)
- Confusion matrix heatmap
- Per-class metrics

Usage:
    python evaluate_model.py --checkpoint "./Dataset/Checkpoints/itin_best.pt" --dataset_dir "./Dataset"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from transformers import BertTokenizer, BertModel
import torchvision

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


def print_gpu_info():
    """Print GPU information."""
    print("=" * 60)
    print("GPU/CUDA Information")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 60)


# -------------------------
# Dataset (same as train_itin.py)
# -------------------------

def _pick_col(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    for c in cols:
        for cand in candidates:
            if cand.lower() in c.lower():
                return c
    return None


def load_text_map(csv_path: Path) -> Dict[str, str]:
    """Load text mapping from CSV."""
    df_peek = pd.read_csv(csv_path, nrows=1, header=None)
    first_row = df_peek.iloc[0].tolist()
    
    header_keywords = ["filename", "file", "image", "text", "caption", "id", "name", "emotion", "label"]
    has_header = any(
        isinstance(val, str) and val.lower() in header_keywords 
        for val in first_row
    )
    
    if has_header:
        df = pd.read_csv(csv_path)
        cols = list(df.columns)
        file_col = _pick_col(cols, ["filename", "file", "image", "image_id", "img", "id", "name"])
        text_col = _pick_col(cols, ["text", "caption", "comment", "sentence", "refleksi", "reflection", "description"])
        if file_col is None or text_col is None:
            raise ValueError(f"CSV must contain filename and text columns. Found: {cols}")
    else:
        df = pd.read_csv(csv_path, header=None)
        file_col = 0
        text_col = 2 if len(df.columns) >= 3 else 1
    
    mapping: Dict[str, str] = {}
    for _, row in df.iterrows():
        key = str(row[file_col])
        txt = "" if pd.isna(row[text_col]) else str(row[text_col])
        mapping[key] = txt
        mapping[Path(key).stem] = txt
        mapping[Path(key).name] = txt
    
    return mapping


class ITINEvalDataset(Dataset):
    """Dataset for evaluation."""
    
    def __init__(self, root: Path, bottom_dir: Path, text_csv: Path, tokenizer,
                 max_len: int = 64, img_dim: int = 1024):
        self.root = root
        self.bottom_dir = bottom_dir
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.img_dim = img_dim
        
        self.classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        
        self.text_map = load_text_map(text_csv) if text_csv.exists() else {}
        
        self.samples: List[Tuple[Path, int]] = []
        for cls_dir in sorted(root.iterdir()):
            if not cls_dir.is_dir():
                continue
            label = self.class_to_idx[cls_dir.name]
            for img_path in cls_dir.glob("*"):
                if img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                    self.samples.append((img_path, label))
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        stem = img_path.stem
        
        # Load region features
        npz_path = self.bottom_dir / f"{stem}.npz"
        if npz_path.exists():
            data = np.load(npz_path)
            feats = data["features"].astype(np.float32)
        else:
            feats = np.zeros((36, self.img_dim), dtype=np.float32)
        
        # Load image
        img = Image.open(img_path).convert("RGB")
        img_tensor = self.transform(img)
        
        # Load text
        text = self.text_map.get(stem, "") or self.text_map.get(img_path.name, "") or ""
        enc = self.tokenizer(text, padding="max_length", truncation=True,
                            max_length=self.max_len, return_tensors="pt")
        input_ids = enc["input_ids"].squeeze(0)
        attn_mask = enc["attention_mask"].squeeze(0)
        
        return (
            torch.from_numpy(feats),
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


@torch.no_grad()
def evaluate_model(model, loader, device):
    """Full evaluation with predictions."""
    model.eval()
    all_preds = []
    all_labels = []
    
    for region, ids, mask, img, y in loader:
        region = region.to(device)
        ids = ids.to(device)
        mask = mask.to(device)
        img = img.to(device)

        logits = model(region, ids, mask, img)
        pred = torch.argmax(logits, dim=1)
        
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(y.numpy())
    
    return np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(y_true, y_pred, class_names: List[str], save_path: Path):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    axes[0].set_title('Confusion Matrix (Counts)')
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    axes[1].set_title('Confusion Matrix (Normalized)')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved: {save_path}")


def main():
    ap = argparse.ArgumentParser(description="Evaluate trained ITIN model")
    ap.add_argument("--checkpoint", type=str, default="./Dataset/Checkpoints/itin_best.pt",
                    help="Path to model checkpoint")
    ap.add_argument("--dataset_dir", type=str, default="./Dataset",
                    help="Path to dataset directory")
    ap.add_argument("--split", type=str, default="test", choices=["train", "test"],
                    help="Dataset split to evaluate (default: test)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()
    
    print_gpu_info()
    
    dataset_root = Path(args.dataset_dir).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Setup device
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"\nUsing device: {device}")
    
    # Load checkpoint
    print(f"\nLoading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg_dict = checkpoint["cfg"]
    class_names = checkpoint["classes"]
    
    print(f"Classes: {class_names}")
    
    # Load tokenizer and base models
    print("\nLoading BERT tokenizer...")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased")
    resnet18 = torchvision.models.resnet18(weights="DEFAULT")
    
    # Build config and model
    cfg = ITINConfig(**cfg_dict)
    model = ITINEmotionClassifier(cfg, bert=bert, resnet18=resnet18).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    print("Model loaded successfully!")
    
    # Setup dataset
    img_dir = dataset_root / "Images" / args.split
    bottom_dir = dataset_root / "Bottom"
    text_csv = dataset_root / "Texts" / f"Emotion_{args.split.capitalize()}.csv"
    
    print(f"\nEvaluating on: {img_dir}")
    
    dataset = ITINEvalDataset(
        root=img_dir,
        bottom_dir=bottom_dir,
        text_csv=text_csv,
        tokenizer=tokenizer,
        max_len=cfg.max_len,
        img_dim=cfg.img_dim
    )
    
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                       collate_fn=collate_fn, num_workers=0)
    
    print(f"Samples: {len(dataset)}")
    
    # Evaluate
    print("\nRunning evaluation...")
    preds, labels = evaluate_model(model, loader, device)
    
    # Calculate metrics
    accuracy = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average='macro')
    f1_weighted = f1_score(labels, preds, average='weighted')
    precision = precision_score(labels, preds, average='macro')
    recall = recall_score(labels, preds, average='macro')
    
    report = classification_report(labels, preds, target_names=class_names, digits=4)
    
    # Print results
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    print(f"\n  Accuracy:       {accuracy:.4f}")
    print(f"  F1 (Macro):     {f1_macro:.4f}")
    print(f"  F1 (Weighted):  {f1_weighted:.4f}")
    print(f"  Precision:      {precision:.4f}")
    print(f"  Recall:         {recall:.4f}")
    print("\n" + "-" * 70)
    print("Classification Report:")
    print("-" * 70)
    print(report)
    print("=" * 70)
    
    # Save outputs
    results_dir = dataset_root / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Confusion matrix
    plot_confusion_matrix(labels, preds, class_names, 
                         results_dir / f"confusion_matrix_{args.split}.png")
    
    # Classification report
    report_path = results_dir / f"classification_report_{args.split}.txt"
    with open(report_path, 'w') as f:
        f.write(f"ITIN Evaluation Results - {args.split.upper()} Set\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Accuracy:       {accuracy:.4f}\n")
        f.write(f"F1 (Macro):     {f1_macro:.4f}\n")
        f.write(f"F1 (Weighted):  {f1_weighted:.4f}\n")
        f.write(f"Precision:      {precision:.4f}\n")
        f.write(f"Recall:         {recall:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write("-" * 70 + "\n")
        f.write(report)
    print(f"Classification report saved: {report_path}")
    
    print(f"\nAll results saved to: {results_dir}")


if __name__ == "__main__":
    main()
