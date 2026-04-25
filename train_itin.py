
"""
train_itin.py
Train ITIN-style multimodal emotion classifier using:
- global image features (.npz) produced by extract_regions.py
- images (for global image context)
- texts from CSV (Emotion_Train.csv)
- optional VA features from extract_va.py (va_train.csv / va_test.csv)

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
  /VA
    va_train.csv
    va_test.csv
  /Checkpoints
    itin_best.pt

Local usage (with GPU/CUDA):
  python train_itin.py --dataset_dir "./Dataset" --epochs 10 --batch_size 16 --use_va
  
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
from PIL import Image, ImageDraw, ImageFont
from transformers import BertTokenizer, BertModel
import torchvision

# Evaluation and visualization imports
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    f1_score, 
    precision_score, 
    recall_score,
    accuracy_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    precision_recall_fscore_support
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
import math

from itin_model import ITINConfig, ITINEmotionClassifier


# -------------------------
# MD Table Helper
# -------------------------

def _save_md(path: Path, content: str) -> None:
    """Save markdown table file alongside PNG (same name, .md extension)."""
    md_path = path.with_suffix(".md")
    md_path.write_text(content, encoding="utf-8")
    print(f"  → Tabel MD disimpan: {md_path}")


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


def load_va_map(va_path: Path) -> Dict[str, np.ndarray]:
    """
    Load VA predictions from CSV into a mapping:
      key (id/stem/name) -> np.array([valence, arousal], dtype=float32)
    Expected columns: id, valence, arousal
    """
    if not va_path.exists():
        raise FileNotFoundError(
            f"Missing VA file: {va_path}. Run extract_va.py first."
        )

    df = pd.read_csv(va_path)
    cols = list(df.columns)
    id_col = _pick_col(cols, ["id", "filename", "file", "image", "image_id", "name"])
    v_col = _pick_col(cols, ["valence", "val", "v"])
    a_col = _pick_col(cols, ["arousal", "aro", "a"])
    if id_col is None or v_col is None or a_col is None:
        raise ValueError(
            f"VA CSV {va_path} must contain id, valence, arousal columns. Found: {cols}"
        )

    mapping: Dict[str, np.ndarray] = {}
    for _, row in df.iterrows():
        key = str(row[id_col])
        v = float(row[v_col])
        a = float(row[a_col])
        arr = np.array([v, a], dtype=np.float32)
        mapping[key] = arr
        mapping[Path(key).stem] = arr
        mapping[Path(key).name] = arr

    print(f"[INFO] Loaded {len(mapping) // 3} VA entries from {va_path.name}")
    return mapping


# -------------------------
# Dataset
# -------------------------

class EmotionMultimodalDataset(Dataset):
    """
    Uses folder structure for labels and CSV for text.
    Requires .npz global features.

    Each sample returns:
      region_feats: [K, img_dim] float32 (global features)
      input_ids:    [max_len]    int64
      attn_mask:    [max_len]    int64
      image_tensor: [3,224,224]  float32
      label:        int64
    """
    def __init__(self, dataset_root: Path, split: str,
                 max_len: int = 100, k_regions: int = 36,
                 img_dim: int = 1024, image_size: int = 224,
                 use_va: bool = False, va_dir: Optional[Path] = None):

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
        self.use_va = use_va
        self.va_map: Dict[str, np.ndarray] = {}
        self._warned_missing_va = False

        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

        self.tf_img = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])

        # Optional VA mapping
        if self.use_va:
            if va_dir is None:
                raise ValueError("use_va=True requires va_dir to be provided")
            va_path = va_dir / ("va_train.csv" if split == "train" else "va_test.csv")
            self.va_map = load_va_map(va_path)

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

        if self.use_va:
            va = self.va_map.get(key, self.va_map.get(img_path.name, None))
            if va is None:
                if not self._warned_missing_va:
                    print(f"[WARN] Missing VA for key '{key}'. Using zeros.")
                    self._warned_missing_va = True
                va = np.zeros((2,), dtype=np.float32)
            va_tensor = torch.from_numpy(va.astype(np.float32))
            return (
                torch.from_numpy(feats),  # [K, img_dim]
                input_ids,
                attn_mask,
                img_tensor,
                va_tensor,
                torch.tensor(label, dtype=torch.long),
            )

        return (
            torch.from_numpy(feats),  # [K, img_dim]
            input_ids,
            attn_mask,
            img_tensor,
            torch.tensor(label, dtype=torch.long),
        )


def collate_fn(batch):
    if len(batch[0]) == 6:
        region, ids, mask, img, va, y = zip(*batch)
        return (
            torch.stack(region, dim=0),
            torch.stack(ids, dim=0),
            torch.stack(mask, dim=0),
            torch.stack(img, dim=0),
            torch.stack(va, dim=0),
            torch.stack(y, dim=0),
        )

    region, ids, mask, img, y = zip(*batch)
    return (
        torch.stack(region, dim=0),
        torch.stack(ids, dim=0),
        torch.stack(mask, dim=0),
        torch.stack(img, dim=0),
        torch.stack(y, dim=0),
    )


# -------------------------
# Train / Eval loops
# -------------------------

@torch.no_grad()
def evaluate(model, loader, device, use_va: bool = False):
    """Simple accuracy evaluation."""
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        if use_va:
            region, ids, mask, img, va, y = batch
            va = va.to(device)
        else:
            region, ids, mask, img, y = batch
            va = None

        region = region.to(device)
        ids = ids.to(device)
        mask = mask.to(device)
        img = img.to(device)
        y = y.to(device)

        logits = model(region, ids, mask, img, va)
        pred = torch.argmax(logits, dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


@torch.no_grad()
def evaluate_full(model, loader, device, use_va: bool = False):
    """
    Full evaluation returning predictions and labels for detailed metrics.
    Returns: (accuracy, all_preds, all_labels, all_probs, all_va)
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_va = []
    
    for batch in loader:
        if use_va:
            region, ids, mask, img, va, y = batch
            va = va.to(device)
        else:
            region, ids, mask, img, y = batch
            va = None

        region = region.to(device)
        ids = ids.to(device)
        mask = mask.to(device)
        img = img.to(device)
        y = y.to(device)

        logits = model(region, ids, mask, img, va)
        pred = torch.argmax(logits, dim=1)
        
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        probs = torch.softmax(logits, dim=1)
        all_probs.extend(probs.cpu().numpy())
        if use_va:
            all_va.extend(va.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_va = np.array(all_va) if len(all_va) > 0 else None
    accuracy = (all_preds == all_labels).mean()
    
    return accuracy, all_preds, all_labels, all_probs, all_va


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

    # Save MD table
    _epochs = list(range(1, len(history['train_loss']) + 1))
    _best_acc_ep = int(np.argmax(history['val_acc'])) + 1
    _rows = "\n".join(
        f"| {e} | {l:.6f} | {a:.6f} |"
        for e, l, a in zip(_epochs, history['train_loss'], history['val_acc'])
    )
    _save_md(save_path, f"""# Training Curves — Data Numerik

| Epoch | Train Loss | Val Accuracy |
|-------|-----------|-------------|
{_rows}

## Ringkasan
- Total epoch: {len(_epochs)}
- Loss awal (epoch 1): {history['train_loss'][0]:.6f}
- Loss akhir (epoch {len(_epochs)}): {history['train_loss'][-1]:.6f}
- Val accuracy terbaik: {max(history['val_acc']):.6f} (epoch {_best_acc_ep})
- Val accuracy akhir: {history['val_acc'][-1]:.6f}
""")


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

    # Save MD table
    _n = len(class_names)
    _header = "| Aktual \\ Prediksi | " + " | ".join(class_names) + " |"
    _sep = "|---|" + "---|" * _n
    _rows_count = "\n".join(
        "| **" + class_names[i] + "** | " + " | ".join(str(cm[i, j]) for j in range(_n)) + " |"
        for i in range(_n)
    )
    _rows_norm = "\n".join(
        "| **" + class_names[i] + "** | " + " | ".join(f"{cm_normalized[i, j]:.4f}" for j in range(_n)) + " |"
        for i in range(_n)
    )
    _total = int(cm.sum())
    _errors = _total - int(cm.trace())
    _save_md(save_path, f"""# Confusion Matrix — Data Numerik

## Matriks Hitungan (Raw Counts)
{_header}
{_sep}
{_rows_count}

Total sampel: {_total}

## Matriks Normalisasi (Per Baris = Recall per Kelas)
{_header}
{_sep}
{_rows_norm}

## Ringkasan Kesalahan
- Total salah klasifikasi: {_errors} dari {_total} ({_errors / _total * 100:.2f}%)
- Total benar klasifikasi: {_total - _errors} dari {_total} ({(_total - _errors) / _total * 100:.2f}%)
""")


def plot_roc_curve(y_true, y_prob, class_names: List[str], save_path: Path):
    """Plot ROC curve (binary or multi-class)."""
    n_classes = len(class_names)
    plt.figure(figsize=(7, 6))

    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {roc_auc:.3f}")
    else:
        y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
        for i, name in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → ROC curve saved to: {save_path}")

    # Save MD table
    if n_classes == 2:
        _fpr, _tpr, _ = roc_curve(y_true, y_prob[:, 1])
        _roc_auc = auc(_fpr, _tpr)
        _idx = np.linspace(0, len(_fpr) - 1, min(20, len(_fpr)), dtype=int)
        _rows = "\n".join(f"| {_fpr[i]:.4f} | {_tpr[i]:.4f} |" for i in _idx)
        _md = f"""# ROC Curve — Data Numerik

## AUC Score
- **AUC-ROC = {_roc_auc:.4f}**

## Sampel Titik FPR vs TPR (~20 titik representatif)
| False Positive Rate | True Positive Rate |
|---------------------|-------------------|
{_rows}
"""
    else:
        _y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
        _auc_rows = ""
        for _i, _name in enumerate(class_names):
            _fpr, _tpr, _ = roc_curve(_y_true_bin[:, _i], y_prob[:, _i])
            _roc_auc = auc(_fpr, _tpr)
            _auc_rows += f"| {_name} | {_roc_auc:.4f} |\n"
        _md = f"""# ROC Curve — Data Numerik

## AUC per Kelas
| Kelas | AUC |
|-------|-----|
{_auc_rows}"""
    _save_md(save_path, _md)


def plot_pr_curve(y_true, y_prob, class_names: List[str], save_path: Path):
    """Plot Precision-Recall curve (binary or multi-class)."""
    n_classes = len(class_names)
    plt.figure(figsize=(7, 6))

    if n_classes == 2:
        precision, recall, _ = precision_recall_curve(y_true, y_prob[:, 1])
        ap = average_precision_score(y_true, y_prob[:, 1])
        plt.plot(recall, precision, color="blue", lw=2, label=f"AP = {ap:.3f}")
    else:
        y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
        for i, name in enumerate(class_names):
            precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
            ap = average_precision_score(y_true_bin[:, i], y_prob[:, i])
            plt.plot(recall, precision, lw=2, label=f"{name} (AP={ap:.3f})")

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curve", fontsize=14, fontweight="bold")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → PR curve saved to: {save_path}")

    # Save MD table
    if n_classes == 2:
        _prec, _rec, _ = precision_recall_curve(y_true, y_prob[:, 1])
        _ap = average_precision_score(y_true, y_prob[:, 1])
        _idx = np.linspace(0, len(_prec) - 1, min(20, len(_prec)), dtype=int)
        _rows = "\n".join(f"| {_rec[i]:.4f} | {_prec[i]:.4f} |" for i in _idx)
        _md = f"""# Precision-Recall Curve — Data Numerik

## Average Precision Score
- **AP = {_ap:.4f}**

## Sampel Titik Recall vs Precision (~20 titik representatif)
| Recall | Precision |
|--------|----------|
{_rows}
"""
    else:
        _y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
        _ap_rows = ""
        for _i, _name in enumerate(class_names):
            _ap = average_precision_score(_y_true_bin[:, _i], y_prob[:, _i])
            _ap_rows += f"| {_name} | {_ap:.4f} |\n"
        _md = f"""# Precision-Recall Curve — Data Numerik

## Average Precision per Kelas
| Kelas | AP |
|-------|----|
{_ap_rows}"""
    _save_md(save_path, _md)


def plot_per_class_metrics(y_true, y_pred, class_names: List[str], save_path: Path):
    """Plot per-class precision/recall/F1 bar chart."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names)))
    )

    x = np.arange(len(class_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(x - width, precision, width, label="Precision")
    ax.bar(x, recall, width, label="Recall")
    ax.bar(x + width, f1, width, label="F1")

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Metrics", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Per-class metrics saved to: {save_path}")

    # Save MD table
    _rows = "\n".join(
        f"| {class_names[i]} | {precision[i]:.4f} | {recall[i]:.4f} | {f1[i]:.4f} |"
        for i in range(len(class_names))
    )
    _save_md(save_path, f"""# Per-Class Metrics — Data Numerik

| Kelas | Precision | Recall | F1-Score |
|-------|-----------|--------|---------|
{_rows}
| **Macro Avg** | {precision.mean():.4f} | {recall.mean():.4f} | {f1.mean():.4f} |
""")


def plot_calibration_bars(probs: np.ndarray, labels: np.ndarray, save_path: Path, n_bins: int = 10):
    """Bar plot of accuracy per confidence bin with confidence overlay."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_acc = []
    bin_conf = []
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        if mask.any():
            bin_acc.append(acc[mask].mean())
            bin_conf.append(conf[mask].mean())
        else:
            bin_acc.append(0.0)
            bin_conf.append(bin_centers[i])

    plt.figure(figsize=(6, 5))
    bar_width = 0.9 / n_bins
    plt.bar(bin_centers, bin_acc, width=bar_width, alpha=0.7, label="Accuracy")
    plt.plot(bin_centers, bin_conf, marker="o", label="Confidence")
    plt.ylim(0, 1.05)
    plt.xlabel("Confidence Bin")
    plt.ylabel("Accuracy / Confidence")
    plt.title("Calibration Bar Plot")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Calibration bar plot saved to: {save_path}")

    # Save MD table
    _rows = "\n".join(
        f"| {bin_centers[i]:.2f} | {bin_acc[i]:.4f} | {bin_conf[i]:.4f} |"
        for i in range(n_bins)
    )
    _save_md(save_path, f"""# Calibration Bars — Data Numerik

| Confidence Bin Center | Accuracy Aktual | Mean Confidence |
|----------------------|----------------|----------------|
{_rows}

> Bin kosong (tidak ada sampel) ditampilkan sebagai accuracy=0.0.
> Semakin dekat Accuracy Aktual ke Mean Confidence, semakin baik kalibrasi model.
""")


def save_error_gallery(val_ds, preds, labels, class_names: List[str], out_dir: Path,
                       max_samples: int = 16, cols: int = 4):
    """Save a gallery of misclassified samples from validation set."""
    if preds.size == 0:
        print("  [WARN] No predictions available for error gallery.")
        return

    wrong_positions = [i for i, (p, y) in enumerate(zip(preds, labels)) if p != y]
    if not wrong_positions:
        print("  [INFO] No misclassified samples found.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    saved_paths = []

    for pos in wrong_positions[:max_samples]:
        ds_idx = pos
        if hasattr(val_ds, "indices"):
            ds_idx = val_ds.indices[pos]
        img_path = val_ds.dataset.samples[ds_idx][0]

        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        true_label = class_names[int(labels[pos])]
        pred_label = class_names[int(preds[pos])]
        text = f"True: {true_label} | Pred: {pred_label}"
        # background box
        bbox = draw.textbbox((0, 0), text, font=font)
        pad = 4
        draw.rectangle([0, 0, bbox[2] + pad * 2, bbox[3] + pad * 2], fill=(255, 255, 255))
        draw.text((pad, pad), text, fill=(0, 0, 0), font=font)

        out_path = out_dir / f"err_{pos}_{img_path.stem}.png"
        img.save(out_path)
        saved_paths.append(out_path)

    # Create grid
    if saved_paths:
        images = [Image.open(p).convert("RGB") for p in saved_paths]
        w, h = images[0].size
        rows = math.ceil(len(images) / cols)
        grid = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
        for idx, im in enumerate(images):
            r = idx // cols
            c = idx % cols
            grid.paste(im, (c * w, r * h))
        grid_path = out_dir / "error_gallery_grid.png"
        grid.save(grid_path)
        print(f"  → Error gallery saved to: {out_dir}")

        # Save MD table
        _rows = ""
        for _idx_num, _pos in enumerate(wrong_positions[:max_samples], 1):
            _ds_idx = _pos
            if hasattr(val_ds, "indices"):
                _ds_idx = val_ds.indices[_pos]
            _img_path = val_ds.dataset.samples[_ds_idx][0]
            _true_label = class_names[int(labels[_pos])]
            _pred_label = class_names[int(preds[_pos])]
            _rows += f"| {_idx_num} | {_img_path.stem} | {_true_label} | {_pred_label} |\n"
        _md = f"""# Error Gallery — Data Numerik

## Sampel yang Salah Diklasifikasi ({len(wrong_positions[:max_samples])} dari {len(wrong_positions)} total)
| No | ID Sampel | Label Aktual | Prediksi Model |
|----|-----------|-------------|----------------|
{_rows}
> Total kesalahan pada validation set: {len(wrong_positions)} sampel.
> Gambar individual tersedia di folder error_gallery/ dengan nama err_{{idx}}_{{id}}.png.
"""
        (out_dir / "error_gallery.md").write_text(_md, encoding="utf-8")
        print(f"  → Tabel MD disimpan: {out_dir / 'error_gallery.md'}")


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (top-label)."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        if mask.any():
            ece += np.abs(acc[mask].mean() - conf[mask].mean()) * mask.mean()
    return float(ece)


def plot_calibration_curve(probs: np.ndarray, labels: np.ndarray, save_path: Path, n_bins: int = 10):
    """Reliability diagram for top-label calibration."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_acc = []
    bin_conf = []
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        if mask.any():
            bin_acc.append(acc[mask].mean())
            bin_conf.append(conf[mask].mean())
        else:
            bin_acc.append(0.0)
            bin_conf.append(bin_centers[i])

    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.plot(bin_conf, bin_acc, marker="o")
    plt.xlabel("Confidence", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.title("Calibration Curve", fontsize=14, fontweight="bold")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Calibration curve saved to: {save_path}")

    # Save MD table
    _rows = "\n".join(
        f"| {bin_conf[i]:.4f} | {bin_acc[i]:.4f} |"
        for i in range(n_bins)
    )
    _save_md(save_path, f"""# Calibration Curve — Data Numerik

| Confidence (Rata-rata Bin) | Accuracy Aktual |
|---------------------------|----------------|
{_rows}

> Diagonal sempurna: confidence == accuracy.
> Jika Accuracy > Confidence → model under-confident. Jika Accuracy < Confidence → model over-confident.
""")


def plot_va_scatter(va_values: np.ndarray, y_true, class_names: List[str], save_path: Path):
    """Plot valence-arousal scatter colored by class."""
    if va_values is None or va_values.size == 0:
        print("  [WARN] VA values empty, skipping VA scatter plot.")
        return

    plt.figure(figsize=(7, 6))
    n_classes = len(class_names)
    colors = plt.cm.tab10.colors

    for i, name in enumerate(class_names):
        mask = np.array(y_true) == i
        if mask.sum() == 0:
            continue
        c = colors[i % len(colors)]
        plt.scatter(
            va_values[mask, 0],
            va_values[mask, 1],
            s=18,
            alpha=0.6,
            label=name,
            color=c
        )

    plt.xlabel("Valence", fontsize=12)
    plt.ylabel("Arousal", fontsize=12)
    plt.title("Valence-Arousal Distribution by Class", fontsize=14, fontweight="bold")
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → VA scatter saved to: {save_path}")

    # Save MD table
    if va_values is not None and va_values.size > 0:
        _rows = ""
        for _i, _name in enumerate(class_names):
            _mask = np.array(y_true) == _i
            if _mask.sum() == 0:
                continue
            _v = va_values[_mask, 0]
            _a = va_values[_mask, 1]
            _rows += (
                f"| {_name} | {int(_mask.sum())} | {_v.mean():.4f} | {_v.std():.4f} |"
                f" {_a.mean():.4f} | {_a.std():.4f} |\n"
            )
        _save_md(save_path, f"""# VA Scatter — Data Numerik

## Statistik Valence-Arousal per Kelas (Validation Set)
| Kelas | N Sampel | Mean Valence | Std Valence | Mean Arousal | Std Arousal |
|-------|---------|-------------|------------|-------------|------------|
{_rows}
> Data berasal dari validation set yang digunakan saat evaluasi akhir training.
""")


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


def train_one_epoch(model, loader, optimizer, scaler, criterion, device, amp=True, use_va: bool = False):
    model.train()
    total_loss = 0.0
    total = 0
    for batch in loader:
        if use_va:
            region, ids, mask, img, va, y = batch
            va = va.to(device)
        else:
            region, ids, mask, img, y = batch
            va = None

        region = region.to(device)
        ids = ids.to(device)
        mask = mask.to(device)
        img = img.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(region, ids, mask, img, va)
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
    ap.add_argument("--lr", type=float, default=1e-3,
                    help='Learning rate (default: 1e-3)')
    ap.add_argument("--weight_decay", type=float, default=1e-5,
                    help='Weight decay for AdamW (default: 1e-5)')
    ap.add_argument("--max_len", type=int, default=100,
                    help='Maximum text sequence length (default: 100)')
    ap.add_argument("--k_regions", type=int, default=36,
                    help='Number of regions per image (default: 36)')
    ap.add_argument("--img_dim", type=int, default=2048,
                    help='Region feature dimension (default: 2048 for resnet50)')
    ap.add_argument("--num_classes", type=int, default=2,
                    help='Number of emotion classes (default: 2)')
    ap.add_argument("--feature_mode", type=str, default="bbox", choices=["global", "bbox"],
                    help="Feature extraction mode used to create .npz (default: bbox)")
    ap.add_argument("--use_va", action="store_true", default=False,
                    help="Use VA features (requires extract_va.py outputs)")
    ap.add_argument("--va_dir", type=str, default="./Dataset/VA",
                    help="Directory containing va_train.csv / va_test.csv (default: ./Dataset/VA)")
    ap.add_argument("--va_proj_dim", type=int, default=64,
                    help="Projection dimension for VA features (default: 64)")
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
    ap.add_argument("--error_gallery_max", type=int, default=16,
                    help="Max error samples to save in gallery (default: 16)")
    ap.add_argument("--error_gallery_cols", type=int, default=4,
                    help="Number of columns in error gallery grid (default: 4)")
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
        img_dim=args.img_dim,
        use_va=args.use_va,
        va_dir=Path(args.va_dir)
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
        use_va=args.use_va,
        va_proj_dim=args.va_proj_dim,
        feature_mode=args.feature_mode
    )
    model = ITINEmotionClassifier(cfg, bert=bert, resnet18=resnet18).to(device)
    print("ITIN model initialized!")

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
    # LR schedule: decay by 10x every 10 epochs
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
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
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, criterion, device, amp=args.amp, use_va=args.use_va
        )
        val_acc = evaluate(model, val_loader, device, use_va=args.use_va)
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_acc'].append(val_acc)

        # Step LR schedule (decay every 10 epochs)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Print GPU memory usage
        if device.type == "cuda":
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | lr={current_lr:.6f} | GPU: {allocated:.2f}GB/{reserved:.2f}GB")
        else:
            print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | lr={current_lr:.6f}")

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
    final_acc, all_preds, all_labels, all_probs, all_va = evaluate_full(
        model, val_loader, device, use_va=args.use_va
    )
    print(f"   Final Validation Accuracy: {final_acc:.4f}")

    # 3. Confusion matrix
    print("\n3. Generating confusion matrix...")
    plot_confusion_matrix(all_labels, all_preds, class_names, results_dir / "confusion_matrix.png")

    # 4. Classification report
    print("\n4. Generating classification report...")
    report, f1_macro, f1_weighted = save_classification_report(
        all_labels, all_preds, class_names, results_dir / "classification_report.txt"
    )

    # 5. ROC + PR curves
    print("\n5. Generating ROC and PR curves...")
    plot_roc_curve(all_labels, all_probs, class_names, results_dir / "roc_curve.png")
    plot_pr_curve(all_labels, all_probs, class_names, results_dir / "pr_curve.png")

    # 6. Per-class metrics bar chart
    print("\n6. Generating per-class metrics chart...")
    plot_per_class_metrics(all_labels, all_preds, class_names, results_dir / "per_class_metrics.png")

    # 6.5 Calibration curve + ECE
    print("\n6.5 Generating calibration curve...")
    ece = compute_ece(all_probs, all_labels, n_bins=10)
    plot_calibration_curve(all_probs, all_labels, results_dir / "calibration_curve.png", n_bins=10)
    plot_calibration_bars(all_probs, all_labels, results_dir / "calibration_bars.png", n_bins=10)

    # 7. VA scatter plot (if VA enabled)
    if args.use_va:
        print("\n7. Generating VA distribution plot...")
        plot_va_scatter(all_va, all_labels, class_names, results_dir / "va_scatter.png")

    # 8. Error-case gallery
    print("\n8. Generating error-case gallery...")
    save_error_gallery(
        val_ds,
        all_preds,
        all_labels,
        class_names,
        results_dir / "error_gallery",
        max_samples=args.error_gallery_max,
        cols=args.error_gallery_cols
    )

    # Print summary to console
    print("\n" + "=" * 60)
    print("FINAL RESULTS SUMMARY")
    print("=" * 60)
    print(f"\n  Accuracy:       {final_acc:.4f}")
    print(f"  F1 (Macro):     {f1_macro:.4f}")
    print(f"  F1 (Weighted):  {f1_weighted:.4f}")
    print(f"  ECE:            {ece:.4f}")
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
    print("  - roc_curve.png")
    print("  - pr_curve.png")
    print("  - per_class_metrics.png")
    print("  - calibration_curve.png")
    print("  - calibration_bars.png")
    if args.use_va:
        print("  - va_scatter.png")
    print("  - error_gallery/error_gallery_grid.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
