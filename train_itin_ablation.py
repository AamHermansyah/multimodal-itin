"""
train_itin_ablation.py
Training script terpadu untuk Ablation Study Skenario 2-5.

Gunakan --scenario [2|3|4|5] untuk memilih konfigurasi:
  Skenario 2 (+ VA Features)           : ITIN baseline + VA 64-d
  Skenario 3 (+ Two-Stage Attention)   : ITIN dengan two-stage QKV attention
  Skenario 4 (+ Dual Branch)           : ITIN dengan logit-level dual branch fusion
  Skenario 5 (+ Residual + SummaryAttn): ITIN baseline + residual + SummaryAttn

Perbedaan dari Skenario 1 (train_itin_baseline.py):
  - Region source  : Bottom/ (ink-based OpenCV, k=36) — konsisten dengan Full Model
  - m_regions      : 36 (default, sesuai k=36 Full Model)
  - Evaluasi final : TEST SET (konsisten dengan Skenario 1)
  - Checkpoint     : itin_s{N}_best.pt
  - Results dir    : Results_Skenario_{N}/

Prasyarat Skenario 2:
  - extract_va.py harus sudah dijalankan (menghasilkan Dataset/VA/va_train.csv, va_test.csv)

Dataset layout:
  ./Dataset
    /Images/train/<Class>/*.jpg
    /Images/test/<Class>/*.jpg
    /Texts/Emotion_Train.csv, Emotion_Test.csv
    /Bottom/Images/train/<Class>/*.npz   <- extract_regions.py (ink-based, k=36)
    /Bottom/Images/test/<Class>/*.npz
    /VA/va_train.csv, va_test.csv        <- extract_va.py (untuk Skenario 2 saja)

Contoh penggunaan:
  python train_itin_ablation.py --scenario 2 --dataset_dir "./Dataset" --epochs 20
  python train_itin_ablation.py --scenario 3 --dataset_dir "./Dataset" --epochs 20
  python train_itin_ablation.py --scenario 4 --dataset_dir "./Dataset" --epochs 20
  python train_itin_ablation.py --scenario 5 --dataset_dir "./Dataset" --epochs 20
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
from transformers import BertTokenizer, BertModel
import torchvision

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
    precision_recall_fscore_support,
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns

from itin_model_ablation import AblationConfig, ITINAblationClassifier


# -------------------------
# Scenario configuration
# -------------------------

SCENARIO_FLAGS: Dict[int, Dict] = {
    2: dict(use_va=True,  use_two_stage=False, use_dual_branch=False, use_residual_summary=False),
    3: dict(use_va=False, use_two_stage=True,  use_dual_branch=False, use_residual_summary=False),
    4: dict(use_va=False, use_two_stage=False, use_dual_branch=True,  use_residual_summary=False),
    5: dict(use_va=False, use_two_stage=False, use_dual_branch=False, use_residual_summary=True),
}

SCENARIO_NAMES: Dict[int, str] = {
    2: "+ VA Features",
    3: "+ Two-Stage Attention",
    4: "+ Dual Branch (Logit-Level Fusion)",
    5: "+ Residual + SummaryAttn",
}

SCENARIO_DESC: Dict[int, str] = {
    2: "ITIN Baseline + VA features (64-d valence-arousal projection)",
    3: "ITIN Baseline + Two-stage QKV cross-attention (avg pooling reduction)",
    4: "ITIN Baseline + Logit-level dual branch fusion (0.7 img + 0.3 txt)",
    5: "ITIN Baseline + Residual connection + SummaryAttn sequence reduction",
}


# -------------------------
# Helpers
# -------------------------

def _save_md(path: Path, content: str) -> None:
    md_path = path.with_suffix(".md")
    md_path.write_text(content, encoding="utf-8")
    print(f"  → Tabel MD disimpan: {md_path}")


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
        print("\n[WARNING] CUDA tidak tersedia. Training akan lambat di CPU.")
    print("=" * 60)


# -------------------------
# CSV helpers
# -------------------------

def _pick_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    cols_lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def load_text_map(csv_path: Path) -> Dict[str, str]:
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
            raise ValueError(f"CSV {csv_path} harus memiliki kolom filename dan text. Kolom: {cols}")
    else:
        df = pd.read_csv(csv_path, header=None)
        num_cols = len(df.columns)
        print(f"[INFO] CSV tanpa header, {num_cols} kolom terdeteksi")
        file_col = 0
        text_col = 2 if num_cols >= 3 else 1

    mapping: Dict[str, str] = {}
    for _, row in df.iterrows():
        key = str(row[file_col])
        txt = "" if pd.isna(row[text_col]) else str(row[text_col])
        mapping[key] = txt
        mapping[Path(key).stem] = txt
        mapping[Path(key).name] = txt

    print(f"[INFO] Loaded {len(mapping) // 3} text entries dari {csv_path.name}")
    return mapping


def load_va_map(va_path: Path) -> Dict[str, np.ndarray]:
    """
    Mapping: key (id/stem/name) -> np.array([valence, arousal], float32).
    Format CSV: id, valence, arousal — dihasilkan oleh extract_va.py.
    """
    if not va_path.exists():
        raise FileNotFoundError(
            f"File VA tidak ditemukan: {va_path}\n"
            "Jalankan extract_va.py terlebih dahulu (Tahap 6 di Instructions.md)."
        )

    df = pd.read_csv(va_path)
    cols = list(df.columns)
    id_col = _pick_col(cols, ["id", "filename", "file", "image", "image_id", "name"])
    v_col  = _pick_col(cols, ["valence", "val", "v"])
    a_col  = _pick_col(cols, ["arousal", "aro", "a"])

    if id_col is None or v_col is None or a_col is None:
        raise ValueError(
            f"VA CSV {va_path} harus memiliki kolom id, valence, arousal. Ditemukan: {cols}"
        )

    mapping: Dict[str, np.ndarray] = {}
    for _, row in df.iterrows():
        key = str(row[id_col])
        arr = np.array([float(row[v_col]), float(row[a_col])], dtype=np.float32)
        mapping[key] = arr
        mapping[Path(key).stem] = arr
        mapping[Path(key).name] = arr

    print(f"[INFO] Loaded {len(mapping) // 3} VA entries dari {va_path.name}")
    return mapping


# -------------------------
# Dataset
# -------------------------

class EmotionMultimodalDatasetAblation(Dataset):
    """
    Dataset untuk Skenario 2-5.
    Selalu mengembalikan 6-tuple:
      (region_feats, input_ids, attn_mask, img_tensor, va_tensor, label)

    - use_va=True  : va_tensor berisi nilai valence/arousal dari VA CSV
    - use_va=False : va_tensor berisi zeros [2] — diabaikan model
    """

    def __init__(
        self,
        dataset_root: Path,
        split: str,
        max_len: int = 100,
        m_regions: int = 36,
        img_dim: int = 2048,
        image_size: int = 224,
        bottom_dir: Optional[Path] = None,
        use_va: bool = False,
        va_dir: Optional[Path] = None,
    ):
        self.dataset_root = dataset_root
        self.split = split
        self.m_regions = m_regions
        self.img_dim = img_dim
        self.use_va = use_va
        self._warned_missing_va = False

        self.img_root   = dataset_root / "Images" / split
        self.bottom_root = (bottom_dir / "Images" / split) if bottom_dir is not None \
                           else (dataset_root / "Bottom" / "Images" / split)
        self.csv_root   = dataset_root / "Texts"

        csv_path = self.csv_root / ("Emotion_Train.csv" if split == "train" else "Emotion_Test.csv")
        self.text_map = load_text_map(csv_path)

        self.classes = sorted([p.name for p in self.img_root.iterdir() if p.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.max_len = max_len
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.tf_img = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # VA mapping (hanya untuk Skenario 2)
        self.va_map: Dict[str, np.ndarray] = {}
        if use_va:
            if va_dir is None:
                raise ValueError("use_va=True membutuhkan va_dir yang valid.")
            va_path = va_dir / ("va_train.csv" if split == "train" else "va_test.csv")
            self.va_map = load_va_map(va_path)

        # Build sample list
        self.samples: List[Tuple[Path, Path, int, str]] = []
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        for cls in self.classes:
            for img_path in (self.img_root / cls).rglob("*"):
                if img_path.suffix.lower() not in exts:
                    continue
                rel = img_path.relative_to(self.img_root)
                npz_path = (self.bottom_root / rel).with_suffix(".npz")
                key = img_path.stem
                self.samples.append((img_path, npz_path, self.class_to_idx[cls], key))

        if len(self.samples) == 0:
            raise RuntimeError(f"Tidak ada gambar di {self.img_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, npz_path, label, key = self.samples[idx]

        if not npz_path.exists():
            raise FileNotFoundError(
                f"File region tidak ditemukan: {npz_path}.\n"
                "Jalankan extract_regions.py (Tahap 4 di Instructions.md) terlebih dahulu."
            )

        data = np.load(npz_path)
        feats = data["features"]  # [k, img_dim] float16 atau float32

        # Pad/crop ke m_regions
        if feats.shape[0] != self.m_regions:
            f = np.zeros((self.m_regions, feats.shape[1]), dtype=feats.dtype)
            n = min(self.m_regions, feats.shape[0])
            f[:n] = feats[:n]
            feats = f
        feats = feats.astype(np.float32)

        img = Image.open(img_path).convert("RGB")
        img_tensor = self.tf_img(img)

        text = self.text_map.get(key, self.text_map.get(img_path.name, ""))
        enc = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0).to(torch.long)
        attn_mask  = enc["attention_mask"].squeeze(0).to(torch.long)

        # VA features — selalu 6-tuple, zeros jika tidak use_va
        if self.use_va:
            va = self.va_map.get(key, self.va_map.get(img_path.name, None))
            if va is None:
                if not self._warned_missing_va:
                    print(f"[WARN] VA tidak ditemukan untuk key '{key}'. Menggunakan zeros.")
                    self._warned_missing_va = True
                va = np.zeros(2, dtype=np.float32)
            va_tensor = torch.from_numpy(va.astype(np.float32))
        else:
            va_tensor = torch.zeros(2, dtype=torch.float32)

        return (
            torch.from_numpy(feats),                    # [m, img_dim]
            input_ids,                                  # [max_len]
            attn_mask,                                  # [max_len]
            img_tensor,                                 # [3, 224, 224]
            va_tensor,                                  # [2]
            torch.tensor(label, dtype=torch.long),      # scalar
        )


def collate_fn(batch):
    """6-tuple collator: (region, ids, mask, img, va, label)."""
    region, ids, mask, img, va, y = zip(*batch)
    return (
        torch.stack(region, dim=0),
        torch.stack(ids,    dim=0),
        torch.stack(mask,   dim=0),
        torch.stack(img,    dim=0),
        torch.stack(va,     dim=0),
        torch.stack(y,      dim=0),
    )


# -------------------------
# Training & evaluation
# -------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    amp: bool = True,
    max_grad_norm: float = 1.0,
) -> float:
    model.train()
    total_loss = total = nan_batches = 0

    for region, ids, mask, img, va, y in loader:
        region = region.to(device)
        ids    = ids.to(device)
        mask   = mask.to(device)
        img    = img.to(device)
        va     = va.to(device)
        y      = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(region, ids, mask, img, va)
            loss   = criterion(logits, y)

        if not torch.isfinite(loss):
            nan_batches += 1
            if nan_batches <= 3:
                print(f"  [WARN] Loss tidak finite ({loss.item():.4f}), batch dilewati.")
            optimizer.zero_grad(set_to_none=True)
            continue

        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        total_loss += loss.item() * y.size(0)
        total      += y.size(0)

    if nan_batches > 0:
        print(f"  [WARN] Total batch dilewati karena NaN/Inf loss: {nan_batches}")

    return total_loss / max(total, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for region, ids, mask, img, va, y in loader:
        region = region.to(device)
        ids    = ids.to(device)
        mask   = mask.to(device)
        img    = img.to(device)
        va     = va.to(device)
        y      = y.to(device)
        logits = model(region, ids, mask, img, va)
        correct += (torch.argmax(logits, dim=1) == y).sum().item()
        total   += y.numel()
    return correct / max(total, 1)


@torch.no_grad()
def evaluate_full(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for region, ids, mask, img, va, y in loader:
        region = region.to(device)
        ids    = ids.to(device)
        mask   = mask.to(device)
        img    = img.to(device)
        va     = va.to(device)
        y      = y.to(device)
        logits = model(region, ids, mask, img, va)
        all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(torch.softmax(logits, dim=1).cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    accuracy   = (all_preds == all_labels).mean()
    return accuracy, all_preds, all_labels, all_probs


# -------------------------
# Plot & Report functions
# -------------------------

def plot_training_curves(history: Dict, save_path: Path, tag: str = ""):
    label = f"Skenario {tag}" if tag else "Ablation"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["train_loss"], "b-", linewidth=2)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title(f"Training Loss ({label})", fontsize=14, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["val_acc"], "g-", linewidth=2)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"Validation Accuracy ({label})", fontsize=14, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Training curves: {save_path}")

    _epochs  = list(range(1, len(history["train_loss"]) + 1))
    _best_ep = int(np.argmax(history["val_acc"])) + 1
    _rows = "\n".join(
        f"| {e} | {l:.6f} | {a:.6f} |"
        for e, l, a in zip(_epochs, history["train_loss"], history["val_acc"])
    )
    _save_md(save_path, f"""# Training Curves — {label} — Data Numerik

| Epoch | Train Loss | Val Accuracy |
|-------|-----------|-------------|
{_rows}

## Ringkasan
- Total epoch: {len(_epochs)}
- Val accuracy terbaik: {max(history['val_acc']):.6f} (epoch {_best_ep})
- Val accuracy akhir  : {history['val_acc'][-1]:.6f}
""")


def plot_confusion_matrix(y_true, y_pred, class_names: List[str], save_path: Path, tag: str = ""):
    label = f"Skenario {tag}" if tag else "Ablation"
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(cm,      annot=True, fmt="d",    cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")
    axes[0].set_title(f"Confusion Matrix — Counts ({label})", fontsize=14, fontweight="bold")

    sns.heatmap(cm_norm, annot=True, fmt=".2f",  cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")
    axes[1].set_title(f"Confusion Matrix — Normalized ({label})", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Confusion matrix: {save_path}")

    _n = len(class_names)
    _header = "| Aktual \\ Prediksi | " + " | ".join(class_names) + " |"
    _sep    = "|---|" + "---|" * _n
    _rc = "\n".join(
        "| **" + class_names[i] + "** | " + " | ".join(str(cm[i, j]) for j in range(_n)) + " |"
        for i in range(_n)
    )
    _rn = "\n".join(
        "| **" + class_names[i] + "** | " + " | ".join(f"{cm_norm[i, j]:.4f}" for j in range(_n)) + " |"
        for i in range(_n)
    )
    _total  = int(cm.sum())
    _errors = _total - int(cm.trace())
    _save_md(save_path, f"""# Confusion Matrix — {label} — Data Numerik

## Matriks Hitungan (Raw Counts) — TEST SET
{_header}
{_sep}
{_rc}

Total sampel test: {_total}

## Matriks Normalisasi (Per Baris = Recall per Kelas)
{_header}
{_sep}
{_rn}

## Ringkasan
- Total salah klasifikasi: {_errors} dari {_total} ({_errors / _total * 100:.2f}%)
- Total benar klasifikasi: {_total - _errors} dari {_total} ({(_total - _errors) / _total * 100:.2f}%)
""")


def plot_roc_curve(y_true, y_prob, class_names: List[str], save_path: Path, tag: str = ""):
    label = f"Skenario {tag}" if tag else "Ablation"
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
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve ({label})", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right"); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → ROC curve: {save_path}")

    if n_classes == 2:
        _fpr, _tpr, _ = roc_curve(y_true, y_prob[:, 1])
        _roc_auc = auc(_fpr, _tpr)
        _idx  = np.linspace(0, len(_fpr) - 1, min(20, len(_fpr)), dtype=int)
        _rows = "\n".join(f"| {_fpr[i]:.4f} | {_tpr[i]:.4f} |" for i in _idx)
        _md = f"""# ROC Curve — {label} — Data Numerik\n\n## AUC Score (TEST SET)\n- **AUC-ROC = {_roc_auc:.4f}**\n\n## FPR vs TPR (~20 titik)\n| FPR | TPR |\n|-----|-----|\n{_rows}\n"""
    else:
        _y_bin = label_binarize(y_true, classes=list(range(n_classes)))
        _auc_rows = "".join(
            f"| {n} | {auc(*roc_curve(_y_bin[:, i], y_prob[:, i])[:2]):.4f} |\n"
            for i, n in enumerate(class_names)
        )
        _md = f"# ROC Curve — {label} — Data Numerik\n\n## AUC per Kelas (TEST SET)\n| Kelas | AUC |\n|-------|-----|\n{_auc_rows}"
    _save_md(save_path, _md)


def plot_pr_curve(y_true, y_prob, class_names: List[str], save_path: Path, tag: str = ""):
    label = f"Skenario {tag}" if tag else "Ablation"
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

    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve ({label})", fontsize=14, fontweight="bold")
    plt.legend(loc="lower left"); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → PR curve: {save_path}")

    if n_classes == 2:
        _p, _r, _ = precision_recall_curve(y_true, y_prob[:, 1])
        _ap  = average_precision_score(y_true, y_prob[:, 1])
        _idx = np.linspace(0, len(_p) - 1, min(20, len(_p)), dtype=int)
        _rows = "\n".join(f"| {_r[i]:.4f} | {_p[i]:.4f} |" for i in _idx)
        _md = f"""# Precision-Recall Curve — {label} — Data Numerik\n\n## AP (TEST SET)\n- **AP = {_ap:.4f}**\n\n## Recall vs Precision (~20 titik)\n| Recall | Precision |\n|--------|-----------|\n{_rows}\n"""
    else:
        _y_bin = label_binarize(y_true, classes=list(range(n_classes)))
        _ap_rows = "".join(
            f"| {n} | {average_precision_score(_y_bin[:, i], y_prob[:, i]):.4f} |\n"
            for i, n in enumerate(class_names)
        )
        _md = f"# Precision-Recall Curve — {label} — Data Numerik\n\n## AP per Kelas (TEST SET)\n| Kelas | AP |\n|-------|----|\n{_ap_rows}"
    _save_md(save_path, _md)


def plot_per_class_metrics(y_true, y_pred, class_names: List[str], save_path: Path, tag: str = ""):
    label = f"Skenario {tag}" if tag else "Ablation"
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names)))
    )
    x = np.arange(len(class_names)); width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, precision, width, label="Precision")
    ax.bar(x,         recall,    width, label="Recall")
    ax.bar(x + width, f1,        width, label="F1")
    ax.set_xticks(x); ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.0); ax.set_ylabel("Score")
    ax.set_title(f"Per-Class Metrics ({label} — TEST SET)", fontsize=14, fontweight="bold")
    ax.legend(); ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → Per-class metrics: {save_path}")

    _rows = "\n".join(
        f"| {class_names[i]} | {precision[i]:.4f} | {recall[i]:.4f} | {f1[i]:.4f} |"
        for i in range(len(class_names))
    )
    _save_md(save_path, f"""# Per-Class Metrics — {label} — Data Numerik (TEST SET)

| Kelas | Precision | Recall | F1-Score |
|-------|-----------|--------|---------|
{_rows}
| **Macro Avg** | {precision.mean():.4f} | {recall.mean():.4f} | {f1.mean():.4f} |
""")


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1); preds = probs.argmax(axis=1)
    acc  = (preds == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece  = 0.0
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        if mask.any():
            ece += np.abs(acc[mask].mean() - conf[mask].mean()) * mask.mean()
    return float(ece)


def plot_calibration_curve(probs: np.ndarray, labels: np.ndarray, save_path: Path,
                           n_bins: int = 10, tag: str = ""):
    label = f"Skenario {tag}" if tag else "Ablation"
    conf  = probs.max(axis=1); preds = probs.argmax(axis=1)
    acc   = (preds == labels).astype(float)
    bins  = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_acc, bin_conf = [], []
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        bin_acc.append(acc[mask].mean() if mask.any() else 0.0)
        bin_conf.append(conf[mask].mean() if mask.any() else bin_centers[i])

    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.plot(bin_conf, bin_acc, marker="o")
    plt.xlabel("Confidence"); plt.ylabel("Accuracy")
    plt.title(f"Calibration Curve ({label})", fontsize=14, fontweight="bold")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → Calibration curve: {save_path}")

    _rows = "\n".join(f"| {bin_conf[i]:.4f} | {bin_acc[i]:.4f} |" for i in range(n_bins))
    _save_md(save_path, f"""# Calibration Curve — {label} — Data Numerik (TEST SET)

| Confidence (Rata-rata Bin) | Accuracy Aktual |
|---------------------------|----------------|
{_rows}
""")


def plot_calibration_bars(probs: np.ndarray, labels: np.ndarray, save_path: Path,
                          n_bins: int = 10, tag: str = ""):
    label = f"Skenario {tag}" if tag else "Ablation"
    conf  = probs.max(axis=1); preds = probs.argmax(axis=1)
    acc   = (preds == labels).astype(float)
    bins  = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_acc, bin_conf = [], []
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        bin_acc.append(acc[mask].mean() if mask.any() else 0.0)
        bin_conf.append(conf[mask].mean() if mask.any() else bin_centers[i])

    plt.figure(figsize=(6, 5))
    bar_width = 0.9 / n_bins
    plt.bar(bin_centers, bin_acc, width=bar_width, alpha=0.7, label="Accuracy")
    plt.plot(bin_centers, bin_conf, marker="o", label="Confidence")
    plt.ylim(0, 1.05); plt.xlabel("Confidence Bin"); plt.ylabel("Accuracy / Confidence")
    plt.title(f"Calibration Bar Plot ({label})"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → Calibration bars: {save_path}")

    _rows = "\n".join(
        f"| {bin_centers[i]:.2f} | {bin_acc[i]:.4f} | {bin_conf[i]:.4f} |"
        for i in range(n_bins)
    )
    _save_md(save_path, f"""# Calibration Bars — {label} — Data Numerik (TEST SET)

| Confidence Bin Center | Accuracy Aktual | Mean Confidence |
|----------------------|----------------|----------------|
{_rows}
""")


def save_classification_report(
    y_true, y_pred, class_names: List[str], save_path: Path,
    ece: float = float("nan"),
    scenario_num: int = 0,
    scenario_name: str = "",
    scenario_desc: str = "",
) -> Tuple[str, float, float]:
    report      = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    f1_macro    = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    prec_macro  = precision_score(y_true, y_pred, average="macro")
    rec_macro   = recall_score(y_true, y_pred, average="macro")

    with open(save_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write(f"ITIN Ablation Study — Skenario {scenario_num} — Evaluation Results (TEST SET)\n")
        f.write(f"Nama       : {scenario_name}\n")
        f.write(f"Deskripsi  : {scenario_desc}\n")
        f.write("Region     : ink-based OpenCV (Bottom/, k=36)\n")
        f.write("Optimizer  : Adam\n")
        f.write("=" * 70 + "\n\n")
        f.write("Classification Report:\n")
        f.write("-" * 70 + "\n")
        f.write(report)
        f.write("\n" + "-" * 70 + "\n")
        f.write("\nSummary Metrics:\n")
        f.write(f"  - Accuracy:          {accuracy_score(y_true, y_pred):.4f}\n")
        f.write(f"  - F1 (Macro):        {f1_macro:.4f}\n")
        f.write(f"  - F1 (Weighted):     {f1_weighted:.4f}\n")
        f.write(f"  - Precision (Macro): {prec_macro:.4f}\n")
        f.write(f"  - Recall (Macro):    {rec_macro:.4f}\n")
        f.write(f"  - ECE:               {ece:.4f}\n")
        f.write("=" * 70 + "\n")

    print(f"  → Classification report: {save_path}")
    return report, f1_macro, f1_weighted


def save_error_gallery(
    ds, preds, labels, class_names: List[str], out_dir: Path,
    max_samples: int = 16, cols: int = 4, scenario_num: int = 0,
):
    if preds.size == 0:
        print("  [WARN] Tidak ada prediksi untuk error gallery.")
        return

    wrong = [i for i, (p, y) in enumerate(zip(preds, labels)) if p != y]
    if not wrong:
        print("  [INFO] Tidak ada sampel yang salah diklasifikasi.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    saved_paths = []

    for pos in wrong[:max_samples]:
        img_path = ds.samples[pos][0] if not hasattr(ds, "indices") \
                   else ds.dataset.samples[ds.indices[pos]][0]
        img  = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        true_label = class_names[int(labels[pos])]
        pred_label = class_names[int(preds[pos])]
        text = f"True: {true_label} | Pred: {pred_label}"
        bbox = draw.textbbox((0, 0), text, font=font)
        pad  = 4
        draw.rectangle([0, 0, bbox[2] + pad * 2, bbox[3] + pad * 2], fill=(255, 255, 255))
        draw.text((pad, pad), text, fill=(0, 0, 0), font=font)
        out_path = out_dir / f"err_{pos}_{img_path.stem}.png"
        img.save(out_path)
        saved_paths.append(out_path)

    if saved_paths:
        images = [Image.open(p).convert("RGB") for p in saved_paths]
        w, h   = images[0].size
        rows_n = math.ceil(len(images) / cols)
        grid   = Image.new("RGB", (cols * w, rows_n * h), (255, 255, 255))
        for idx, im in enumerate(images):
            grid.paste(im, ((idx % cols) * w, (idx // cols) * h))
        grid.save(out_dir / "error_gallery_grid.png")
        print(f"  → Error gallery: {out_dir}")

        _rows_md = ""
        for _num, _pos in enumerate(wrong[:max_samples], 1):
            _img = ds.samples[_pos][0] if not hasattr(ds, "indices") \
                   else ds.dataset.samples[ds.indices[_pos]][0]
            _true = class_names[int(labels[_pos])]
            _pred = class_names[int(preds[_pos])]
            _rows_md += f"| {_num} | {_img.stem} | {_true} | {_pred} |\n"

        (out_dir / "error_gallery.md").write_text(
            f"""# Error Gallery — Skenario {scenario_num} — TEST SET

## Sampel yang Salah Diklasifikasi ({len(wrong[:max_samples])} dari {len(wrong)} total)
| No | ID Sampel | Label Aktual | Prediksi Model |
|----|-----------|-------------|----------------|
{_rows_md}
> Total kesalahan pada test set: {len(wrong)} sampel.
""",
            encoding="utf-8",
        )


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Training ITIN Ablation Study Skenario 2-5"
    )
    ap.add_argument("--scenario", type=int, required=True, choices=[2, 3, 4, 5],
                    help="Nomor skenario ablation: 2 (+VA), 3 (+2Stage), 4 (+DualBranch), 5 (+Residual+SumAttn)")
    ap.add_argument("--dataset_dir", type=str, default="./Dataset")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="Learning rate Adam (default: 1e-3, sesuai paper Zhu)")
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--max_len", type=int, default=100)
    ap.add_argument("--m_regions", type=int, default=36,
                    help="Jumlah region (default: 36 sesuai ink-based Bottom/)")
    ap.add_argument("--img_dim", type=int, default=2048)
    ap.add_argument("--num_classes", type=int, default=2)
    ap.add_argument("--lam", type=float, default=0.2,
                    help="Bobot lambda untuk F1 dalam feature-level fusion")
    ap.add_argument("--k_proj", type=int, default=256)
    ap.add_argument("--w_img", type=float, default=0.7,
                    help="Bobot branch image pada dual-branch (Skenario 4)")
    ap.add_argument("--w_txt", type=float, default=0.3,
                    help="Bobot branch text pada dual-branch (Skenario 4)")
    ap.add_argument("--va_proj_dim", type=int, default=64,
                    help="Dimensi proyeksi VA (Skenario 2)")
    ap.add_argument("--freeze_bert", action="store_true", default=True)
    ap.add_argument("--no_freeze_bert", dest="freeze_bert", action="store_false")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--val_ratio", type=float, default=0.111)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no_amp", dest="amp", action="store_false")
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--region_source", type=str, default="inkbbox",
                    choices=["inkbbox", "fasterrcnn"],
                    help="Sumber region: 'inkbbox' = Bottom/ (default), 'fasterrcnn' = Bottom_Baseline/")
    ap.add_argument("--error_gallery_max", type=int, default=16)
    ap.add_argument("--error_gallery_cols", type=int, default=4)
    args = ap.parse_args()

    skenario     = args.scenario
    scenario_name = SCENARIO_NAMES[skenario]
    scenario_desc = SCENARIO_DESC[skenario]
    flags         = SCENARIO_FLAGS[skenario]
    tag           = f"{skenario} {scenario_name}"

    # -------------------------
    # Header
    # -------------------------
    print("=" * 60)
    print(f"[ABLATION] Skenario {skenario} — train_itin_ablation.py")
    print(f"[ABLATION] Nama       : {scenario_name}")
    print(f"[ABLATION] Deskripsi  : {scenario_desc}")
    print(f"[ABLATION] use_va              = {flags['use_va']}")
    print(f"[ABLATION] use_two_stage       = {flags['use_two_stage']}")
    print(f"[ABLATION] use_dual_branch     = {flags['use_dual_branch']}")
    print(f"[ABLATION] use_residual_summary= {flags['use_residual_summary']}")
    print(f"[ABLATION] m_regions           = {args.m_regions}")
    print(f"[ABLATION] Optimizer           : Adam")
    print(f"[ABLATION] Evaluasi            : Final eval pada TEST SET")
    print("=" * 60)

    print_gpu_info()
    torch.manual_seed(args.seed)

    dataset_root = Path(args.dataset_dir).resolve()
    print(f"\nDataset directory: {dataset_root}")

    if args.region_source == "inkbbox":
        bottom_dir = dataset_root / "Bottom"
        print(f"[ABLATION] Region source : ink-based OpenCV → {bottom_dir}")
    else:
        bottom_dir = dataset_root / "Bottom_Baseline"
        print(f"[ABLATION] Region source : Faster R-CNN ResNet101 → {bottom_dir}")

    va_dir = dataset_root / "VA" if flags["use_va"] else None

    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
        print("[INFO] CPU mode (lebih lambat)")
        if args.amp:
            print("[INFO] AMP dinonaktifkan pada CPU")
            args.amp = False

    # -------------------------
    # Dataset
    # -------------------------
    print("\nMemuat dataset train...")
    full = EmotionMultimodalDatasetAblation(
        dataset_root=dataset_root,
        split="train",
        max_len=args.max_len,
        m_regions=args.m_regions,
        img_dim=args.img_dim,
        bottom_dir=bottom_dir,
        use_va=flags["use_va"],
        va_dir=va_dir,
    )
    print(f"Dataset train: {len(full)} sampel, {len(full.classes)} kelas: {full.classes}")

    print("\nMemuat dataset test (untuk evaluasi akhir)...")
    test_ds = EmotionMultimodalDatasetAblation(
        dataset_root=dataset_root,
        split="test",
        max_len=args.max_len,
        m_regions=args.m_regions,
        img_dim=args.img_dim,
        bottom_dir=bottom_dir,
        use_va=flags["use_va"],
        va_dir=va_dir,
    )
    print(f"Dataset test : {len(test_ds)} sampel")

    n_val   = int(len(full) * args.val_ratio)
    n_train = len(full) - n_val
    train_ds, val_ds = random_split(
        full, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"\nSplit train/val: {n_train} train, {n_val} validation")
    print(f"[VERIFIED] Final evaluation akan dilakukan pada TEST SET (n={len(test_ds)})")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True, collate_fn=collate_fn,
                              persistent_workers=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True, collate_fn=collate_fn,
                              persistent_workers=True)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=True, collate_fn=collate_fn,
                              persistent_workers=True)

    # -------------------------
    # Model
    # -------------------------
    print("\nMemuat BERT model...")
    bert = BertModel.from_pretrained("bert-base-uncased")
    print("Memuat ResNet18 model...")
    resnet18 = torchvision.models.resnet18(weights="DEFAULT")

    cfg = AblationConfig(
        img_dim=args.img_dim,
        embed_size=1024,
        max_len=args.max_len,
        num_classes=args.num_classes,
        freeze_bert=args.freeze_bert,
        dropout=args.dropout,
        lam=args.lam,
        k_proj=args.k_proj,
        w_img=args.w_img,
        w_txt=args.w_txt,
        va_proj_dim=args.va_proj_dim,
        **flags,
    )
    model = ITINAblationClassifier(cfg, bert=bert, resnet18=resnet18).to(device)
    print(f"ITIN Ablation model (Skenario {skenario}) siap!")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in model.parameters())
    print(f"Parameter: {trainable:,} trainable / {total_p:,} total")

    # -------------------------
    # Loss, Optimizer, Scheduler
    # Adam (sesuai paper Zhu §IV.B) — konsisten dengan Skenario 1
    # -------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    scaler    = torch.cuda.amp.GradScaler(enabled=args.amp)

    ckpt_dir  = dataset_root / "Checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"itin_s{skenario}_best.pt"

    results_dir = dataset_root / f"Results_Skenario_{skenario}"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nCheckpoint: {best_path}")
    print(f"Results   : {results_dir}")
    print(f"AMP       : {args.amp}")
    print(f"\n[ABLATION] Best checkpoint dipilih berdasarkan VAL ACC.")
    print("[ABLATION] Test set hanya digunakan untuk evaluasi akhir (held-out).")

    print("\n" + "=" * 60)
    print(f"Mulai training Skenario {skenario}: {scenario_name}...")
    print("=" * 60 + "\n")

    history  = {"train_loss": [], "val_acc": []}
    best_val = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, criterion, device,
            amp=args.amp, max_grad_norm=args.max_grad_norm,
        )
        val_acc = evaluate(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        if device.type == "cuda":
            alloc = torch.cuda.memory_allocated() / 1024**3
            resv  = torch.cuda.memory_reserved()  / 1024**3
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f}"
                f" | val_acc={val_acc:.4f} | lr={current_lr:.6f}"
                f" | GPU: {alloc:.2f}/{resv:.2f} GB"
            )
        else:
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f}"
                  f" | val_acc={val_acc:.4f} | lr={current_lr:.6f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save({
                "cfg":        cfg.__dict__,
                "classes":    full.classes,
                "state_dict": model.state_dict(),
                "skenario":   f"Skenario {skenario} {scenario_name}",
                "flags":      flags,
            }, best_path)
            print(f"  ★ Checkpoint tersimpan -> {best_path} (val_acc={best_val:.4f})")

    print("\n" + "=" * 60)
    print(f"Training selesai! Best val acc: {best_val:.4f}")
    print(f"Checkpoint: {best_path}")
    print("=" * 60)

    # =========================================
    # Evaluasi akhir — TEST SET
    # =========================================
    print("\n" + "=" * 60)
    print("Memuat best checkpoint untuk evaluasi akhir pada TEST SET...")
    print("=" * 60)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    class_names = checkpoint["classes"]

    print("\n1. Generating training curves...")
    plot_training_curves(history, results_dir / "training_curves.png", tag=tag)

    print("\n2. Running full evaluation pada TEST SET...")
    final_acc, all_preds, all_labels, all_probs = evaluate_full(model, test_loader, device)
    print(f"   Final TEST Accuracy: {final_acc:.4f}")
    print(f"[VERIFIED] Evaluasi dilakukan pada TEST SET (n={len(test_ds)})")

    print("\n3. Generating confusion matrix...")
    plot_confusion_matrix(all_labels, all_preds, class_names,
                          results_dir / "confusion_matrix.png", tag=tag)

    ece = compute_ece(all_probs, all_labels, n_bins=10)
    print(f"   ECE (Test Set): {ece:.4f}")

    print("\n4. Generating classification report...")
    report, f1_macro, f1_weighted = save_classification_report(
        all_labels, all_preds, class_names,
        results_dir / "classification_report.txt",
        ece=ece,
        scenario_num=skenario,
        scenario_name=scenario_name,
        scenario_desc=scenario_desc,
    )

    print("\n5. Generating ROC and PR curves...")
    plot_roc_curve(all_labels, all_probs, class_names, results_dir / "roc_curve.png", tag=tag)
    plot_pr_curve(all_labels, all_probs, class_names,  results_dir / "pr_curve.png",  tag=tag)

    print("\n6. Generating per-class metrics chart...")
    plot_per_class_metrics(all_labels, all_preds, class_names,
                           results_dir / "per_class_metrics.png", tag=tag)

    print("\n6.5 Generating calibration curves...")
    plot_calibration_curve(all_probs, all_labels, results_dir / "calibration_curve.png",
                           n_bins=10, tag=tag)
    plot_calibration_bars(all_probs, all_labels, results_dir / "calibration_bars.png",
                          n_bins=10, tag=tag)

    print("\n7. Generating error gallery (test set)...")
    save_error_gallery(
        test_ds, all_preds, all_labels, class_names,
        results_dir / "error_gallery",
        max_samples=args.error_gallery_max,
        cols=args.error_gallery_cols,
        scenario_num=skenario,
    )

    # -------------------------
    # Ringkasan akhir
    # -------------------------
    print("\n" + "=" * 60)
    print(f"FINAL RESULTS — SKENARIO {skenario}: {scenario_name} (TEST SET)")
    print("=" * 60)
    print(f"\n  Accuracy:         {final_acc:.4f}")
    print(f"  F1 (Macro):       {f1_macro:.4f}")
    print(f"  F1 (Weighted):    {f1_weighted:.4f}")
    print(f"  ECE:              {ece:.4f}")
    print(f"\n  Classes: {class_names}")
    print("\n" + "-" * 60)
    print("Classification Report:")
    print("-" * 60)
    print(report)
    print("=" * 60)
    print(f"\nSemua output disimpan di: {results_dir}")
    print("  - training_curves.png/.md")
    print("  - confusion_matrix.png/.md")
    print("  - classification_report.txt")
    print("  - roc_curve.png/.md")
    print("  - pr_curve.png/.md")
    print("  - per_class_metrics.png/.md")
    print("  - calibration_curve.png/.md")
    print("  - calibration_bars.png/.md")
    print("  - error_gallery/error_gallery_grid.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
