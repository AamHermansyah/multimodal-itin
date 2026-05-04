"""
train_itin_baseline.py
Skenario 1 Baseline — Training ITIN Klasik (Zhu et al., 2022).

Perbedaan dari train_itin.py (Full Model / Skenario 6):
  1. Model     : ITINBaselineClassifier dari itin_model_baseline.py
  2. Detector  : region features dari Bottom_Baseline/ (Faster R-CNN + ResNet101, m=2)
  3. Optimizer : Adam (bukan AdamW) — sesuai paper Zhu §IV.B
  4. VA        : DINONAKTIFKAN
  5. val_ratio : 0.111 default (mendekati split 8:1:1 paper)
  6. Evaluasi  : klasifikasi final dilakukan pada TEST SET (bukan val set)
  7. Output    : Dataset/Results_Baseline/ dan Dataset/Checkpoints/itin_baseline_best.pt

Dataset layout:
  ./Dataset
    /Images/train/<Class>/*.jpg
    /Images/test/<Class>/*.jpg
    /Texts/Emotion_Train.csv, Emotion_Test.csv
    /Bottom_Baseline/Images/train/<Class>/*.npz   ← hasil extract_regions_baseline.py
    /Bottom_Baseline/Images/test/<Class>/*.npz

Jalankan:
  python train_itin_baseline.py --dataset_dir "./Dataset" --epochs 10 --batch_size 16

Referensi: Zhu et al. (2022), Tabel 3.12 BAB 3 (Skenario 1 Baseline)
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

from itin_model_baseline import ITINBaselineConfig, ITINBaselineClassifier


# -------------------------
# MD Table Helper
# -------------------------

def _save_md(path: Path, content: str) -> None:
    md_path = path.with_suffix(".md")
    md_path.write_text(content, encoding="utf-8")
    print(f"  → Tabel MD disimpan: {md_path}")


# -------------------------
# GPU Info
# -------------------------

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
    """
    Mapping: filename (stem/name) -> text.
    Sama dengan train_itin.py, mendukung CSV dengan/tanpa header.
    """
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
            raise ValueError(f"CSV {csv_path} harus memiliki kolom filename dan text. Kolom ditemukan: {cols}")
    else:
        df = pd.read_csv(csv_path, header=None)
        num_cols = len(df.columns)
        print(f"[INFO] CSV tanpa header, {num_cols} kolom terdeteksi")
        file_col = 0
        text_col = 2 if num_cols >= 3 else 1
        print(f"[INFO] Menggunakan kolom {file_col} sebagai filename, kolom {text_col} sebagai text")

    mapping: Dict[str, str] = {}
    for _, row in df.iterrows():
        key = str(row[file_col])
        txt = "" if pd.isna(row[text_col]) else str(row[text_col])
        mapping[key] = txt
        mapping[Path(key).stem] = txt
        mapping[Path(key).name] = txt

    print(f"[INFO] Loaded {len(mapping) // 3} text entries dari {csv_path.name}")
    return mapping


# -------------------------
# Dataset (Baseline: Bottom_Baseline, m_regions=2, tanpa VA)
# -------------------------

class EmotionMultimodalDatasetBaseline(Dataset):
    """
    Dataset multimodal untuk Skenario 1 Baseline.
    Perbedaan dari EmotionMultimodalDataset di train_itin.py:
      - bottom_root: Bottom_Baseline/ (bukan Bottom/)
      - m_regions=2 (bukan k_regions=36)
      - Tanpa VA (selalu 5-tuple)
    """
    def __init__(self, dataset_root: Path, split: str,
                 max_len: int = 100, m_regions: int = 2,
                 img_dim: int = 2048, image_size: int = 224,
                 bottom_dir: Optional[Path] = None):

        self.dataset_root = dataset_root
        self.split = split

        self.img_root = dataset_root / "Images" / split
        # bottom_dir ditentukan dari argumen --region_source di main()
        self.bottom_root = (bottom_dir / "Images" / split) if bottom_dir is not None \
                           else (dataset_root / "Bottom_Baseline" / "Images" / split)
        self.csv_root = dataset_root / "Texts"

        csv_path = self.csv_root / ("Emotion_Train.csv" if split == "train" else "Emotion_Test.csv")
        self.text_map = load_text_map(csv_path)

        self.classes = sorted([p.name for p in self.img_root.iterdir() if p.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.max_len = max_len
        self.m_regions = m_regions
        self.img_dim = img_dim

        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.tf_img = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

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

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, npz_path, label, key = self.samples[idx]

        if not npz_path.exists():
            raise FileNotFoundError(
                f"File region tidak ditemukan: {npz_path}. "
                f"Jalankan extract_regions_baseline.py terlebih dahulu."
            )

        data = np.load(npz_path)
        feats = data["features"]  # [m, img_dim] float16

        # Pad/crop ke m_regions jika perlu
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
        attn_mask = enc["attention_mask"].squeeze(0).to(torch.long)

        return (
            torch.from_numpy(feats),           # [m, img_dim]
            input_ids,                         # [max_len]
            attn_mask,                         # [max_len]
            img_tensor,                        # [3, 224, 224]
            torch.tensor(label, dtype=torch.long),
        )


def collate_fn(batch):
    """Selalu 5-tuple (tanpa VA)."""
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

def train_one_epoch(model, loader, optimizer, scaler, criterion, device, amp=True,
                    max_grad_norm: float = 1.0):
    """
    Training satu epoch dengan gradient clipping untuk mencegah NaN loss.

    Urutan AMP yang benar (PyTorch docs):
      1. autocast forward + loss
      2. scaler.scale(loss).backward()
      3. scaler.unscale_(optimizer)      ← WAJIB sebelum clip_grad_norm_
      4. clip_grad_norm_
      5. scaler.step(optimizer)          ← skip otomatis jika ada inf/nan
      6. scaler.update()

    Tanpa L2-norm pada region features (sesuai baseline spec), magnitudo fitur
    ResNet101 bisa besar dan menyebabkan gradient explosion di AMP (fp16).
    Gradient clipping (max_norm=1.0) mengatasi ini tanpa mengubah arsitektur.
    """
    model.train()
    total_loss = 0.0
    total = 0
    nan_batches = 0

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

        # Deteksi loss NaN/Inf sebelum backward — skip batch ini
        if not torch.isfinite(loss):
            nan_batches += 1
            if nan_batches <= 3:
                print(f"  [WARN] Loss tidak finite ({loss.item():.4f}), batch dilewati.")
            optimizer.zero_grad(set_to_none=True)
            continue

        if amp:
            scaler.scale(loss).backward()
            # Unscale DULU sebelum clip_grad_norm_ (wajib per PyTorch docs)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)   # skip otomatis jika gradien masih inf/nan
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        total_loss += loss.item() * y.size(0)
        total += y.size(0)

    if nan_batches > 0:
        print(f"  [WARN] Total batch dilewati karena NaN/Inf loss: {nan_batches}")

    # Jika semua batch di-skip (total=0), kembalikan nan — bukan 0.0 (misleading)
    if total == 0:
        print("  [ERROR] Semua batch epoch ini di-skip! Cek numerical instability.")
        return float("nan")
    return total_loss / total


@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluasi akurasi sederhana (untuk monitoring val set selama training)."""
    model.eval()
    correct = total = 0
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
    Evaluasi lengkap — mengembalikan prediksi dan label untuk metrik detail.
    Returns: (accuracy, all_preds, all_labels, all_probs)
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    for region, ids, mask, img, y in loader:
        region = region.to(device)
        ids = ids.to(device)
        mask = mask.to(device)
        img = img.to(device)
        y = y.to(device)

        logits = model(region, ids, mask, img)
        pred = torch.argmax(logits, dim=1)
        probs = torch.softmax(logits, dim=1)

        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    accuracy = (all_preds == all_labels).mean()
    return accuracy, all_preds, all_labels, all_probs


# -------------------------
# Plot & Report functions (sama dengan train_itin.py + header "Baseline Skenario 1")
# -------------------------

def plot_training_curves(history: Dict, save_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history["train_loss"], "b-", label="Train Loss", linewidth=2)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].set_title("Training Loss (Baseline)", fontsize=14, fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["val_acc"], "g-", label="Validation Accuracy", linewidth=2)
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy", fontsize=12)
    axes[1].set_title("Validation Accuracy (Baseline)", fontsize=14, fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Training curves: {save_path}")

    _epochs = list(range(1, len(history["train_loss"]) + 1))
    _best_ep = int(np.argmax(history["val_acc"])) + 1
    _rows = "\n".join(
        f"| {e} | {l:.6f} | {a:.6f} |" if math.isfinite(l)
        else f"| {e} | NaN (semua batch di-skip) | {a:.6f} |"
        for e, l, a in zip(_epochs, history["train_loss"], history["val_acc"])
    )
    _loss_first = history['train_loss'][0]
    _loss_last = history['train_loss'][-1]
    _loss_first_str = f"{_loss_first:.6f}" if math.isfinite(_loss_first) else "NaN"
    _loss_last_str = f"{_loss_last:.6f}" if math.isfinite(_loss_last) else "NaN"
    _nan_count = sum(1 for l in history["train_loss"] if not math.isfinite(l))
    _nan_note = f"\n- Epoch dengan NaN loss: {_nan_count} (semua batch di-skip, bobot tidak di-update)" if _nan_count > 0 else ""
    _save_md(save_path, f"""# Training Curves — Baseline Skenario 1 — Data Numerik

| Epoch | Train Loss | Val Accuracy |
|-------|-----------|-------------|
{_rows}

## Ringkasan
- Total epoch: {len(_epochs)}
- Loss awal (epoch 1): {_loss_first_str}
- Loss akhir (epoch {len(_epochs)}): {_loss_last_str}
- Val accuracy terbaik: {max(history['val_acc']):.6f} (epoch {_best_ep})
- Val accuracy akhir: {history['val_acc'][-1]:.6f}{_nan_note}
""")


def plot_confusion_matrix(y_true, y_pred, class_names: List[str], save_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_xlabel("Predicted", fontsize=12)
    axes[0].set_ylabel("Actual", fontsize=12)
    axes[0].set_title("Confusion Matrix — Counts (Baseline)", fontsize=14, fontweight="bold")

    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_xlabel("Predicted", fontsize=12)
    axes[1].set_ylabel("Actual", fontsize=12)
    axes[1].set_title("Confusion Matrix — Normalized (Baseline)", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Confusion matrix: {save_path}")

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
    _save_md(save_path, f"""# Confusion Matrix — Baseline Skenario 1 — Data Numerik

## Matriks Hitungan (Raw Counts) — TEST SET
{_header}
{_sep}
{_rows_count}

Total sampel test: {_total}

## Matriks Normalisasi (Per Baris = Recall per Kelas)
{_header}
{_sep}
{_rows_norm}

## Ringkasan
- Total salah klasifikasi: {_errors} dari {_total} ({_errors / _total * 100:.2f}%)
- Total benar klasifikasi: {_total - _errors} dari {_total} ({(_total - _errors) / _total * 100:.2f}%)
""")


def plot_roc_curve(y_true, y_prob, class_names: List[str], save_path: Path):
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
    plt.title("ROC Curve (Baseline Skenario 1)", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → ROC curve: {save_path}")

    if n_classes == 2:
        _fpr, _tpr, _ = roc_curve(y_true, y_prob[:, 1])
        _roc_auc = auc(_fpr, _tpr)
        _idx = np.linspace(0, len(_fpr) - 1, min(20, len(_fpr)), dtype=int)
        _rows = "\n".join(f"| {_fpr[i]:.4f} | {_tpr[i]:.4f} |" for i in _idx)
        _md = f"""# ROC Curve — Baseline Skenario 1 — Data Numerik

## AUC Score (TEST SET)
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
        _md = f"""# ROC Curve — Baseline Skenario 1 — Data Numerik\n\n## AUC per Kelas (TEST SET)\n| Kelas | AUC |\n|-------|-----|\n{_auc_rows}"""
    _save_md(save_path, _md)


def plot_pr_curve(y_true, y_prob, class_names: List[str], save_path: Path):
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
    plt.title("Precision-Recall Curve (Baseline Skenario 1)", fontsize=14, fontweight="bold")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → PR curve: {save_path}")

    if n_classes == 2:
        _prec, _rec, _ = precision_recall_curve(y_true, y_prob[:, 1])
        _ap = average_precision_score(y_true, y_prob[:, 1])
        _idx = np.linspace(0, len(_prec) - 1, min(20, len(_prec)), dtype=int)
        _rows = "\n".join(f"| {_rec[i]:.4f} | {_prec[i]:.4f} |" for i in _idx)
        _md = f"""# Precision-Recall Curve — Baseline Skenario 1 — Data Numerik

## Average Precision (TEST SET)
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
        _md = f"""# Precision-Recall Curve — Baseline Skenario 1 — Data Numerik\n\n## AP per Kelas (TEST SET)\n| Kelas | AP |\n|-------|----|{_ap_rows}"""
    _save_md(save_path, _md)


def plot_per_class_metrics(y_true, y_pred, class_names: List[str], save_path: Path):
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
    ax.set_title("Per-Class Metrics (Baseline Skenario 1 — TEST SET)", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Per-class metrics: {save_path}")

    _rows = "\n".join(
        f"| {class_names[i]} | {precision[i]:.4f} | {recall[i]:.4f} | {f1[i]:.4f} |"
        for i in range(len(class_names))
    )
    _save_md(save_path, f"""# Per-Class Metrics — Baseline Skenario 1 — Data Numerik (TEST SET)

| Kelas | Precision | Recall | F1-Score |
|-------|-----------|--------|---------|
{_rows}
| **Macro Avg** | {precision.mean():.4f} | {recall.mean():.4f} | {f1.mean():.4f} |
""")


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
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
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_acc, bin_conf = [], []
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        bin_acc.append(acc[mask].mean() if mask.any() else 0.0)
        bin_conf.append(conf[mask].mean() if mask.any() else bin_centers[i])

    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.plot(bin_conf, bin_acc, marker="o")
    plt.xlabel("Confidence", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.title("Calibration Curve (Baseline Skenario 1)", fontsize=14, fontweight="bold")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Calibration curve: {save_path}")

    _rows = "\n".join(f"| {bin_conf[i]:.4f} | {bin_acc[i]:.4f} |" for i in range(n_bins))
    _save_md(save_path, f"""# Calibration Curve — Baseline Skenario 1 — Data Numerik (TEST SET)

| Confidence (Rata-rata Bin) | Accuracy Aktual |
|---------------------------|----------------|
{_rows}
""")


def plot_calibration_bars(probs: np.ndarray, labels: np.ndarray, save_path: Path, n_bins: int = 10):
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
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
    plt.ylim(0, 1.05)
    plt.xlabel("Confidence Bin")
    plt.ylabel("Accuracy / Confidence")
    plt.title("Calibration Bar Plot (Baseline Skenario 1)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Calibration bars: {save_path}")

    _rows = "\n".join(
        f"| {bin_centers[i]:.2f} | {bin_acc[i]:.4f} | {bin_conf[i]:.4f} |"
        for i in range(n_bins)
    )
    _save_md(save_path, f"""# Calibration Bars — Baseline Skenario 1 — Data Numerik (TEST SET)

| Confidence Bin Center | Accuracy Aktual | Mean Confidence |
|----------------------|----------------|----------------|
{_rows}
""")


def save_classification_report(y_true, y_pred, class_names: List[str], save_path: Path,
                               ece: float = float("nan")):
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    precision_macro = precision_score(y_true, y_pred, average="macro")
    recall_macro = recall_score(y_true, y_pred, average="macro")

    with open(save_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("ITIN Baseline Skenario 1 — Evaluation Results (TEST SET)\n")
        f.write("Arsitektur : ITIN Klasik (Zhu et al., 2022)\n")
        f.write("Detector   : Faster R-CNN + ResNet101 FPN (torchvision)\n")
        f.write("Regions    : m=2 (paper Fig. 5)\n")
        f.write("Lambda     : 0.2 (paper Fig. 6)\n")
        f.write("Optimizer  : Adam (paper §IV.B)\n")
        f.write("=" * 70 + "\n\n")
        f.write("Classification Report:\n")
        f.write("-" * 70 + "\n")
        f.write(report)
        f.write("\n" + "-" * 70 + "\n")
        f.write("\nSummary Metrics:\n")
        f.write(f"  - Accuracy:          {accuracy_score(y_true, y_pred):.4f}\n")
        f.write(f"  - F1 (Macro):        {f1_macro:.4f}\n")
        f.write(f"  - F1 (Weighted):     {f1_weighted:.4f}\n")
        f.write(f"  - Precision (Macro): {precision_macro:.4f}\n")
        f.write(f"  - Recall (Macro):    {recall_macro:.4f}\n")
        f.write(f"  - ECE:               {ece:.4f}\n")
        f.write("=" * 70 + "\n")

    print(f"  → Classification report: {save_path}")
    return report, f1_macro, f1_weighted


def save_error_gallery(ds, preds, labels, class_names: List[str], out_dir: Path,
                       max_samples: int = 16, cols: int = 4):
    """
    Gallery sampel yang salah diklasifikasi.
    Mendukung:
      - ds sebagai Subset (memiliki .indices dan .dataset)
      - ds sebagai EmotionMultimodalDatasetBaseline langsung (test_ds)
    """
    if preds.size == 0:
        print("  [WARN] Tidak ada prediksi untuk error gallery.")
        return

    wrong_positions = [i for i, (p, y) in enumerate(zip(preds, labels)) if p != y]
    if not wrong_positions:
        print("  [INFO] Tidak ada sampel yang salah diklasifikasi.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    saved_paths = []

    for pos in wrong_positions[:max_samples]:
        # Dukung Subset (val_ds) dan plain Dataset (test_ds)
        if hasattr(ds, "indices"):
            ds_idx = ds.indices[pos]
            img_path = ds.dataset.samples[ds_idx][0]
        else:
            img_path = ds.samples[pos][0]

        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        true_label = class_names[int(labels[pos])]
        pred_label = class_names[int(preds[pos])]
        text = f"True: {true_label} | Pred: {pred_label}"
        bbox = draw.textbbox((0, 0), text, font=font)
        pad = 4
        draw.rectangle([0, 0, bbox[2] + pad * 2, bbox[3] + pad * 2], fill=(255, 255, 255))
        draw.text((pad, pad), text, fill=(0, 0, 0), font=font)
        out_path = out_dir / f"err_{pos}_{img_path.stem}.png"
        img.save(out_path)
        saved_paths.append(out_path)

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
        print(f"  → Error gallery: {out_dir}")

        _rows_md = ""
        for _num, _pos in enumerate(wrong_positions[:max_samples], 1):
            if hasattr(ds, "indices"):
                _ds_idx = ds.indices[_pos]
                _img_path = ds.dataset.samples[_ds_idx][0]
            else:
                _img_path = ds.samples[_pos][0]
            _true = class_names[int(labels[_pos])]
            _pred = class_names[int(preds[_pos])]
            _rows_md += f"| {_num} | {_img_path.stem} | {_true} | {_pred} |\n"

        (out_dir / "error_gallery.md").write_text(
            f"""# Error Gallery — Baseline Skenario 1 — TEST SET

## Sampel yang Salah Diklasifikasi ({len(wrong_positions[:max_samples])} dari {len(wrong_positions)} total)
| No | ID Sampel | Label Aktual | Prediksi Model |
|----|-----------|-------------|----------------|
{_rows_md}
> Total kesalahan pada test set: {len(wrong_positions)} sampel.
""",
            encoding="utf-8",
        )


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser(
        description="[BASELINE Skenario 1] Training ITIN Klasik (Zhu et al., 2022)"
    )
    ap.add_argument("--dataset_dir", type=str, default="./Dataset",
                    help="Path ke folder dataset (default: ./Dataset)")
    ap.add_argument("--epochs", type=int, default=20,
                    help="Jumlah epoch training (default: 20 untuk ablation study KIDO; "
                         "paper Zhu menggunakan 10 untuk MVSA-Single)")
    ap.add_argument("--batch_size", type=int, default=16,
                    help="Batch size (default: 16)")
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="Learning rate (default: 1e-3, sesuai paper)")
    ap.add_argument("--weight_decay", type=float, default=1e-5,
                    help="Weight decay (default: 1e-5, sesuai paper)")
    ap.add_argument("--max_len", type=int, default=100,
                    help="Panjang maksimum sequence teks (default: 100)")
    ap.add_argument("--m_regions", type=int, default=2,
                    help="Jumlah region per gambar (default: 2, sesuai paper Fig. 5)")
    ap.add_argument("--img_dim", type=int, default=2048,
                    help="Dimensi fitur region (default: 2048 untuk ResNet101)")
    ap.add_argument("--num_classes", type=int, default=2,
                    help="Jumlah kelas emosi (default: 2)")
    ap.add_argument("--lam", type=float, default=0.2,
                    help="Bobot lambda untuk F1 dalam feature-level fusion (default: 0.2, sesuai paper Fig. 6)")
    ap.add_argument("--k_proj", type=int, default=256,
                    help="Dimensi proyeksi affinity matrix (default: 256)")
    ap.add_argument("--freeze_bert", action="store_true", default=True,
                    help="Bekukan bobot BERT (default: True)")
    ap.add_argument("--no_freeze_bert", dest="freeze_bert", action="store_false",
                    help="Latih ulang bobot BERT")
    ap.add_argument("--dropout", type=float, default=0.1,
                    help="Dropout rate (default: 0.1)")
    ap.add_argument("--val_ratio", type=float, default=0.111,
                    help="Rasio validasi dari train set (default: 0.111, mendekati split 8:1:1)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed (default: 42)")
    ap.add_argument("--device", type=str, default="cuda",
                    help="Device: cuda atau cpu (default: cuda)")
    ap.add_argument("--amp", action="store_true", default=True,
                    help="Gunakan automatic mixed precision (default: True)")
    ap.add_argument("--no_amp", dest="amp", action="store_false",
                    help="Nonaktifkan AMP")
    ap.add_argument("--max_grad_norm", type=float, default=1.0,
                    help="Gradient clipping max norm (default: 1.0). "
                         "Mencegah NaN loss akibat unnormalized ResNet101 features di AMP.")
    ap.add_argument("--region_source", type=str, default="fasterrcnn",
                    choices=["fasterrcnn", "inkbbox"],
                    help="Sumber region features: 'fasterrcnn' = Bottom_Baseline/ (default, "
                         "Faster R-CNN ResNet101), 'inkbbox' = Bottom/ (ink-based OpenCV seperti Full Model)")
    ap.add_argument("--error_gallery_max", type=int, default=16,
                    help="Maksimum sampel error untuk gallery (default: 16)")
    ap.add_argument("--error_gallery_cols", type=int, default=4,
                    help="Jumlah kolom error gallery (default: 4)")
    args = ap.parse_args()

    # -------------------------
    # Header baseline
    # -------------------------
    print("=" * 60)
    print("[BASELINE MODE] Skenario 1 — train_itin_baseline.py")
    print("[BASELINE MODE] Arsitektur : ITIN Klasik (Zhu et al., 2022)")
    detector_label = "ink-based OpenCV (Bottom/)" if args.region_source == "inkbbox" \
                     else "Faster R-CNN + ResNet101 FPN (Bottom_Baseline/)"
    print(f"[BASELINE MODE] Detector   : {detector_label}")
    print(f"[BASELINE MODE] m_regions  : {args.m_regions}")
    print(f"[BASELINE MODE] Lambda     : {args.lam}")
    print("[BASELINE MODE] VA features: DINONAKTIFKAN")
    print("[BASELINE MODE] Optimizer  : Adam (bukan AdamW)")
    print("[BASELINE MODE] Evaluasi   : Final eval pada TEST SET")
    print("=" * 60)

    print_gpu_info()
    torch.manual_seed(args.seed)

    dataset_root = Path(args.dataset_dir).resolve()
    print(f"\nDataset directory: {dataset_root}")

    if args.region_source == "inkbbox":
        bottom_dir = dataset_root / "Bottom"
        print(f"[BASELINE] Region source : ink-based OpenCV → {bottom_dir}")
    else:
        bottom_dir = dataset_root / "Bottom_Baseline"
        print(f"[BASELINE] Region source : Faster R-CNN ResNet101 → {bottom_dir}")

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
    # Dataset: train+val dari folder train, test dari folder test
    # -------------------------
    print("\nMemuat dataset train...")
    full = EmotionMultimodalDatasetBaseline(
        dataset_root=dataset_root,
        split="train",
        max_len=args.max_len,
        m_regions=args.m_regions,
        img_dim=args.img_dim,
        bottom_dir=bottom_dir,
    )
    print(f"Dataset train: {len(full)} sampel, {len(full.classes)} kelas: {full.classes}")

    print("\nMemuat dataset test (untuk evaluasi akhir)...")
    test_ds = EmotionMultimodalDatasetBaseline(
        dataset_root=dataset_root,
        split="test",
        max_len=args.max_len,
        m_regions=args.m_regions,
        img_dim=args.img_dim,
        bottom_dir=bottom_dir,
    )
    print(f"Dataset test : {len(test_ds)} sampel")

    # Best checkpoint dipilih berdasarkan val_acc (test set hanya untuk evaluasi akhir)
    n_val = int(len(full) * args.val_ratio)
    n_train = len(full) - n_val
    train_ds, val_ds = random_split(
        full, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed)
    )
    print(f"\nSplit train/val: {n_train} train, {n_val} validation")
    print(f"[VERIFIED] Final evaluation akan dilakukan pada TEST SET (n={len(test_ds)})")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True, collate_fn=collate_fn,
                              persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=True, collate_fn=collate_fn,
                            persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=2, pin_memory=True, collate_fn=collate_fn,
                             persistent_workers=True)

    # -------------------------
    # Model
    # -------------------------
    print("\nMemuat BERT model...")
    bert = BertModel.from_pretrained("bert-base-uncased")
    print("Memuat ResNet18 model...")
    resnet18 = torchvision.models.resnet18(weights="DEFAULT")

    cfg = ITINBaselineConfig(
        img_dim=args.img_dim,
        embed_size=1024,
        max_len=args.max_len,
        num_classes=args.num_classes,
        freeze_bert=args.freeze_bert,
        dropout=args.dropout,
        lam=args.lam,
        k_proj=args.k_proj,
    )
    model = ITINBaselineClassifier(cfg, bert=bert, resnet18=resnet18).to(device)
    print("ITIN Baseline model siap!")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameter: {trainable:,} trainable / {total:,} total")

    # Sanity check: tidak ada va_proj
    assert not hasattr(model, "va_proj") or model.va_proj is None, \
        "[ASSERT] va_proj seharusnya tidak ada di baseline model!"
    print("[VERIFIED] VA projection tidak ada di baseline model.")

    # -------------------------
    # Loss & Optimizer
    # BASELINE: Adam (bukan AdamW) — sesuai paper Zhu §IV.B
    # -------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    # "decreased by a factor of 10 every 10 epochs" — Zhu §IV.B
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    ckpt_dir = dataset_root / "Checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "itin_baseline_best.pt"

    results_dir = dataset_root / "Results_Baseline"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nCheckpoint: {best_path}")
    print(f"Results   : {results_dir}")
    print(f"AMP       : {args.amp}")
    print(f"\n[BASELINE] Best checkpoint dipilih berdasarkan VAL ACC.")
    print("[BASELINE] Test set hanya digunakan untuk evaluasi akhir (held-out).")

    print("\n" + "=" * 60)
    print("Mulai training...")
    print("=" * 60 + "\n")

    history = {"train_loss": [], "val_acc": []}
    best_val = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, criterion, device,
            amp=args.amp, max_grad_norm=args.max_grad_norm
        )
        val_acc = evaluate(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        loss_str = f"{train_loss:.4f}" if math.isfinite(train_loss) else "NaN (semua batch di-skip)"
        if device.type == "cuda":
            alloc = torch.cuda.memory_allocated() / 1024**3
            resv = torch.cuda.memory_reserved() / 1024**3
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={loss_str} | val_acc={val_acc:.4f}"
                  f" | lr={current_lr:.6f} | GPU: {alloc:.2f}/{resv:.2f} GB")
        else:
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={loss_str} | val_acc={val_acc:.4f}"
                  f" | lr={current_lr:.6f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save({
                "cfg": cfg.__dict__,
                "classes": full.classes,
                "state_dict": model.state_dict(),
                "skenario": "Skenario 1 Baseline",
            }, best_path)
            print(f"  ★ Checkpoint tersimpan -> {best_path} (val_acc={best_val:.4f})")

    print("\n" + "=" * 60)
    print("Training selesai!")
    print(f"Best validation accuracy: {best_val:.4f}")
    print(f"Checkpoint: {best_path}")
    print("=" * 60)

    # =========================================
    # Evaluasi akhir — PADA TEST SET (KRITIKAL)
    # =========================================
    print("\n" + "=" * 60)
    print("Memuat best checkpoint untuk evaluasi akhir pada TEST SET...")
    print("=" * 60)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    class_names = checkpoint["classes"]

    print("\n1. Generating training curves...")
    plot_training_curves(history, results_dir / "training_curves.png")

    print("\n2. Running full evaluation pada TEST SET...")
    final_acc, all_preds, all_labels, all_probs = evaluate_full(model, test_loader, device)
    print(f"   Final TEST Accuracy: {final_acc:.4f}")
    print(f"[VERIFIED] Final evaluation done on TEST SET (n={len(test_ds)})")

    print("\n3. Generating confusion matrix...")
    plot_confusion_matrix(all_labels, all_preds, class_names, results_dir / "confusion_matrix.png")

    # Hitung ECE lebih awal agar tersedia untuk classification report
    ece = compute_ece(all_probs, all_labels, n_bins=10)
    print(f"   ECE (Test Set): {ece:.4f}")

    print("\n4. Generating classification report...")
    report, f1_macro, f1_weighted = save_classification_report(
        all_labels, all_preds, class_names, results_dir / "classification_report.txt",
        ece=ece
    )

    print("\n5. Generating ROC and PR curves...")
    plot_roc_curve(all_labels, all_probs, class_names, results_dir / "roc_curve.png")
    plot_pr_curve(all_labels, all_probs, class_names, results_dir / "pr_curve.png")

    print("\n6. Generating per-class metrics chart...")
    plot_per_class_metrics(all_labels, all_preds, class_names, results_dir / "per_class_metrics.png")

    print("\n6.5 Generating calibration curves...")
    plot_calibration_curve(all_probs, all_labels, results_dir / "calibration_curve.png", n_bins=10)
    plot_calibration_bars(all_probs, all_labels, results_dir / "calibration_bars.png", n_bins=10)

    print("\n7. Generating error-case gallery (test set)...")
    save_error_gallery(
        test_ds,
        all_preds,
        all_labels,
        class_names,
        results_dir / "error_gallery",
        max_samples=args.error_gallery_max,
        cols=args.error_gallery_cols,
    )

    # -------------------------
    # Ringkasan akhir
    # -------------------------
    print("\n" + "=" * 60)
    print("FINAL RESULTS SUMMARY — BASELINE SKENARIO 1 (TEST SET)")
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
