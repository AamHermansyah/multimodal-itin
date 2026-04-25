"""
train_va_regressor.py
Train a valence-arousal (VA) regressor on the EmoBank dataset using a transformer.

Usage:
  python train_va_regressor.py --epochs 5 --batch_size 16

Outputs (by default):
  ./Dataset/Checkpoints/va_regressor/
    - config.json, pytorch_model.bin, tokenizer files (HuggingFace format)
    - metrics.json
    - training_history.json
    - label_scale.json (if --normalize_labels)
    - va_regressor.pt (if --save_pt)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from datasets import load_dataset
from datasets.exceptions import DatasetNotFoundError
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)


# -------------------------
# GPU Info (consistent with project style)
# -------------------------

def print_gpu_info() -> None:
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

        torch.backends.cudnn.benchmark = True
        print("\ncuDNN benchmark mode: Enabled")
    else:
        print("\n[WARNING] CUDA is not available! Running on CPU will be slow.")
    print("=" * 60)


# -------------------------
# Helpers
# -------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    cols_lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def pick_split(dataset_dict, names: List[str]):
    for name in names:
        if name in dataset_dict:
            return dataset_dict[name]
    return None


def scale_value(x: float, vmin: float, vmax: float) -> float:
    if vmax <= vmin:
        return 0.0
    return (x - vmin) / (vmax - vmin)


def pearsonr_np(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    x_std = x.std()
    y_std = y.std()
    if x_std == 0.0 or y_std == 0.0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearmanr_np(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    return pearsonr_np(rx, ry)


def rmse_np(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - y) ** 2)))


def ccc_np(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> float:
    mean_x = np.mean(x)
    mean_y = np.mean(y)
    var_x = np.var(x)
    var_y = np.var(y)
    cov = np.mean((x - mean_x) * (y - mean_y))
    denom = var_x + var_y + (mean_x - mean_y) ** 2 + eps
    return float((2 * cov) / denom)


def ccc_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # pred/target: [B, 2]
    losses = []
    for i in range(pred.size(1)):
        p = pred[:, i]
        t = target[:, i]
        mean_p = p.mean()
        mean_t = t.mean()
        var_p = p.var(unbiased=False)
        var_t = t.var(unbiased=False)
        cov = ((p - mean_p) * (t - mean_t)).mean()
        ccc = (2 * cov) / (var_p + var_t + (mean_p - mean_t) ** 2 + eps)
        losses.append(1 - ccc)
    return sum(losses) / len(losses)


def denormalize_array(arr: np.ndarray, label_scale: Optional[Dict]) -> np.ndarray:
    if not label_scale:
        return arr
    out = arr.copy()
    vmin = label_scale["valence"]["min"]
    vmax = label_scale["valence"]["max"]
    amin = label_scale["arousal"]["min"]
    amax = label_scale["arousal"]["max"]
    out[:, 0] = out[:, 0] * (vmax - vmin) + vmin
    out[:, 1] = out[:, 1] * (amax - amin) + amin
    return out


# -------------------------
# Data Preparation
# -------------------------

def prepare_datasets(
    base_model: str,
    max_len: int,
    normalize_labels: bool,
    max_train_samples: Optional[int],
    max_eval_samples: Optional[int],
    seed: int,
    dataset_name: str,
    dataset_csv: Optional[str],
) -> Tuple:
    print("[INFO] Loading EmoBank dataset...")
    dataset = None
    source = "hub"
    try:
        dataset = load_dataset(dataset_name)
        print(f"[INFO] Loaded dataset from Hub: {dataset_name}")
    except DatasetNotFoundError as e:
        if not dataset_csv:
            raise
        print(f"[WARN] Dataset '{dataset_name}' not found on Hub. Falling back to CSV.")
        print(f"[INFO] Loading CSV: {dataset_csv}")
        dataset = load_dataset("csv", data_files=dataset_csv)
        source = "csv"
    except Exception:
        # Re-raise for visibility (auth or network issues)
        raise

    # Pick splits
    if hasattr(dataset, "keys"):
        train_ds = pick_split(dataset, ["train"])
        val_ds = pick_split(dataset, ["validation", "valid", "dev", "development"])
    else:
        train_ds = dataset
        val_ds = None

    if train_ds is None:
        # Fallback to the first available split
        first_key = list(dataset.keys())[0]
        print(f"[WARN] No 'train' split found. Using '{first_key}' as train.")
        train_ds = dataset[first_key]

    # If CSV provides a split column, use it
    if source == "csv" and "split" in train_ds.column_names:
        base_ds = train_ds
        split_col = "split"
        split_vals = base_ds[split_col]
        train_idx = [i for i, s in enumerate(split_vals) if str(s).lower() == "train"]
        val_idx = [i for i, s in enumerate(split_vals) if str(s).lower() in {"dev", "valid", "validation"}]

        if not train_idx:
            print("[WARN] CSV split column has no 'train' rows. Using all as train.")
            train_ds = base_ds
        else:
            train_ds = base_ds.select(train_idx)

        if val_idx:
            val_ds = base_ds.select(val_idx)
        else:
            val_ds = None

    if val_ds is None:
        print("[WARN] No validation split found. Creating a 90/10 split from train.")
        split = train_ds.train_test_split(test_size=0.1, seed=seed)
        train_ds = split["train"]
        val_ds = split["test"]

    # Identify columns
    cols = train_ds.column_names
    text_col = pick_col(cols, ["text", "sentence", "utterance"])
    val_col = pick_col(cols, ["valence", "val", "v"])
    aro_col = pick_col(cols, ["arousal", "aro", "a"])

    if text_col is None or val_col is None or aro_col is None:
        raise ValueError(
            f"Expected columns not found. Columns: {cols}. "
            "Need text, valence, arousal."
        )

    # Subsample if requested
    if max_train_samples is not None and len(train_ds) > max_train_samples:
        train_ds = train_ds.select(range(max_train_samples))
    if max_eval_samples is not None and len(val_ds) > max_eval_samples:
        val_ds = val_ds.select(range(max_eval_samples))

    # Compute label scaling from train split if needed
    label_scale = None
    if normalize_labels:
        v = np.array(train_ds[val_col], dtype=np.float32)
        a = np.array(train_ds[aro_col], dtype=np.float32)
        label_scale = {
            "valence": {"min": float(v.min()), "max": float(v.max())},
            "arousal": {"min": float(a.min()), "max": float(a.max())},
        }
        print(f"[INFO] Label scaling enabled: {label_scale}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)

    def tokenize_fn(batch):
        texts = batch[text_col]
        # Ensure all inputs are valid strings for the tokenizer
        clean_texts = []
        for t in texts:
            if t is None:
                clean_texts.append("")
            elif isinstance(t, float) and np.isnan(t):
                clean_texts.append("")
            else:
                clean_texts.append(str(t))

        enc = tokenizer(clean_texts, truncation=True, max_length=max_len)
        labels = []
        for v, a in zip(batch[val_col], batch[aro_col]):
            v = float(v)
            a = float(a)
            if label_scale is not None:
                v = scale_value(v, label_scale["valence"]["min"], label_scale["valence"]["max"])
                a = scale_value(a, label_scale["arousal"]["min"], label_scale["arousal"]["max"])
            labels.append([v, a])
        enc["labels"] = labels
        return enc

    remove_cols_train = train_ds.column_names
    remove_cols_val = val_ds.column_names
    train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=remove_cols_train)
    val_ds = val_ds.map(tokenize_fn, batched=True, remove_columns=remove_cols_val)

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    return train_ds, val_ds, tokenizer, label_scale


# -------------------------
# Train / Eval
# -------------------------

def train_one_epoch(model, loader, optimizer, scheduler, criterion, device,
                    loss_type: str = "mse", ccc_weight: float = 0.5) -> float:
    model.train()
    total_loss = 0.0
    total = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device).float()

        optimizer.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        if loss_type == "ccc":
            loss = ccc_loss(logits, labels)
        elif loss_type == "ccc_mse":
            loss = (1.0 - ccc_weight) * criterion(logits, labels) + ccc_weight * ccc_loss(logits, labels)
        else:
            loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)
    return total_loss / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, device, return_arrays: bool = False) -> Dict[str, float]:
    model.eval()
    preds = []
    labels = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        y = batch["labels"].to(device).float()

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        preds.append(logits.cpu().numpy())
        labels.append(y.cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    labels = np.concatenate(labels, axis=0)

    diff = preds - labels
    mse_total = float(np.mean(diff ** 2))
    mse_v = float(np.mean(diff[:, 0] ** 2))
    mse_a = float(np.mean(diff[:, 1] ** 2))
    rmse_total = rmse_np(preds, labels)
    rmse_v = rmse_np(preds[:, 0], labels[:, 0])
    rmse_a = rmse_np(preds[:, 1], labels[:, 1])

    pearson_v = pearsonr_np(preds[:, 0], labels[:, 0])
    pearson_a = pearsonr_np(preds[:, 1], labels[:, 1])
    spearman_v = spearmanr_np(preds[:, 0], labels[:, 0])
    spearman_a = spearmanr_np(preds[:, 1], labels[:, 1])
    ccc_v = ccc_np(preds[:, 0], labels[:, 0])
    ccc_a = ccc_np(preds[:, 1], labels[:, 1])

    metrics = {
        "mse_total": mse_total,
        "mse_valence": mse_v,
        "mse_arousal": mse_a,
        "rmse_total": rmse_total,
        "rmse_valence": rmse_v,
        "rmse_arousal": rmse_a,
        "pearson_valence": pearson_v,
        "pearson_arousal": pearson_a,
        "spearman_valence": spearman_v,
        "spearman_arousal": spearman_a,
        "ccc_valence": ccc_v,
        "ccc_arousal": ccc_a,
        "pred_mean_valence": float(np.mean(preds[:, 0])),
        "pred_std_valence": float(np.std(preds[:, 0])),
        "pred_mean_arousal": float(np.mean(preds[:, 1])),
        "pred_std_arousal": float(np.std(preds[:, 1])),
        "true_mean_valence": float(np.mean(labels[:, 0])),
        "true_std_valence": float(np.std(labels[:, 0])),
        "true_mean_arousal": float(np.mean(labels[:, 1])),
        "true_std_arousal": float(np.std(labels[:, 1])),
    }

    if return_arrays:
        metrics["__preds__"] = preds
        metrics["__labels__"] = labels
    return metrics


def plot_pred_vs_true(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(5, 5))
    plt.scatter(y_true, y_pred, alpha=0.4)
    min_v = float(min(y_true.min(), y_pred.min()))
    max_v = float(max(y_true.max(), y_pred.max()))
    plt.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1)
    plt.xlabel("True")
    plt.ylabel("Pred")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    # Save MD table alongside PNG
    try:
        _rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        _bias = float(np.mean(y_pred - y_true))
        _corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else float("nan")
        _bin_edges = np.linspace(float(y_true.min()), float(y_true.max()), 6)
        _rows_bin = ""
        for _i in range(len(_bin_edges) - 1):
            _mask = (y_true >= _bin_edges[_i]) & (y_true < _bin_edges[_i + 1])
            if _mask.sum() > 0:
                _loc_rmse = float(np.sqrt(np.mean((y_true[_mask] - y_pred[_mask]) ** 2)))
                _rows_bin += (
                    f"| {_bin_edges[_i]:.2f}–{_bin_edges[_i+1]:.2f} |"
                    f" {int(_mask.sum())} |"
                    f" {float(y_true[_mask].mean()):.4f} |"
                    f" {float(y_pred[_mask].mean()):.4f} |"
                    f" {_loc_rmse:.4f} |\n"
                )
        save_path.with_suffix(".md").write_text(f"""# {title} — Data Numerik

## Metrik Keseluruhan
| Metrik | Nilai |
|--------|-------|
| RMSE | {_rmse:.6f} |
| Pearson r | {_corr:.6f} |
| Bias (Mean Pred − Mean True) | {_bias:.6f} |
| Mean True | {float(y_true.mean()):.6f} |
| Mean Pred | {float(y_pred.mean()):.6f} |
| Std True | {float(y_true.std()):.6f} |
| Std Pred | {float(y_pred.std()):.6f} |
| N Sampel | {len(y_true)} |

## Analisis per Rentang Nilai (5 bins)
| Rentang True | N | Mean True | Mean Pred | RMSE Lokal |
|-------------|---|-----------|-----------|-----------|
{_rows_bin}
> Bias positif = model cenderung overestimate. Bias negatif = underestimate.
""", encoding="utf-8")
        print(f"  → Tabel MD disimpan: {save_path.with_suffix('.md')}")
    except Exception as _e:
        print(f"[WARN] Gagal menyimpan MD untuk {title}: {_e}")


def plot_training_curves(history: List[Dict], save_path: Path) -> None:
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    train_loss = [h.get("train_loss", None) for h in history]
    val_mse = [h.get("mse_total", None) for h in history]
    ccc_v = [h.get("ccc_valence", None) for h in history]
    ccc_a = [h.get("ccc_arousal", None) for h in history]
    ccc_mean = [
        (cv + ca) / 2.0 if cv is not None and ca is not None else None
        for cv, ca in zip(ccc_v, ccc_a)
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, label="Train Loss")
    axes[0].plot(epochs, val_mse, label="Val MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("VA Training Curves")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, ccc_mean, label="Val CCC (mean)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("CCC")
    axes[1].set_title("VA CCC")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    # Save MD table alongside PNG
    try:
        _md_rows = "\n".join(
            f"| {h['epoch']} | {h.get('train_loss', 0):.6f} | {h.get('mse_total', 0):.6f} |"
            f" {h.get('rmse_total', 0):.6f} | {h.get('ccc_valence', 0):.6f} |"
            f" {h.get('ccc_arousal', 0):.6f} |"
            f" {(h.get('ccc_valence', 0) + h.get('ccc_arousal', 0)) / 2:.6f} |"
            for h in history
        )
        _best_ep = min(history, key=lambda h: h.get('mse_total', float('inf')))
        save_path.with_suffix(".md").write_text(f"""# VA Training Curves — Data Numerik

| Epoch | Train Loss | Val MSE | Val RMSE | CCC Valence | CCC Arousal | CCC Mean |
|-------|-----------|---------|---------|------------|------------|---------|
{_md_rows}

## Ringkasan
- Best epoch (MSE terkecil): {_best_ep['epoch']} (MSE = {_best_ep.get('mse_total', 0):.6f})
- Train loss epoch 1: {history[0].get('train_loss', 0):.6f}
- Train loss epoch terakhir: {history[-1].get('train_loss', 0):.6f}
- CCC Valence terbaik: {max(h.get('ccc_valence', 0) for h in history):.6f}
- CCC Arousal terbaik: {max(h.get('ccc_arousal', 0) for h in history):.6f}
""", encoding="utf-8")
        print(f"  → Tabel MD disimpan: {save_path.with_suffix('.md')}")
    except Exception as _e:
        print(f"[WARN] Gagal menyimpan MD untuk training curves: {_e}")


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser(description="Train VA regressor on EmoBank")
    ap.add_argument("--base_model", type=str, default="roberta-base",
                    help="Base transformer model (default: roberta-base)")
    ap.add_argument("--dataset_name", type=str, default="emobank",
                    help="HuggingFace dataset name (default: emobank)")
    ap.add_argument("--dataset_csv", type=str, default="https://github.com/JULIELab/EmoBank/raw/master/corpus/emobank.csv",
                    help="Fallback CSV path/URL if dataset_name not found")
    ap.add_argument("--output_dir", type=str, default="./Dataset/Checkpoints/va_regressor",
                    help="Output directory for best model (default: ./Dataset/Checkpoints/va_regressor)")
    ap.add_argument("--epochs", type=int, default=5, help="Number of epochs (default: 5)")
    ap.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16)")
    ap.add_argument("--lr", type=float, default=2e-5, help="Learning rate (default: 2e-5)")
    ap.add_argument("--max_len", type=int, default=128, help="Max sequence length (default: 128)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    ap.add_argument("--device", type=str, default="cuda", help="Device to use (cuda/cpu)")
    ap.add_argument("--normalize_labels", action="store_true", default=False,
                    help="Normalize labels to [0,1] using train min/max")
    ap.add_argument("--max_train_samples", type=int, default=None,
                    help="Optional limit on train samples for quick tests")
    ap.add_argument("--max_eval_samples", type=int, default=None,
                    help="Optional limit on eval samples for quick tests")
    ap.add_argument("--save_pt", action="store_true", default=False,
                    help="Also save a .pt state_dict (va_regressor.pt)")
    ap.add_argument("--loss_type", type=str, default="ccc_mse",
                    choices=["mse", "ccc", "ccc_mse"],
                    help="Loss type for VA regression (default: ccc_mse)")
    ap.add_argument("--ccc_weight", type=float, default=0.5,
                    help="Weight for CCC in ccc_mse loss (default: 0.5)")
    args = ap.parse_args()

    print_gpu_info()
    set_seed(args.seed)

    # Device
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[INFO] Using CPU")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output dir: {output_dir}")

    # Data
    train_ds, val_ds, tokenizer, label_scale = prepare_datasets(
        base_model=args.base_model,
        max_len=args.max_len,
        normalize_labels=args.normalize_labels,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
        dataset_name=args.dataset_name,
        dataset_csv=args.dataset_csv,
    )

    print(f"[INFO] Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("Train/val dataset is empty after preprocessing.")

    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=0
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=0
    )

    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=2
    )
    model.config.problem_type = "regression"
    model.to(device)

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    criterion = nn.MSELoss()

    history: List[Dict] = []
    best_mse = float("inf")
    best_epoch = -1
    best_metrics: Dict[str, float] = {}

    print("=" * 60)
    print("Starting training...")
    print("=" * 60)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device,
            loss_type=args.loss_type, ccc_weight=args.ccc_weight
        )
        val_metrics = evaluate(model, val_loader, device)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
        }
        history.append(record)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_mse={val_metrics['mse_total']:.4f} | "
            f"val_ccc_v={val_metrics['ccc_valence']:.4f} | "
            f"val_ccc_a={val_metrics['ccc_arousal']:.4f}"
        )

        if val_metrics["mse_total"] < best_mse:
            best_mse = val_metrics["mse_total"]
            best_epoch = epoch
            best_metrics = dict(val_metrics)
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"  [BEST] Saved model to {output_dir}")

    # Save metrics and history
    metrics_payload = {
        "best_epoch": best_epoch,
        "best_mse_total": best_mse,
        **best_metrics,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Training curves visualization
    try:
        plot_training_curves(history, output_dir / "va_training_curves.png")
    except Exception as e:
        print(f"[WARN] Failed to plot training curves: {e}")

    if label_scale is not None:
        with open(output_dir / "label_scale.json", "w", encoding="utf-8") as f:
            json.dump(label_scale, f, indent=2)

    if args.save_pt:
        # Save best model weights as .pt
        best_model = AutoModelForSequenceClassification.from_pretrained(output_dir)
        torch.save(best_model.state_dict(), output_dir / "va_regressor.pt")

    # Generate pred vs true scatter plots using best model
    try:
        best_model = AutoModelForSequenceClassification.from_pretrained(output_dir).to(device).eval()
        eval_metrics = evaluate(best_model, val_loader, device, return_arrays=True)
        preds = eval_metrics.pop("__preds__", None)
        labels = eval_metrics.pop("__labels__", None)
        if preds is not None and labels is not None:
            preds_dn = denormalize_array(preds, label_scale)
            labels_dn = denormalize_array(labels, label_scale)
            plot_pred_vs_true(
                labels_dn[:, 0], preds_dn[:, 0],
                output_dir / "va_pred_vs_true_valence.png",
                "Valence: Pred vs True"
            )
            plot_pred_vs_true(
                labels_dn[:, 1], preds_dn[:, 1],
                output_dir / "va_pred_vs_true_arousal.png",
                "Arousal: Pred vs True"
            )
            print("  → Saved VA scatter plots (pred vs true)")
    except Exception as e:
        print(f"[WARN] Failed to generate scatter plots: {e}")

    print("=" * 60)
    print("Training complete!")
    print(f"Best epoch: {best_epoch}")
    print(f"Best val MSE: {best_mse:.4f}")
    print(f"Outputs saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
