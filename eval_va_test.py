"""
eval_va_test.py
Evaluate saved VA Regressor best checkpoint on the EmoBank TEST split.
Fixes the bug in train_va_regressor.py where final evaluation used val_loader instead of test_loader.

Outputs:
  - Dataset/Checkpoints/va_regressor/va_pred_vs_true_valence.png  (overwrite)
  - Dataset/Checkpoints/va_regressor/va_pred_vs_true_arousal.png  (overwrite)
  - Dataset/Checkpoints/va_regressor/metrics_test.json            (new)
"""

from __future__ import annotations

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding

# ── helpers (copied from train_va_regressor.py) ──────────────────────────────

def pearsonr_np(x, y):
    if x.size < 2: return 0.0
    x_std, y_std = x.std(), y.std()
    if x_std == 0.0 or y_std == 0.0: return 0.0
    return float(np.corrcoef(x, y)[0, 1])

def spearmanr_np(x, y):
    if x.size < 2: return 0.0
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    return pearsonr_np(rx, ry)

def rmse_np(x, y):
    return float(np.sqrt(np.mean((x - y) ** 2)))

def ccc_np(x, y, eps=1e-8):
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x), np.var(y)
    cov = np.mean((x - mx) * (y - my))
    return float((2 * cov) / (vx + vy + (mx - my) ** 2 + eps))

def pick_col(cols, candidates):
    cols_lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        y = batch["labels"].to(device).float()
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds.append(logits.cpu().numpy())
        targets.append(y.cpu().numpy())

    preds   = np.concatenate(preds,   axis=0)
    targets = np.concatenate(targets, axis=0)

    diff = preds - targets
    return {
        "mse_total":        float(np.mean(diff ** 2)),
        "mse_valence":      float(np.mean(diff[:, 0] ** 2)),
        "mse_arousal":      float(np.mean(diff[:, 1] ** 2)),
        "rmse_total":       rmse_np(preds,       targets),
        "rmse_valence":     rmse_np(preds[:, 0], targets[:, 0]),
        "rmse_arousal":     rmse_np(preds[:, 1], targets[:, 1]),
        "pearson_valence":  pearsonr_np(preds[:, 0], targets[:, 0]),
        "pearson_arousal":  pearsonr_np(preds[:, 1], targets[:, 1]),
        "spearman_valence": spearmanr_np(preds[:, 0], targets[:, 0]),
        "spearman_arousal": spearmanr_np(preds[:, 1], targets[:, 1]),
        "ccc_valence":      ccc_np(preds[:, 0], targets[:, 0]),
        "ccc_arousal":      ccc_np(preds[:, 1], targets[:, 1]),
        "n_samples":        len(preds),
        "__preds__":        preds,
        "__targets__":      targets,
    }

def plot_scatter(y_true, y_pred, save_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rmse  = rmse_np(y_true, y_pred)
    corr  = pearsonr_np(y_true, y_pred)
    bias  = float(np.mean(y_pred - y_true))

    plt.figure(figsize=(5, 5))
    plt.scatter(y_true, y_pred, alpha=0.4, s=10)
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    plt.plot([lo, hi], [lo, hi], "r--", linewidth=1)
    plt.xlabel("True")
    plt.ylabel("Pred")
    plt.title(f"{title}\nRMSE={rmse:.4f}  r={corr:.4f}  bias={bias:+.4f}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  → Saved: {save_path}")

    # Save companion .md
    bin_edges = np.linspace(float(y_true.min()), float(y_true.max()), 6)
    rows = ""
    for i in range(len(bin_edges) - 1):
        mask = (y_true >= bin_edges[i]) & (y_true < bin_edges[i + 1])
        if mask.sum() > 0:
            rows += (
                f"| {bin_edges[i]:.2f}–{bin_edges[i+1]:.2f} |"
                f" {int(mask.sum())} |"
                f" {float(y_true[mask].mean()):.4f} |"
                f" {float(y_pred[mask].mean()):.4f} |"
                f" {rmse_np(y_true[mask], y_pred[mask]):.4f} |\n"
            )
    md = Path(save_path).with_suffix(".md")
    md.write_text(f"""# {title} — Data Numerik (TEST SET)

## Metrik Keseluruhan
| Metrik | Nilai |
|--------|-------|
| RMSE | {rmse:.6f} |
| Pearson r | {corr:.6f} |
| Bias (Mean Pred − Mean True) | {bias:.6f} |
| Mean True | {float(y_true.mean()):.6f} |
| Mean Pred | {float(y_pred.mean()):.6f} |
| Std True | {float(y_true.std()):.6f} |
| Std Pred | {float(y_pred.std()):.6f} |
| N Sampel | {len(y_true)} |

## Analisis per Rentang Nilai (5 bins)
| Rentang True | N | Mean True | Mean Pred | RMSE Lokal |
|-------------|---|-----------|-----------|-----------|
{rows}
> Sumber: EmoBank TEST split (bukan validation split).
> Bias positif = model cenderung overestimate. Bias negatif = underestimate.
""", encoding="utf-8")
    print(f"  → Saved: {md}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    CHECKPOINT = Path("./Dataset/Checkpoints/va_regressor")
    MAX_LEN    = 128
    BATCH_SIZE = 32
    DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CSV_URL    = "https://github.com/JULIELab/EmoBank/raw/master/corpus/emobank.csv"

    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT}")

    # ── 1. Load EmoBank TEST split ────────────────────────────────────────────
    print("\n[1] Loading EmoBank test split...")
    test_ds = None

    # Try HuggingFace Hub first
    try:
        ds = load_dataset("emobank")
        print(f"    Available splits: {list(ds.keys())}")
        # Look for test split
        for split_name in ["test"]:
            if split_name in ds:
                test_ds = ds[split_name]
                print(f"    Loaded '{split_name}' split: {len(test_ds)} samples")
                break
    except Exception as e:
        print(f"    Hub load failed: {e}")

    # Fallback: CSV with split column
    if test_ds is None:
        print(f"    Falling back to CSV: {CSV_URL}")
        raw = load_dataset("csv", data_files=CSV_URL, split="train")
        if "split" in raw.column_names:
            test_idx = [i for i, s in enumerate(raw["split"]) if str(s).lower() == "test"]
            test_ds  = raw.select(test_idx)
            print(f"    Loaded test rows from CSV: {len(test_ds)} samples")
        else:
            raise RuntimeError("CSV has no 'split' column — cannot isolate test set.")

    if test_ds is None or len(test_ds) == 0:
        raise RuntimeError("Could not load EmoBank test split.")

    # ── 2. Identify columns ───────────────────────────────────────────────────
    cols     = test_ds.column_names
    text_col = pick_col(cols, ["text", "sentence", "utterance"])
    val_col  = pick_col(cols, ["valence", "val", "v"])
    aro_col  = pick_col(cols, ["arousal", "aro", "a"])
    print(f"    Columns — text: '{text_col}', valence: '{val_col}', arousal: '{aro_col}'")

    # ── 3. Tokenize ───────────────────────────────────────────────────────────
    print("\n[2] Tokenizing test set...")
    tokenizer = AutoTokenizer.from_pretrained(str(CHECKPOINT))

    def tokenize_fn(batch):
        texts  = [str(t) if t is not None else "" for t in batch[text_col]]
        enc    = tokenizer(texts, truncation=True, max_length=MAX_LEN)
        enc["labels"] = [[float(v), float(a)]
                         for v, a in zip(batch[val_col], batch[aro_col])]
        return enc

    test_ds = test_ds.map(tokenize_fn, batched=True, remove_columns=test_ds.column_names)
    test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    collator     = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    test_loader  = torch.utils.data.DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collator, num_workers=0
    )
    print(f"    Test samples: {len(test_ds)}")

    # ── 4. Load model ─────────────────────────────────────────────────────────
    print("\n[3] Loading best model checkpoint...")
    model = AutoModelForSequenceClassification.from_pretrained(str(CHECKPOINT))
    model.config.problem_type = "regression"
    model.to(DEVICE).eval()

    # ── 5. Evaluate on TEST set ───────────────────────────────────────────────
    print("\n[4] Evaluating on TEST set...")
    metrics = evaluate(model, test_loader, DEVICE)
    preds   = metrics.pop("__preds__")
    targets = metrics.pop("__targets__")

    print(f"\n{'='*55}")
    print(f"  TEST SET RESULTS  (n={metrics['n_samples']})")
    print(f"{'='*55}")
    print(f"  MSE   -- Valence: {metrics['mse_valence']:.4f}  |  Arousal: {metrics['mse_arousal']:.4f}  |  Total: {metrics['mse_total']:.4f}")
    print(f"  RMSE  -- Valence: {metrics['rmse_valence']:.4f}  |  Arousal: {metrics['rmse_arousal']:.4f}  |  Total: {metrics['rmse_total']:.4f}")
    print(f"  Pearson  r -- V: {metrics['pearson_valence']:.4f}  |  A: {metrics['pearson_arousal']:.4f}")
    print(f"  Spearman rho -- V: {metrics['spearman_valence']:.4f}  |  A: {metrics['spearman_arousal']:.4f}")
    print(f"  CCC        -- V: {metrics['ccc_valence']:.4f}  |  A: {metrics['ccc_arousal']:.4f}")
    print(f"{'='*55}")

    # ── 6. Save metrics_test.json ─────────────────────────────────────────────
    out_json = CHECKPOINT / "metrics_test.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[5] Metrics saved → {out_json}")

    # ── 7. Overwrite scatter plots ────────────────────────────────────────────
    print("\n[6] Generating scatter plots (test set)...")
    plot_scatter(targets[:, 0], preds[:, 0],
                 CHECKPOINT / "va_pred_vs_true_valence.png",
                 "Valence: Pred vs True (Test Set)")
    plot_scatter(targets[:, 1], preds[:, 1],
                 CHECKPOINT / "va_pred_vs_true_arousal.png",
                 "Arousal: Pred vs True (Test Set)")

    print("\nDone. Update BAB 4 Tabel 4.9 with values from metrics_test.json")


if __name__ == "__main__":
    main()
