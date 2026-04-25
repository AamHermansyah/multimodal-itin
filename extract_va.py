"""
extract_va.py
Precompute valence-arousal (VA) features for texts using a pretrained VA regressor.

Expected dataset layout:
./Dataset
  /Texts
    Emotion_Train.csv
    Emotion_Test.csv
  /Checkpoints
    /va_regressor   <- output from train_va_regressor.py

Outputs:
./Dataset/VA
  va_train.csv
  va_test.csv
  va_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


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
# CSV helpers (aligned with train_itin.py)
# -------------------------

def _pick_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    cols_lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def load_text_entries(csv_path: Path) -> List[Tuple[str, str]]:
    """
    Returns list of (key, text) from CSV.
    Tries to detect header, otherwise uses positional indexing:
      col0=filename, col2=english_text, col1=original_text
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
        text_col = _pick_col(cols, ["text", "caption", "comment", "sentence", "english", "en", "description"])
        if file_col is None or text_col is None:
            raise ValueError(f"CSV {csv_path} must contain filename/id and text columns. Found: {cols}")
    else:
        df = pd.read_csv(csv_path, header=None)
        num_cols = len(df.columns)
        if num_cols < 2:
            raise ValueError(f"CSV {csv_path} has insufficient columns ({num_cols})")
        file_col = 0
        text_col = 2 if num_cols >= 3 else 1

    entries: List[Tuple[str, str]] = []
    for _, row in df.iterrows():
        key = str(row[file_col])
        txt = "" if pd.isna(row[text_col]) else str(row[text_col])
        entries.append((Path(key).stem, txt))
    return entries


# -------------------------
# VA prediction
# -------------------------

def load_label_scale(model_dir: Path) -> Optional[Dict]:
    scale_path = model_dir / "label_scale.json"
    if scale_path.exists():
        with open(scale_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def denormalize(preds: np.ndarray, label_scale: Dict) -> np.ndarray:
    vmin = label_scale["valence"]["min"]
    vmax = label_scale["valence"]["max"]
    amin = label_scale["arousal"]["min"]
    amax = label_scale["arousal"]["max"]
    preds = preds.copy()
    preds[:, 0] = preds[:, 0] * (vmax - vmin) + vmin
    preds[:, 1] = preds[:, 1] * (amax - amin) + amin
    return preds


@torch.no_grad()
def predict_va_batch(
    texts: List[str],
    tokenizer,
    model,
    device,
    max_len: int,
) -> np.ndarray:
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    outputs = model(**enc)
    preds = outputs.logits.detach().cpu().numpy()
    return preds


def process_split(
    entries: List[Tuple[str, str]],
    tokenizer,
    model,
    device,
    max_len: int,
    batch_size: int,
    label_scale: Optional[Dict],
) -> pd.DataFrame:
    keys = [k for k, _ in entries]
    texts = [t for _, t in entries]

    preds_all = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        preds = predict_va_batch(batch_texts, tokenizer, model, device, max_len)
        preds_all.append(preds)

    preds_all = np.vstack(preds_all) if preds_all else np.zeros((0, 2), dtype=np.float32)
    if label_scale is not None and preds_all.size > 0:
        preds_all = denormalize(preds_all, label_scale)

    df = pd.DataFrame({
        "id": keys,
        "valence": preds_all[:, 0] if preds_all.size else [],
        "arousal": preds_all[:, 1] if preds_all.size else [],
    })
    return df


def plot_va_distributions(df_train: pd.DataFrame, df_test: pd.DataFrame, out_dir: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] matplotlib not available for plotting: {e}")
        return

    # Valence histogram
    plt.figure(figsize=(6, 4))
    if not df_train.empty:
        plt.hist(df_train["valence"], bins=30, alpha=0.6, label="train")
    if not df_test.empty:
        plt.hist(df_test["valence"], bins=30, alpha=0.6, label="test")
    plt.xlabel("Valence")
    plt.ylabel("Count")
    plt.title("Valence Distribution")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "valence_distribution.png", dpi=150)
    plt.close()

    # MD: Valence distribution
    try:
        _all_v = pd.concat([df_train[["valence"]], df_test[["valence"]]], ignore_index=True) if not (df_train.empty and df_test.empty) else pd.DataFrame({"valence": [0, 1]})
        _v_min = float(_all_v["valence"].min())
        _v_max = float(_all_v["valence"].max())
        _bins_v = np.linspace(_v_min, _v_max, 31)
        _hist_tr_v = np.histogram(df_train["valence"], bins=_bins_v)[0] if not df_train.empty else np.zeros(30, dtype=int)
        _hist_te_v = np.histogram(df_test["valence"], bins=_bins_v)[0] if not df_test.empty else np.zeros(30, dtype=int)
        _rows_v = "\n".join(
            f"| {_bins_v[i]:.3f}–{_bins_v[i+1]:.3f} | {_hist_tr_v[i]} | {_hist_te_v[i]} |"
            for i in range(30)
        )
        _tr_vstats = f"| Train | {df_train['valence'].min():.4f} | {df_train['valence'].max():.4f} | {df_train['valence'].mean():.4f} | {df_train['valence'].std():.4f} | {df_train['valence'].median():.4f} |" if not df_train.empty else "| Train | — | — | — | — | — |"
        _te_vstats = f"| Test  | {df_test['valence'].min():.4f} | {df_test['valence'].max():.4f} | {df_test['valence'].mean():.4f} | {df_test['valence'].std():.4f} | {df_test['valence'].median():.4f} |" if not df_test.empty else "| Test  | — | — | — | — | — |"
        (out_dir / "valence_distribution.md").write_text(f"""# Valence Distribution — Data Numerik

## Histogram Bin (30 bins)
| Rentang Valence | Frekuensi Train | Frekuensi Test |
|----------------|----------------|----------------|
{_rows_v}

## Statistik Ringkasan
| Split | Min | Max | Mean | Std | Median |
|-------|-----|-----|------|-----|--------|
{_tr_vstats}
{_te_vstats}
""", encoding="utf-8")
        print(f"  → Tabel MD disimpan: {out_dir / 'valence_distribution.md'}")
    except Exception as _e:
        print(f"[WARN] Gagal menyimpan valence_distribution.md: {_e}")

    # Arousal histogram
    plt.figure(figsize=(6, 4))
    if not df_train.empty:
        plt.hist(df_train["arousal"], bins=30, alpha=0.6, label="train")
    if not df_test.empty:
        plt.hist(df_test["arousal"], bins=30, alpha=0.6, label="test")
    plt.xlabel("Arousal")
    plt.ylabel("Count")
    plt.title("Arousal Distribution")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "arousal_distribution.png", dpi=150)
    plt.close()

    # MD: Arousal distribution
    try:
        _all_a = pd.concat([df_train[["arousal"]], df_test[["arousal"]]], ignore_index=True) if not (df_train.empty and df_test.empty) else pd.DataFrame({"arousal": [0, 1]})
        _a_min = float(_all_a["arousal"].min())
        _a_max = float(_all_a["arousal"].max())
        _bins_a = np.linspace(_a_min, _a_max, 31)
        _hist_tr_a = np.histogram(df_train["arousal"], bins=_bins_a)[0] if not df_train.empty else np.zeros(30, dtype=int)
        _hist_te_a = np.histogram(df_test["arousal"], bins=_bins_a)[0] if not df_test.empty else np.zeros(30, dtype=int)
        _rows_a = "\n".join(
            f"| {_bins_a[i]:.3f}–{_bins_a[i+1]:.3f} | {_hist_tr_a[i]} | {_hist_te_a[i]} |"
            for i in range(30)
        )
        _tr_astats = f"| Train | {df_train['arousal'].min():.4f} | {df_train['arousal'].max():.4f} | {df_train['arousal'].mean():.4f} | {df_train['arousal'].std():.4f} | {df_train['arousal'].median():.4f} |" if not df_train.empty else "| Train | — | — | — | — | — |"
        _te_astats = f"| Test  | {df_test['arousal'].min():.4f} | {df_test['arousal'].max():.4f} | {df_test['arousal'].mean():.4f} | {df_test['arousal'].std():.4f} | {df_test['arousal'].median():.4f} |" if not df_test.empty else "| Test  | — | — | — | — | — |"
        (out_dir / "arousal_distribution.md").write_text(f"""# Arousal Distribution — Data Numerik

## Histogram Bin (30 bins)
| Rentang Arousal | Frekuensi Train | Frekuensi Test |
|----------------|----------------|----------------|
{_rows_a}

## Statistik Ringkasan
| Split | Min | Max | Mean | Std | Median |
|-------|-----|-----|------|-----|--------|
{_tr_astats}
{_te_astats}
""", encoding="utf-8")
        print(f"  → Tabel MD disimpan: {out_dir / 'arousal_distribution.md'}")
    except Exception as _e:
        print(f"[WARN] Gagal menyimpan arousal_distribution.md: {_e}")

    # Joint VA scatter
    plt.figure(figsize=(6, 5))
    if not df_train.empty:
        plt.scatter(df_train["valence"], df_train["arousal"], s=12, alpha=0.5, label="train")
    if not df_test.empty:
        plt.scatter(df_test["valence"], df_test["arousal"], s=12, alpha=0.5, label="test")
    plt.xlabel("Valence")
    plt.ylabel("Arousal")
    plt.title("Joint VA Distribution")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "va_joint_distribution.png", dpi=150)
    plt.close()

    # MD: Joint VA distribution
    try:
        _corr_tr = df_train[["valence", "arousal"]].corr().iloc[0, 1] if not df_train.empty and len(df_train) > 1 else float("nan")
        _corr_te = df_test[["valence", "arousal"]].corr().iloc[0, 1] if not df_test.empty and len(df_test) > 1 else float("nan")
        _tr_jstats = f"| Train | {len(df_train)} | {df_train['valence'].mean():.4f} | {df_train['valence'].std():.4f} | {df_train['arousal'].mean():.4f} | {df_train['arousal'].std():.4f} | {_corr_tr:.4f} |" if not df_train.empty else "| Train | 0 | — | — | — | — | — |"
        _te_jstats = f"| Test  | {len(df_test)} | {df_test['valence'].mean():.4f} | {df_test['valence'].std():.4f} | {df_test['arousal'].mean():.4f} | {df_test['arousal'].std():.4f} | {_corr_te:.4f} |" if not df_test.empty else "| Test  | 0 | — | — | — | — | — |"
        (out_dir / "va_joint_distribution.md").write_text(f"""# Joint VA Distribution — Data Numerik

## Statistik per Split
| Split | N | Mean Valence | Std Valence | Mean Arousal | Std Arousal | Corr(V,A) |
|-------|---|-------------|------------|-------------|------------|----------|
{_tr_jstats}
{_te_jstats}

> Corr(V,A) = Pearson correlation antara Valence dan Arousal dalam split tersebut.
""", encoding="utf-8")
        print(f"  → Tabel MD disimpan: {out_dir / 'va_joint_distribution.md'}")
    except Exception as _e:
        print(f"[WARN] Gagal menyimpan va_joint_distribution.md: {_e}")

    # Density contour (publication-style)
    try:
        import seaborn as sns
        all_df = pd.concat([df_train, df_test], ignore_index=True)
        if not all_df.empty:
            plt.figure(figsize=(6, 5))
            sns.kdeplot(
                data=all_df,
                x="valence",
                y="arousal",
                fill=True,
                levels=10,
                thresh=0.05,
                cmap="mako"
            )
            plt.xlabel("Valence")
            plt.ylabel("Arousal")
            plt.title("Joint VA Density (Contour)")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(out_dir / "va_joint_density_contour.png", dpi=150)
            plt.close()

            # MD: Joint VA density contour
            try:
                _q = [0.25, 0.50, 0.75]
                _v_q = all_df["valence"].quantile(_q).values
                _a_q = all_df["arousal"].quantile(_q).values
                (out_dir / "va_joint_density_contour.md").write_text(f"""# Joint VA Density Contour — Data Numerik

## Statistik Keseluruhan (Train + Test Gabungan, N={len(all_df)})
| Dimensi | Min | Max | Mean | Std | Q25 | Q50 (Median) | Q75 |
|---------|-----|-----|------|-----|-----|-------------|-----|
| Valence | {all_df['valence'].min():.4f} | {all_df['valence'].max():.4f} | {all_df['valence'].mean():.4f} | {all_df['valence'].std():.4f} | {_v_q[0]:.4f} | {_v_q[1]:.4f} | {_v_q[2]:.4f} |
| Arousal | {all_df['arousal'].min():.4f} | {all_df['arousal'].max():.4f} | {all_df['arousal'].mean():.4f} | {all_df['arousal'].std():.4f} | {_a_q[0]:.4f} | {_a_q[1]:.4f} | {_a_q[2]:.4f} |

> Contour plot memvisualisasikan kepadatan distribusi joint VA.
> Dua puncak kepadatan tinggi: area Valence rendah (Sadness) dan Valence tinggi (Happiness).
> Train: {len(df_train)} sampel | Test: {len(df_test)} sampel
""", encoding="utf-8")
                print(f"  → Tabel MD disimpan: {out_dir / 'va_joint_density_contour.md'}")
            except Exception as _e2:
                print(f"[WARN] Gagal menyimpan va_joint_density_contour.md: {_e2}")
    except Exception as e:
        print(f"[WARN] Failed to generate VA density contour: {e}")


def main():
    ap = argparse.ArgumentParser(description="Extract VA features from texts using VA regressor")
    ap.add_argument("--dataset_dir", type=str, default="./Dataset",
                    help="Dataset root (default: ./Dataset)")
    ap.add_argument("--va_model_dir", type=str, default="./Dataset/Checkpoints/va_regressor",
                    help="VA regressor model directory (default: ./Dataset/Checkpoints/va_regressor)")
    ap.add_argument("--out_dir", type=str, default="./Dataset/VA",
                    help="Output directory (default: ./Dataset/VA)")
    ap.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    ap.add_argument("--max_len", type=int, default=128, help="Max text length (default: 128)")
    ap.add_argument("--device", type=str, default="cuda", help="Device to use (cuda/cpu)")
    args = ap.parse_args()

    print_gpu_info()

    dataset_root = Path(args.dataset_dir).resolve()
    model_dir = Path(args.va_model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_train = dataset_root / "Texts" / "Emotion_Train.csv"
    csv_test = dataset_root / "Texts" / "Emotion_Test.csv"

    if not csv_train.exists() or not csv_test.exists():
        raise FileNotFoundError("Missing Emotion_Train.csv or Emotion_Test.csv under Dataset/Texts")

    if not model_dir.exists():
        raise FileNotFoundError(f"VA model directory not found: {model_dir}")

    # Device
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[INFO] Using CPU")

    # Load model + tokenizer
    print("[INFO] Loading VA regressor model...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device).eval()

    label_scale = load_label_scale(model_dir)
    if label_scale:
        print("[INFO] Detected label_scale.json, will denormalize outputs.")

    # Load entries
    print("[INFO] Reading train/test texts...")
    train_entries = load_text_entries(csv_train)
    test_entries = load_text_entries(csv_test)
    print(f"[INFO] Train entries: {len(train_entries)} | Test entries: {len(test_entries)}")

    # Process
    print("[INFO] Predicting VA for train split...")
    df_train = process_split(
        train_entries, tokenizer, model, device, args.max_len, args.batch_size, label_scale
    )
    print("[INFO] Predicting VA for test split...")
    df_test = process_split(
        test_entries, tokenizer, model, device, args.max_len, args.batch_size, label_scale
    )

    # Save outputs
    train_out = out_dir / "va_train.csv"
    test_out = out_dir / "va_test.csv"
    df_train.to_csv(train_out, index=False)
    df_test.to_csv(test_out, index=False)

    # Summary stats
    if len(df_train) + len(df_test) > 0:
        all_vals = np.vstack([
            df_train[["valence", "arousal"]].values,
            df_test[["valence", "arousal"]].values
        ])
        v_q33, v_q66 = np.quantile(all_vals[:, 0], [0.33, 0.66])
        a_q33, a_q66 = np.quantile(all_vals[:, 1], [0.33, 0.66])
        summary = {
            "valence": {
                "min": float(all_vals[:, 0].min()),
                "max": float(all_vals[:, 0].max()),
                "mean": float(all_vals[:, 0].mean()),
                "std": float(all_vals[:, 0].std()),
                "q33": float(v_q33),
                "q66": float(v_q66),
            },
            "arousal": {
                "min": float(all_vals[:, 1].min()),
                "max": float(all_vals[:, 1].max()),
                "mean": float(all_vals[:, 1].mean()),
                "std": float(all_vals[:, 1].std()),
                "q33": float(a_q33),
                "q66": float(a_q66),
            },
        }
        with open(out_dir / "va_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    # Visualizations
    plot_va_distributions(df_train, df_test, out_dir)

    print("=" * 60)
    print("Done! VA features saved to:", out_dir)
    print("  - va_train.csv")
    print("  - va_test.csv")
    print("  - va_summary.json")
    print("=" * 60)


if __name__ == "__main__":
    main()
