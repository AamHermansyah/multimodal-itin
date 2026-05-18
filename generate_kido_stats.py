"""
generate_kido_stats.py
Generate KIDO dataset statistics for BAB 4:
  - Class distribution (train/val/test)
  - Text token length distribution per class
  - Region count per image distribution

Outputs:
  Dataset/Results/kido_stats.md
  Dataset/Results/kido_text_length.png
  Dataset/Results/kido_region_count.png
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from transformers import BertTokenizer


# ---------------------------------------------------------------------------
# Helpers (copied from train_itin.py — no import to avoid side effects)
# ---------------------------------------------------------------------------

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
            raise ValueError(f"CSV {csv_path} must have filename and text columns. Found: {cols}")
    else:
        df = pd.read_csv(csv_path, header=None)
        num_cols = len(df.columns)
        file_col = 0
        text_col = 2 if num_cols >= 3 else 1

    mapping: Dict[str, str] = {}
    for _, row in df.iterrows():
        key = str(row[file_col])
        txt = "" if pd.isna(row[text_col]) else str(row[text_col])
        mapping[key] = txt
        mapping[Path(key).stem] = txt
        mapping[Path(key).name] = txt
    return mapping


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def collect_samples(dataset_root: Path, split: str) -> List[Tuple[str, Path, int, str]]:
    """Return list of (stem, npz_path, class_idx, class_name) for a split."""
    img_root = dataset_root / "Images" / split
    bottom_root = dataset_root / "Bottom" / "Images" / split
    classes = sorted([p.name for p in img_root.iterdir() if p.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    samples = []
    for cls in classes:
        for img_path in (img_root / cls).rglob("*"):
            if img_path.suffix.lower() not in exts:
                continue
            rel = img_path.relative_to(img_root)
            npz_path = (bottom_root / rel).with_suffix(".npz")
            samples.append((img_path.stem, npz_path, class_to_idx[cls], cls))
    return samples


def token_lengths(samples: List[Tuple], text_map: Dict[str, str],
                  tokenizer: BertTokenizer, max_len: int = 100) -> List[int]:
    lengths = []
    for stem, _, _, _ in samples:
        text = text_map.get(stem, "")
        enc = tokenizer(text, padding="max_length", truncation=True,
                        max_length=max_len, return_tensors="pt")
        lengths.append(int(enc["attention_mask"].sum()))
    return lengths


def region_counts(samples: List[Tuple]) -> List[int]:
    counts = []
    for _, npz_path, _, _ in samples:
        if npz_path.exists():
            data = np.load(npz_path)
            counts.append(int(data["features"].shape[0]))
    return counts


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

COLORS = {"Happiness": "#2563EB", "Sadness": "#DC2626"}
ALPHA = 0.75


def hist_by_class(ax, values_by_class: Dict[str, List[int]], bins: int,
                  xlabel: str, title: str) -> None:
    all_vals = [v for vals in values_by_class.values() for v in vals]
    v_min, v_max = min(all_vals), max(all_vals)

    if v_min == v_max:
        # Semua nilai sama — tampilkan sebagai bar chart per kelas
        unique_val = v_min
        x = np.arange(len(values_by_class))
        for i, (cls, vals) in enumerate(values_by_class.items()):
            ax.bar(i, len(vals), color=COLORS.get(cls, "#6B7280"),
                   alpha=ALPHA, label=cls, edgecolor="white", linewidth=0.5)
            ax.text(i, len(vals) + 5, str(len(vals)), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(list(values_by_class.keys()), fontsize=10)
        ax.set_xlabel(f"{xlabel} (all samples = {unique_val})", fontsize=10)
    else:
        bin_edges = np.linspace(v_min, v_max, bins + 1)
        for cls, vals in values_by_class.items():
            ax.hist(vals, bins=bin_edges, alpha=ALPHA,
                    color=COLORS.get(cls, "#6B7280"), label=cls,
                    edgecolor="white", linewidth=0.4)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.legend(fontsize=9)

    ax.set_ylabel("Number of Samples", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    root = Path(__file__).parent
    dataset_root = root / "Dataset"
    results_dir = dataset_root / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    # --- collect samples ---
    train_all = collect_samples(dataset_root, "train")
    test_samples = collect_samples(dataset_root, "test")

    # reproduce val split (seed=42, val_ratio=0.15)
    random.seed(42)
    indices = list(range(len(train_all)))
    random.shuffle(indices)
    n_val = int(len(indices) * 0.15)
    val_idx = set(indices[:n_val])
    train_samples = [s for i, s in enumerate(train_all) if i not in val_idx]
    val_samples = [train_all[i] for i in val_idx]

    # --- load text maps ---
    train_text = load_text_map(dataset_root / "Texts" / "Emotion_Train.csv")
    test_text = load_text_map(dataset_root / "Texts" / "Emotion_Test.csv")

    # --- class distribution ---
    splits = {"Train": train_samples, "Val": val_samples, "Test": test_samples}
    classes = sorted(set(s[3] for s in train_all))

    dist: Dict[str, Dict[str, int]] = {}
    for split_name, slist in splits.items():
        dist[split_name] = {cls: sum(1 for s in slist if s[3] == cls) for cls in classes}
        dist[split_name]["Total"] = len(slist)

    # --- token lengths (train split only for speed) ---
    text_map_all = {**train_text, **test_text}
    tok_by_class: Dict[str, List[int]] = {cls: [] for cls in classes}
    for stem, _, _, cls in train_all:
        text = text_map_all.get(stem, "")
        enc = tokenizer(text, padding="max_length", truncation=True,
                        max_length=100, return_tensors="pt")
        tok_by_class[cls].append(int(enc["attention_mask"].sum()))

    # --- region counts (train split) ---
    reg_by_class: Dict[str, List[int]] = {cls: [] for cls in classes}
    for _, npz_path, _, cls in train_all:
        if npz_path.exists():
            data = np.load(npz_path)
            feats = data["features"]
            zero_rows = int((feats == 0).all(axis=1).sum())
            actual_regions = feats.shape[0] - zero_rows
            reg_by_class[cls].append(actual_regions)

    # -----------------------------------------------------------------------
    # Plot 1: token length histogram — 2 subplot terpisah
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    all_tok = [v for vals in tok_by_class.values() for v in vals]
    bin_edges = np.linspace(min(all_tok), max(all_tok), 21)

    for ax, (cls, vals) in zip(axes, tok_by_class.items()):
        ax.hist(vals, bins=bin_edges, color=COLORS.get(cls, "#6B7280"),
                alpha=0.85, edgecolor="white", linewidth=0.4)
        ax.set_title(cls, fontsize=11, fontweight="bold",
                     color=COLORS.get(cls, "#6B7280"))
        ax.set_xlabel("Token Length (BERT tokenization, max=100)", fontsize=9)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Number of Samples", fontsize=10)
    fig.suptitle("Text Token Length Distribution per Class", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(results_dir / "kido_text_length.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[OK] kido_text_length.png")

    # -----------------------------------------------------------------------
    # Plot 2: region count histogram — 2 subplot terpisah
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    all_reg = [v for vals in reg_by_class.values() for v in vals]
    bin_edges_r = np.arange(min(all_reg), max(all_reg) + 2) - 0.5

    for ax, (cls, vals) in zip(axes, reg_by_class.items()):
        ax.hist(vals, bins=bin_edges_r, color=COLORS.get(cls, "#6B7280"),
                alpha=0.85, edgecolor="white", linewidth=0.4)
        ax.set_title(cls, fontsize=11, fontweight="bold",
                     color=COLORS.get(cls, "#6B7280"))
        ax.set_xlabel("Actual Region Count per Image (after removing padding)", fontsize=9)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Number of Samples", fontsize=10)
    fig.suptitle("Actual Region Count Distribution per Image per Class\n(K=36 with zero-padding for images with fewer than 36 regions)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(results_dir / "kido_region_count.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[OK] kido_region_count.png")

    # -----------------------------------------------------------------------
    # Markdown stats
    # -----------------------------------------------------------------------
    lines = [
        "# Statistik Dataset KIDO\n",
        "## Distribusi Kelas\n",
        "| Split | " + " | ".join(classes) + " | Total |",
        "|---|" + "---|" * (len(classes) + 1),
    ]
    for split_name in ["Train", "Val", "Test"]:
        row = f"| {split_name} | " + " | ".join(str(dist[split_name][c]) for c in classes)
        row += f" | {dist[split_name]['Total']} |"
        lines.append(row)
    lines.append("")

    lines.append("## Statistik Panjang Token Teks (Train Split)\n")
    lines.append("| Kelas | Min | Max | Mean | Median | Std |")
    lines.append("|---|---|---|---|---|---|")
    for cls in classes:
        vals = tok_by_class[cls]
        arr = np.array(vals)
        lines.append(f"| {cls} | {arr.min()} | {arr.max()} | "
                     f"{arr.mean():.1f} | {np.median(arr):.1f} | {arr.std():.1f} |")
    lines.append("")

    lines.append("## Statistik Jumlah Region per Gambar (Train Split)\n")
    lines.append("| Kelas | Min | Max | Mean | Modus |")
    lines.append("|---|---|---|---|---|")
    for cls in classes:
        vals = reg_by_class[cls]
        if vals:
            arr = np.array(vals)
            from scipy import stats as scipy_stats
            modus = int(scipy_stats.mode(arr, keepdims=True).mode[0])
            lines.append(f"| {cls} | {arr.min()} | {arr.max()} | "
                         f"{arr.mean():.1f} | {modus} |")
    lines.append("")

    md_path = results_dir / "kido_stats.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] kido_stats.md")
    print("\nDistribusi Kelas:")
    for split_name, d in dist.items():
        print(f"  {split_name}: {d}")


if __name__ == "__main__":
    main()
