"""
generate_va_label_dist.py
Generate 8-label VA emotion distribution on KIDO dataset for BAB 4.

Outputs:
  Dataset/Results/va_label_dist.png
  Dataset/Results/va_label_dist.md
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# VA mapping (copied from predict.py — no import to avoid side effects)
# ---------------------------------------------------------------------------

def zscore_value(x: float, mean: float, std: float, eps: float = 1e-8) -> float:
    return (x - mean) / (std + eps)


def quantile_level(x: float, q33: float, q66: float) -> str:
    if x < q33:
        return "low"
    if x > q66:
        return "high"
    return "mid"


def map_va_to_8(valence: float, arousal: float,
                stats: Optional[dict] = None) -> Tuple[str, Optional[dict]]:
    """Map VA to 8-class emotion label using z-score; fallback to quantiles."""
    z_dict = None
    if stats:
        v_stats = stats.get("valence", {})
        a_stats = stats.get("arousal", {})
        v_std = v_stats.get("std")
        a_std = a_stats.get("std")
        v_mean = v_stats.get("mean")
        a_mean = a_stats.get("mean")

        if None not in (v_std, a_std, v_mean, a_mean) and v_std > 1e-6 and a_std > 1e-6:
            z_v = zscore_value(valence, v_mean, v_std)
            z_a = zscore_value(arousal, a_mean, a_std)
            z_dict = {"z_valence": float(z_v), "z_arousal": float(z_a)}

            def level(z: float) -> str:
                if z >= 0.5:
                    return "high"
                if z <= -0.5:
                    return "low"
                return "mid"

            v_level, a_level = level(z_v), level(z_a)
            label = _va_levels_to_label(v_level, a_level)
            if label:
                return label, z_dict

        # Quantile fallback
        v_q33, v_q66 = v_stats.get("q33"), v_stats.get("q66")
        a_q33, a_q66 = a_stats.get("q33"), a_stats.get("q66")
        if None not in (v_q33, v_q66, a_q33, a_q66):
            v_level = quantile_level(valence, v_q33, v_q66)
            a_level = quantile_level(arousal, a_q33, a_q66)
            label = _va_levels_to_label(v_level, a_level)
            if label:
                return label, z_dict

    return ("Happy" if valence >= 0 else "Sad"), z_dict


def _va_levels_to_label(v_level: str, a_level: str) -> Optional[str]:
    mapping = {
        ("high", "high"): "Excited",
        ("high", "mid"):  "Happy",
        ("high", "low"):  "Relaxed",
        ("mid",  "high"): "Angry",
        ("mid",  "low"):  "Calm",
        ("low",  "high"): "Tense",
        ("low",  "mid"):  "Sad",
        ("low",  "low"):  "Depressed",
    }
    return mapping.get((v_level, a_level))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LABEL_ORDER = ["Excited", "Happy", "Calm", "Relaxed", "Angry", "Tense", "Depressed", "Sad"]
CLASS_COLORS = {"Happiness": "#2563EB", "Sadness": "#DC2626"}


def build_class_map(dataset_root: Path, split: str) -> Dict[str, str]:
    """Return {stem: class_name} from folder structure."""
    img_root = dataset_root / "Images" / split
    cls_map: Dict[str, str] = {}
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    for cls_dir in img_root.iterdir():
        if not cls_dir.is_dir():
            continue
        for img in cls_dir.rglob("*"):
            if img.suffix.lower() in exts:
                cls_map[img.stem] = cls_dir.name
    return cls_map


def compute_label_dist(
    va_csv: Path,
    class_map: Dict[str, str],
    stats: dict,
) -> Dict[str, Dict[str, int]]:
    """Return {class_name: {label: count}}."""
    df = pd.read_csv(va_csv)
    classes = sorted(set(class_map.values()))
    dist: Dict[str, Dict[str, int]] = {cls: {lbl: 0 for lbl in LABEL_ORDER} for cls in classes}

    for _, row in df.iterrows():
        stem = Path(str(row.iloc[0])).stem
        cls = class_map.get(stem)
        if cls is None:
            continue
        label, _ = map_va_to_8(float(row["valence"]), float(row["arousal"]), stats)
        if label in dist[cls]:
            dist[cls][label] += 1
    return dist


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    root = Path(__file__).parent
    dataset_root = root / "Dataset"
    results_dir = dataset_root / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load VA summary stats
    stats_path = dataset_root / "VA" / "va_summary.json"
    with open(stats_path, encoding="utf-8") as f:
        stats = json.load(f)

    # Build class maps
    train_cls = build_class_map(dataset_root, "train")
    test_cls = build_class_map(dataset_root, "test")
    all_cls = {**train_cls, **test_cls}

    # Compute distributions
    train_dist = compute_label_dist(dataset_root / "VA" / "va_train.csv", train_cls, stats)
    test_dist  = compute_label_dist(dataset_root / "VA" / "va_test.csv",  test_cls,  stats)

    # Combine train + test
    classes = sorted(train_dist.keys())
    combined: Dict[str, Dict[str, int]] = {}
    for cls in classes:
        combined[cls] = {}
        for lbl in LABEL_ORDER:
            combined[cls][lbl] = train_dist[cls].get(lbl, 0) + test_dist[cls].get(lbl, 0)

    # -----------------------------------------------------------------------
    # Plot: grouped bar chart
    # -----------------------------------------------------------------------
    x = np.arange(len(LABEL_ORDER))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, cls in enumerate(classes):
        counts = [combined[cls][lbl] for lbl in LABEL_ORDER]
        offset = (i - len(classes) / 2 + 0.5) * width
        bars = ax.bar(x + offset, counts, width,
                      label=cls, color=CLASS_COLORS.get(cls, "#6B7280"),
                      alpha=0.82, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, counts):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                        str(val), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(LABEL_ORDER, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Number of Samples", fontsize=10)
    ax.set_title("VA 8-Emotion Label Distribution on KIDO Dataset\n(Train + Test)", fontsize=11, fontweight="bold")
    ax.legend(title="Emotion Class", fontsize=9)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(results_dir / "va_label_dist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[OK] va_label_dist.png")

    # -----------------------------------------------------------------------
    # Markdown
    # -----------------------------------------------------------------------
    lines = [
        "# Distribusi 8 Label Emosi VA pada Dataset KIDO\n",
        "## Train + Test (Gabungan)\n",
        "| Label Emosi | " + " | ".join(classes) + " | Total |",
        "|---|" + "---|" * (len(classes) + 1),
    ]
    for lbl in LABEL_ORDER:
        cls_vals = [combined[cls][lbl] for cls in classes]
        row = f"| {lbl} | " + " | ".join(str(v) for v in cls_vals)
        row += f" | {sum(cls_vals)} |"
        lines.append(row)

    total_row = "| **Total** | " + " | ".join(
        str(sum(combined[cls][lbl] for lbl in LABEL_ORDER)) for cls in classes
    ) + " | " + str(sum(
        combined[cls][lbl] for cls in classes for lbl in LABEL_ORDER
    )) + " |"
    lines.append(total_row)
    lines.append("")

    lines.append("## Per Split\n")
    for split_name, dist_map in [("Train", train_dist), ("Test", test_dist)]:
        lines.append(f"### {split_name}\n")
        lines.append("| Label Emosi | " + " | ".join(classes) + " |")
        lines.append("|---|" + "---|" * len(classes))
        for lbl in LABEL_ORDER:
            row = f"| {lbl} | " + " | ".join(str(dist_map[cls].get(lbl, 0)) for cls in classes) + " |"
            lines.append(row)
        lines.append("")

    md_path = results_dir / "va_label_dist.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("[OK] va_label_dist.md")

    print("\nDistribusi gabungan:")
    for cls in classes:
        print(f"  {cls}: {combined[cls]}")


if __name__ == "__main__":
    main()
